"""
Workflow module for Structured QA.

Implements the Find → Retrieve → Answer loop:
1. FIND: Ask the LLM which section is most relevant to the question
2. RETRIEVE: Load that section's content from disk
3. ANSWER: Ask the LLM to answer using the section content
4. If the LLM says "MORE INFO", remove that section and loop back

This approach avoids the need for embeddings or vector databases.
"""

from pathlib import Path

from loguru import logger
from rapidfuzz import process

from structured_qa.model_loaders import LlamaModel


def get_matching_section(response: str, section_names: list[str]) -> str:
    """
    Use fuzzy string matching to find the closest section name to the LLM's response.

    This handles cases where the LLM's output doesn't exactly match
    a section name due to minor formatting differences.

    Args:
        response: The LLM's response (should be a section name).
        section_names: List of available section names.

    Returns:
        The best-matching section name from the list.
    """
    return process.extractOne(response, section_names)[0]


def find_retrieve_answer(
    question: str,
    model: LlamaModel,
    sections_dir: str,
    find_prompt: str,
    answer_prompt: str,
    max_sections_to_check: int | None = None,
) -> tuple[str, list[str]] | tuple[None, list[str]]:
    """
    Core workflow: Find the relevant section, retrieve it, and answer the question.

    Runs in a loop — if the LLM determines the current section doesn't contain
    enough information, it moves to the next most relevant section.

    Args:
        question: The user's question to answer.
        model: A loaded LlamaModel instance.
        sections_dir: Directory containing section .txt files
            (created by document_to_sections_dir).
        find_prompt: Prompt template for the "find" step (must contain {SECTIONS}).
        answer_prompt: Prompt template for the "answer" step (must contain {CURRENT_INFO}).
        max_sections_to_check: Maximum sections to try before giving up.
            Defaults to min(20, total sections).

    Returns:
        Tuple of (answer_text, sections_checked_list).
        If no answer found, answer_text will be "NOT FOUND".
    """
    sections_dir = Path(sections_dir)
    sections_files = list(sections_dir.glob("*.txt"))
    sections_names = [section.stem for section in sections_files]
    
    # Pre-calculate total size of all section contents
    total_content = ""
    for sf in sections_files:
        total_content += f"## {sf.stem}\n{sf.read_text()}\n\n"
        
    # If the entire document is small, bypass the Find step
    if len(total_content) < 15000:
        messages = [
            {
                "role": "system",
                "content": answer_prompt.format(CURRENT_INFO=total_content),
            },
            {"role": "user", "content": question},
        ]
        try:
            response = model.get_response(messages)
            if "MORE INFO" in response.upper():
                return "I'm sorry, I couldn't find that information in the document.", ["Full Document Context"]
            return response, ["Full Document Context"]
        except Exception as e:
            logger.error(f"Failed to generate completion from full document: {e}")
            return "Generation Error", []

    current_info = None
    current_section = None

    if max_sections_to_check is None:
        max_sections_to_check = min(20, len(sections_names))

    sections_checked = []
    while len(sections_checked) <= max_sections_to_check:
        logger.debug(f"Current information available: {current_info is not None}")

        if not current_info:
            # === FIND STEP ===
            logger.debug("Finding relevant section...")
            finding_section = True
            question_part, *_ = question.split("?")
            messages = [
                {
                    "role": "system",
                    "content": find_prompt.format(
                        SECTIONS="\n".join(sections_names)
                    ),
                },
                {"role": "user", "content": question_part},
            ]
        else:
            # === ANSWER STEP ===
            logger.debug("Answering question with section content...")
            finding_section = False
            messages = [
                {
                    "role": "system",
                    "content": answer_prompt.format(CURRENT_INFO=current_info),
                },
                {"role": "user", "content": question},
            ]

        try:
            response = model.get_response(messages)
        except Exception as e:
            logger.error(f"Failed to generate completion: {e}")
            return "Generation Error", sections_checked

        if finding_section:
            # === RETRIEVE STEP ===
            response = response.strip()
            if not sections_names:
                return "NOT FOUND", sections_checked

            section_name = get_matching_section(response, sections_names)
            logger.debug(f"Retrieving section: {section_name}")

            section_content = (sections_dir / f"{section_name}.txt").read_text()
            current_section = section_name
            current_info = section_content
            sections_checked.append(section_name)
        else:
            if "MORE INFO" in response.upper():
                # Section didn't have the answer — try the next one
                current_info = None
                sections_names.remove(current_section)
                logger.debug(f"Section '{current_section}' insufficient, trying next...")
                continue
            else:
                return response, sections_checked

    return "NOT FOUND", sections_checked


def find_retrieve_answer_stream(
    question: str,
    model: LlamaModel,
    sections_dir: str,
    find_prompt: str,
    answer_prompt: str,
    max_sections_to_check: int | None = None,
):
    """
    Streamed version of the Find-Retrieve-Answer loop.
    Yields tuple of (chunk_type, chunk_data).
    chunk_type can be:
      - 'step': status update text
      - 'token': a chunk of the generated answer text
      - 'final': a tuple of (full_answer_text, sections_checked_list)
    """
    sections_dir = Path(sections_dir)
    sections_files = list(sections_dir.glob("*.txt"))
    sections_names = [section.stem for section in sections_files]
    
    # Pre-calculate total size of all section contents
    total_content = ""
    for sf in sections_files:
        total_content += f"## {sf.stem}\n{sf.read_text()}\n\n"

    llama_instance = model.model

    # If the entire document is small, bypass the Find step and stream the answer from full content
    if len(total_content) < 15000:
        yield "step", "Analyzing the entire document content..."
        messages = [
            {
                "role": "system",
                "content": answer_prompt.format(CURRENT_INFO=total_content),
            },
            {"role": "user", "content": question},
        ]
        try:
            stream = llama_instance.create_chat_completion(
                messages,
                stream=True,
                temperature=0.2,
                max_tokens=512
            )
        except Exception as e:
            logger.error(f"Failed to generate completion stream from full document: {e}")
            yield "final", ("Generation Error", [])
            return

        buffer = ""
        is_more_info = False
        chunks_yielded = []

        for chunk in stream:
            delta = chunk["choices"][0]["delta"].get("content", "")
            if not delta:
                continue
            buffer += delta
            chunks_yielded.append(delta)

            if len(buffer) >= 15:
                if "MORE INFO" in buffer.upper() or "NEED MORE INFO" in buffer.upper():
                    is_more_info = True
                    break
                else:
                    break

        if len(buffer) < 15 and not is_more_info:
            if "MORE INFO" in buffer.upper() or "NEED MORE INFO" in buffer.upper():
                is_more_info = True

        if is_more_info:
            yield "final", ("I'm sorry, I couldn't find that information in the document.", ["Full Document Context"])
            return
        else:
            for text in chunks_yielded:
                yield "token", text
            
            full_answer = "".join(chunks_yielded)
            for chunk in stream:
                delta = chunk["choices"][0]["delta"].get("content", "")
                if delta:
                    full_answer += delta
                    yield "token", delta

            yield "final", (full_answer, ["Full Document Context"])
            return
    sections_dir = Path(sections_dir)
    sections_names = [section.stem for section in sections_dir.glob("*.txt")]
    current_info = None
    current_section = None

    if max_sections_to_check is None:
        max_sections_to_check = min(20, len(sections_names))

    sections_checked = []
    llama_instance = model.model

    while len(sections_checked) <= max_sections_to_check:
        if not current_info:
            # === FIND STEP ===
            yield "step", "Identifying relevant document section..."
            
            question_part, *_ = question.split("?")
            messages = [
                {
                    "role": "system",
                    "content": find_prompt.format(
                        SECTIONS="\n".join(sections_names)
                    ),
                },
                {"role": "user", "content": question_part},
            ]
            
            try:
                # Query with low max_tokens and zero temperature for fast deterministic mapping
                res = llama_instance.create_chat_completion(
                    messages,
                    temperature=0.0,
                    max_tokens=32
                )
                response = res["choices"][0]["message"]["content"].strip()
            except Exception as e:
                logger.error(f"Failed to find section: {e}")
                yield "final", ("Generation Error", sections_checked)
                return

            if not sections_names:
                yield "final", ("NOT FOUND", sections_checked)
                return

            section_name = get_matching_section(response, sections_names)
            yield "step", f"Retrieved section content: '{section_name}'"

            section_content = (sections_dir / f"{section_name}.txt").read_text()
            current_section = section_name
            current_info = section_content
            sections_checked.append(section_name)
        else:
            # === ANSWER STEP ===
            yield "step", f"Analyzing content of '{current_section}' to formulate answer..."
            
            messages = [
                {
                    "role": "system",
                    "content": answer_prompt.format(CURRENT_INFO=current_info),
                },
                {"role": "user", "content": question},
            ]

            try:
                stream = llama_instance.create_chat_completion(
                    messages,
                    stream=True,
                    temperature=0.2,
                    max_tokens=384
                )
            except Exception as e:
                logger.error(f"Failed to generate answer stream: {e}")
                yield "final", ("Generation Error", sections_checked)
                return

            buffer = ""
            is_more_info = False
            chunks_yielded = []

            for chunk in stream:
                delta = chunk["choices"][0]["delta"].get("content", "")
                if not delta:
                    continue
                buffer += delta
                chunks_yielded.append(delta)

                if len(buffer) >= 15:
                    if "MORE INFO" in buffer.upper() or "NEED MORE INFO" in buffer.upper():
                        is_more_info = True
                        break
                    else:
                        break

            if len(buffer) < 15 and not is_more_info:
                if "MORE INFO" in buffer.upper() or "NEED MORE INFO" in buffer.upper():
                    is_more_info = True

            if is_more_info:
                current_info = None
                sections_names.remove(current_section)
                yield "step", f"Section '{current_section}' did not contain enough info, searching next..."
                continue
            else:
                # Yield the pre-buffered chunks
                for text in chunks_yielded:
                    yield "token", text
                
                full_answer = "".join(chunks_yielded)

                # Stream and yield remaining chunks
                for chunk in stream:
                    delta = chunk["choices"][0]["delta"].get("content", "")
                    if delta:
                        full_answer += delta
                        yield "token", delta

                yield "final", (full_answer, sections_checked)
                return

    yield "final", ("NOT FOUND", sections_checked)
