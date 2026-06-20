"""
Document preprocessing module for Structured QA.

Handles conversion of documents (PDF, etc.) to markdown using PyMuPDF4LLM,
then splits the markdown into sections based on heading structure.
Each section is saved as a separate text file for retrieval.
"""

import re
from collections import defaultdict
from pathlib import Path

import pymupdf4llm
from loguru import logger


def split_markdown_by_headings(
    markdown_text: str, heading_patterns: list[str] | None = None
) -> dict[str, str]:
    """
    Splits a markdown document into sections based on specified heading patterns.
    Cleans heading titles and builds a hierarchy, automatically prepending parent
    headings (like PROJECTS, TRAININGS) to subheadings for context preservation.
    """
    cleaned_patterns = [
        (r"^#\s+(.+)$", 1),
        (r"^##\s+(.+)$", 2),
        (r"^###\s+(.+)$", 3),
        (r"^####\s+(.+)$", 4),
        (r"^\*\*[\d\.]+\.\*\*\s*\*\*(.+)\*\*$", 2),
    ]

    RESUME_SECTIONS = {
        "education", "work experience", "experience", "projects", "portfolio", 
        "trainings", "certifications", "trainings / certifications", "trainings _ certifications",
        "skills", "career objective", "professional summary", "summary", "achievements",
        "workshops", "workshops & certifications", "areas of interest", "personal details"
    }

    sections = defaultdict(str)
    active_headings = {1: None, 2: None, 3: None, 4: None}
    heading_text = "INTRO"

    for line in markdown_text.splitlines():
        line = line.strip()
        if not line:
            continue
            
        is_heading = False
        for pattern, level in cleaned_patterns:
            match = re.match(pattern, line)
            if match:
                # Clean up markdown styling asterisks and trim name
                new_heading = match.group(1).replace("*", "").strip()[:100]
                clean_name = new_heading.lower().replace("_", "/").strip()
                
                # Handle flat documents (like resumes) where standard sections use ##
                if level == 2 and clean_name in RESUME_SECTIONS:
                    level = 1
                
                # Update active heading stack
                active_headings[level] = new_heading
                for i in range(level + 1, 5):
                    active_headings[i] = None
                    
                # Build hierarchical heading name
                parents = [active_headings[i] for i in range(1, level) if active_headings[i]]
                full_heading = " - ".join(parents + [new_heading])
                
                # Check if the previous section has any actual body content (non-headings)
                prev_content = sections[heading_text].strip()
                lines_without_headings = []
                for l in prev_content.splitlines():
                    is_l_heading = False
                    for pat, _ in cleaned_patterns:
                        if re.match(pat, l.strip()):
                            is_l_heading = True
                            break
                    if not is_l_heading:
                        lines_without_headings.append(l)
                        
                has_actual_content = len("".join(lines_without_headings).strip()) > 0
                
                if not has_actual_content and heading_text != "INTRO":
                    old_heading = heading_text
                    heading_text = f"{old_heading} - {new_heading}"
                    # Migrate accumulated lines (like previous headers) to the new combined key
                    sections[heading_text] = sections[old_heading]
                    del sections[old_heading]
                else:
                    heading_text = full_heading
                    
                is_heading = True
                break
                
        sections[heading_text] += f"{line}\n"

    # Filter out empty sections
    final_sections = {k: v for k, v in sections.items() if v.strip()}
    return final_sections


@logger.catch(reraise=True)
def document_to_sections_dir(input_file, output_dir: str) -> list[str]:
    """
    Convert a document to a directory of sections.

    Uses pymupdf4llm to convert input_file to markdown, then splits
    the markdown into sections based on heading structure. Each section
    is saved as a separate .txt file in the output directory.

    Args:
        input_file: Path to the input document (str or pymupdf Document object).
        output_dir: Path to the output directory where sections will be saved.

    Returns:
        List of section names extracted from the document.
    """
    logger.info(f"Converting document to markdown...")
    md_text = pymupdf4llm.to_markdown(input_file)
    logger.success("Converted to markdown")

    logger.info("Extracting sections by headings...")
    sections = split_markdown_by_headings(md_text)
    logger.success(f"Found {len(sections)} sections")

    logger.info(f"Writing sections to {output_dir}")
    output_dir = Path(output_dir)
    if output_dir.exists():
        for f in output_dir.glob("*.txt"):
            f.unlink()
    output_dir.mkdir(exist_ok=True, parents=True)

    for section_name, section_content in sections.items():
        safe_name = section_name.replace("/", "_").replace("\\", "_")
        (output_dir / f"{safe_name}.txt").write_text(section_content)

    logger.success("Sections saved to disk")
    return list(sections.keys())
