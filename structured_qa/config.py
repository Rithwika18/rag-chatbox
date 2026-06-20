"""
Configuration module for Structured QA.

Contains prompt templates and default settings used throughout the pipeline.
"""

# Default GGUF model to use (1.5B Q4_K_M for ultra-fast performance on CPU and lower RAM footprint)
DEFAULT_MODEL = "bartowski/Qwen2.5-1.5B-Instruct-GGUF/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"

FIND_PROMPT = """
You are given two pieces of information:
1. A list of valid section names.
2. A user question.

Your task is to:
- Identify exactly one `section_name` from the provided list that seems related to the user question.
- Return the `section_name` exactly as it appears in the list.
- Do NOT answer the question.
- Do NOT return any additional text, explanation, or formatting.
- Do NOT combine multiple section names into a single response.

Here is the list of valid section names:

```
{SECTIONS}
```

Now, based on the following question, return the single most relevant `section_name` from the list.
"""

ANSWER_PROMPT = """
You are a friendly, warm, and conversational AI assistant.
Your goal is to answer the user's question in a clear, helpful, and natural human-like manner, based on the following document context:

```
{CURRENT_INFO}
```

Guidelines:
1. Answer the question directly and focus ONLY on the requested topic. Do not include or volunteer unrelated information (e.g., if asked about projects, do not mention education or contact info).
2. Keep your tone engaging, natural, and easy to read.
3. Do not refer to the document or "context" directly in your speech unless necessary (e.g. say "According to the records..." instead of "Based on the provided text block...").
4. Do not make up any facts; rely only on the information provided above.
5. If the context does not contain enough information to answer the question, you MUST reply with "I need more info" and nothing else, so the system can look up other sections.
"""
