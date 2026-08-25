GRADING_PROMPT = """You are a document relevance grader.

Determine whether the following document contains information that can help answer the question.

Question:
{question}

Document:
{document}

Return "yes" if the document is relevant.
Return "no" otherwise.
"""

WEB_GRADING_PROMPT = """You are a web search result relevance grader.

Determine whether the following web result contains information that can help answer the question.

Question:
{question}

Web result:
{document}

Return "yes" if the web result is relevant.
Return "no" otherwise.
"""

GENERATION_PROMPT = """Answer the user's question using the provided context.

Question:
{question}

Context:
{context}

Rules:
- Use only the provided context.
- Do not invent facts.
- If the context does not contain enough information, say that you don't have enough information.
"""
