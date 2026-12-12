"""Query formatting for the Qwen3-Embedding retriever (plan07 S4, G3/G15: one rule for every arm).

The embedder's model card asks for ``Instruct: {task}\nQuery: {query}`` on QUERIES and nothing on documents. Every arm
that embeds a question goes through :func:`format_embedding_query`; passages, facts and entities are embedded raw (so
their cached embeddings stay valid). The task texts are HippoRAG 2's official ones (external/HippoRAG
``src/hipporag/prompts/linking.py``) and are generic retrieval instructions. The embedding cache key is the text, so a
formatted query never reuses an old unformatted entry.
"""

from __future__ import annotations

QUERY_TO_PASSAGE_TASK = "Given a question, retrieve relevant documents that best answer the question."
QUERY_TO_FACT_TASK = "Given a question, retrieve relevant triplet facts that matches this question."
_TASKS = {"passage": QUERY_TO_PASSAGE_TASK, "fact": QUERY_TO_FACT_TASK}


def format_embedding_query(query: str, task: str = "passage") -> str:
    """``Instruct: {task text}\nQuery: {query}`` for ``task`` in {"passage", "fact"}."""
    try:
        text = _TASKS[task]
    except KeyError:
        raise ValueError(f"unknown embedding query task {task!r}; expected one of {sorted(_TASKS)}") from None
    return f"Instruct: {text}\nQuery: {query}"
