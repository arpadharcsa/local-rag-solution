"""The knowledge-base search tool: :data:`search_tool`, the LangChain tool ``search_knowledge_base``.

Both places that search the index call it: the RAG subgraph (the whole knowledge base) and the
main workflow's ``collect_rule_evidence`` (one document). Every call is timed as ``retrieval``.
"""

from __future__ import annotations

from langchain_core.tools import StructuredTool

from govassist.core import config
from govassist.core.store import RetrievedChunk, search
from govassist.core.timing import measure


def search_knowledge_base(query: str, k: int = config.TOP_K, source: str | None = None) -> list[RetrievedChunk]:
    """The ``k`` chunks nearest to ``query``, best first; only chunks of the file ``source`` when given."""
    with measure("retrieval"):
        return search(query, k=k, where={"source": source} if source else None)


search_tool = StructuredTool.from_function(
    func=search_knowledge_base,
    name="search_knowledge_base",
    description=(
        "Semantic search over the knowledge base (ADRs, policies, runbooks). Takes query, optional k "
        "(number of chunks) and optional source (a file name, to search that document only). Returns "
        "[{text, metadata: {source, doc_type, title, section, path}, distance}], nearest first."
    ),
)
