"""The embedding model, loaded once per process and shared by every thread."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from . import config

if TYPE_CHECKING:  # imported lazily at run time: slow to import
    import numpy as np
    from langchain_huggingface import HuggingFaceEmbeddings
    from numpy.typing import NDArray

# Created lazily and shared by every thread (Streamlit sessions, load-test workers); loading it
# from two threads at once would load it twice, so creation is serialised behind a lock with a
# double check; the fast path after creation takes no lock.
_EMBEDDINGS: HuggingFaceEmbeddings | None = None
_LOCK = threading.Lock()


def get_embeddings() -> HuggingFaceEmbeddings:
    """Cached embedding model producing unit-length vectors (loaded once per process, thread-safe)."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        with _LOCK:
            if _EMBEDDINGS is None:
                from langchain_huggingface import HuggingFaceEmbeddings

                _EMBEDDINGS = HuggingFaceEmbeddings(
                    model=config.EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True}
                )
    return _EMBEDDINGS


def embed(texts: list[str]) -> NDArray[np.float32]:
    """Unit-length embedding vectors of ``texts``, one row per text (so a dot product is the cosine)."""
    import numpy as np

    return np.asarray(get_embeddings().embed_documents(texts), dtype=np.float32)
