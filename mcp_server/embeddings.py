"""
Semantic search over the returns policy document.

Uses sentence-transformers (all-MiniLM-L6-v2) to embed policy paragraphs
at startup, then answers queries with cosine similarity at runtime.
The model (~90 MB) is downloaded automatically on first use and cached
by sentence-transformers in ~/.cache/torch/sentence_transformers/.
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

_DEFAULT_POLICY = Path(__file__).parent.parent / "data" / "returns_policy.md"
_DEFAULT_MODEL = "all-MiniLM-L6-v2"


class PolicySearcher:
    def __init__(
        self,
        policy_path: Optional[Path] = None,
        model_name: Optional[str] = None,
    ):
        policy_path = policy_path or Path(os.getenv("POLICY_PATH", str(_DEFAULT_POLICY)))
        model_name = model_name or os.getenv("EMBEDDING_MODEL", _DEFAULT_MODEL)

        if not policy_path.exists():
            raise FileNotFoundError(
                f"Policy document not found at {policy_path}. "
                "Run from the fan-gear-agent/ directory or set POLICY_PATH."
            )

        self.model = SentenceTransformer(model_name)
        self.chunks = _chunk_markdown(policy_path.read_text(encoding="utf-8"))
        # normalize_embeddings=True → dot product equals cosine similarity
        self.embeddings: np.ndarray = self.model.encode(
            self.chunks,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top_k policy chunks most semantically similar to query."""
        q_emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores = np.atleast_1d((self.embeddings @ q_emb.T).squeeze())
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"text": self.chunks[i], "score": round(float(scores[i]), 4)}
            for i in top_indices
        ]


def _chunk_markdown(text: str) -> list[str]:
    """
    Split the policy doc into paragraph-level chunks.
    Each H2 section header is prepended to subsequent paragraphs so
    every chunk carries enough context to stand alone.
    """
    chunks: list[str] = []
    current_section = ""

    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("## "):
            current_section = block
            chunks.append(block)
        elif block.startswith("# "):
            chunks.append(block)
        else:
            # Attach section header so out-of-context chunks are still meaningful
            labeled = f"{current_section}\n\n{block}" if current_section else block
            if len(labeled) > 20:
                chunks.append(labeled)

    return chunks


# Module-level singleton — loaded once when the MCP server starts.
_searcher: Optional[PolicySearcher] = None


def get_searcher() -> PolicySearcher:
    global _searcher
    if _searcher is None:
        _searcher = PolicySearcher()
    return _searcher
