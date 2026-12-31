"""RAG layer: load glossary documents, chunk them, embed them, retrieve relevant chunks.

Primary: sentence-transformers (multilingual) + Chroma vector store.
Fallback: simple keyword-overlap retriever, used only if the embedding model cannot load
(for example, no internet on first run). The app prints which mode is active.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
EMBED_MODEL = os.getenv("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
CHROMA_DIR = Path(__file__).parent / ".chroma"


# Store one glossary entry together with its source and title.
@dataclass
class Chunk:
    id: str
    text: str
    source: str      
    title: str       
    doc_title: str  


# Split each Markdown file into glossary chunks using its "## " headings.
def load_chunks(data_dir: Path = DATA_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(data_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        doc_title_match = re.search(r"^# (.+)$", raw, flags=re.M)
        doc_title = doc_title_match.group(1).strip() if doc_title_match else path.stem
        parts = re.split(r"^## ", raw, flags=re.M)[1:]
        for i, part in enumerate(parts):
            lines = part.strip().split("\n", 1)
            title = lines[0].strip()
            body = lines[1].strip() if len(lines) > 1 else ""
            if not body:
                continue
            chunks.append(
                Chunk(
                    id=f"{path.stem}-{i}",
                    text=f"{title}. {body}",
                    source=path.name,
                    title=title,
                    doc_title=doc_title,
                )
            )
    return chunks


# Split English and Nepali text into lowercase word tokens.
def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[\wऀ-ॿ]+", text.lower()))


class Retriever:
    # Load glossary entries and initialize vector search or its keyword fallback.
    def __init__(self, data_dir: Path = DATA_DIR, force_fallback: bool = False):
        self.chunks = load_chunks(data_dir)
        if not self.chunks:
            raise RuntimeError(f"No documents found in {data_dir}")
        self.by_id = {c.id: c for c in self.chunks}
        self.mode = "keyword"
        self._model = None
        self._collection = None
        if not force_fallback:
            try:
                self._init_vector_store()
                self.mode = "vector"
            except Exception as exc:  # noqa: BLE001
                print(f"[rag] Vector store unavailable ({exc!r}). Using keyword fallback.")
        print(f"[rag] mode={self.mode}, chunks={len(self.chunks)}")

    # ---------- vector mode ----------
    # Embed glossary chunks and rebuild their persistent Chroma collection.
    def _init_vector_store(self) -> None:
        import chromadb
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(EMBED_MODEL)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        name = "notice_glossary"
        try:
            client.delete_collection(name)  # rebuild so edits to data/ are picked up
        except Exception:  # noqa: BLE001
            pass
        self._collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})
        embeddings = self._model.encode(
            [c.text for c in self.chunks], normalize_embeddings=True
        ).tolist()
        self._collection.add(
            ids=[c.id for c in self.chunks],
            documents=[c.text for c in self.chunks],
            embeddings=embeddings,
            metadatas=[{"source": c.source, "title": c.title} for c in self.chunks],
        )

    # ---------- public API ----------
    # Return up to k relevant glossary chunks, dropping weak vector matches.
    def retrieve(self, query: str, k: int = 6, min_score: float = 0.30) -> list[dict]:
        query = (query or "").strip()
        if not query:
            return []
        if self.mode == "vector":
            return self._retrieve_vector(query, k, min_score)
        return self._retrieve_keyword(query, k)

    # Find entries with embeddings similar to the query and discard weak matches.
    def _retrieve_vector(self, query: str, k: int, min_score: float) -> list[dict]:
        q = self._model.encode([query[:2000]], normalize_embeddings=True).tolist()
        res = self._collection.query(query_embeddings=q, n_results=k)
        out = []
        for cid, dist in zip(res["ids"][0], res["distances"][0]):
            score = 1.0 - float(dist)  # cosine distance -> similarity
            if score < min_score:
                continue
            c = self.by_id[cid]
            out.append({"title": c.title, "text": c.text, "source": c.source, "score": round(score, 3)})
        return out

    # Find glossary entries whose title words overlap with the query.
    def _retrieve_keyword(self, query: str, k: int) -> list[dict]:
        q_tokens = _tokens(query)
        scored = []
        for c in self.chunks:
            title_tokens = _tokens(c.title)
            if not title_tokens:
                continue
            hit = len(title_tokens & q_tokens) / len(title_tokens)
            body_hit = len(_tokens(c.text) & q_tokens) / (len(_tokens(c.text)) or 1)
            score = hit * 0.8 + body_hit * 0.2
            if hit > 0:
                scored.append((score, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"title": c.title, "text": c.text, "source": c.source, "score": round(s, 3)}
            for s, c in scored[:k]
        ]


# Format retrieved glossary entries for inclusion in a model prompt.
def format_glossary(hits: list[dict]) -> str:
    if not hits:
        return "(no matching glossary entries found)"
    return "\n".join(f"- [{h['source']}] {h['text']}" for h in hits)
