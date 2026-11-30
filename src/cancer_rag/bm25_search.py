import re
import unicodedata
from rank_bm25 import BM25Okapi  # Implementación de BM25
from langchain_core.documents import Document

_INDEX_CACHE = {}  # Guarda el índice BM25 ya construido para no rehacerlo en cada pregunta


def tokenize(text: str) -> list:
    """Convierte un texto en una lista de palabras simples para BM25."""
    text = unicodedata.normalize("NFD", text.lower())  # Minúsculas y separa las tildes de las letras
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")  # Quita las tildes
    return re.findall(r"[a-z0-9]+", text)  # Se queda solo con palabras y números


def build_bm25_index(vector_store) -> tuple:
    """Lee todos los chunks de Chroma y construye el índice BM25 (una sola vez)."""
    key = id(vector_store)  # Identificador del objeto Chroma abierto, para no reconstruir el índice en cada pregunta
    if key not in _INDEX_CACHE:
        data = vector_store.get(include=["documents", "metadatas"])  # Todos los chunks con sus metadatos
        docs = [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]
        bm25 = BM25Okapi([tokenize(d.page_content) for d in docs])  # Índice: cuenta las palabras de cada chunk
        _INDEX_CACHE[key] = (bm25, docs)
    return _INDEX_CACHE[key]


def bm25_search(question: str, vector_store, k: int = 20) -> list:
    """Devuelve los k chunks con más coincidencia de palabras con la pregunta."""
    bm25, docs = build_bm25_index(vector_store)
    scores = bm25.get_scores(tokenize(question))  # Una puntuación por chunk
    best = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:k]  # Índices de los k mejores
    return [docs[i] for i in best if scores[i] > 0]  # Descarta los que no comparten ninguna palabra


def merge_candidates(embedding_docs: list, bm25_docs: list) -> list:
    """Une las dos listas sin repetir: primero los de embeddings, después los nuevos de BM25."""
    seen = {d.page_content for d in embedding_docs}  # Textos que ya están
    extra = [d for d in bm25_docs if d.page_content not in seen]  # Solo los que faltan
    return embedding_docs + extra