import sys
from pathlib import Path

# Añade la carpeta src/ a las rutas donde Python busca módulos, para poder importar cancer_rag
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_huggingface import HuggingFaceEndpointEmbeddings
from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL
from cancer_rag.document_indexing import load_pdf_documents, split_into_chunks, add_documents_to_chroma
from cancer_rag.logging_utils import log_indexing

def build_chroma_index():
    """Carga PDFs, los divide en chunks y los añade a ChromaDB."""

    # Inicializa el modelo de embeddings
    embeddings = HuggingFaceEndpointEmbeddings(
        repo_id=EMBEDDING_MODEL,
        huggingfacehub_api_token=HF_TOKEN,
    )

    docs = load_pdf_documents() #Función de document_indexing.py para cargar los pdf
    if not docs:
        msg = "No se encontraron PDFs en /data. Añade PDFs y vuelve a ejecutar."
        print(f"[AVISO] {msg}")
        log_indexing(msg)
        return

    chunks = split_into_chunks(docs)
    add_documents_to_chroma(chunks, embeddings)

    msg = "Índice Chroma actualizado y guardado correctamente."
    print(f"[OK] {msg}")
    log_indexing(msg)

if __name__ == "__main__":
    build_chroma_index()