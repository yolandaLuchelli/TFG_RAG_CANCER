import sys
import shutil
from pathlib import Path

# Añade la raíz del proyecto al path para poder importar cancer_rag
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_huggingface import HuggingFaceEndpointEmbeddings
from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL, PERSIST_DIR
from cancer_rag.document_indexing import load_pdf_documents, split_into_chunks, add_documents_to_chroma
from cancer_rag.logging_utils import log_indexing

def reset_chroma_index():
    """Borra la carpeta chroma_db entera y la reconstruye desde cero para evitar duplicados."""

    # Borra la carpeta chroma_db entera directamente desde Python
    # Es más fiable que borrar solo la colección porque elimina todos los archivos residuales
    chroma_path = Path(PERSIST_DIR)
    if chroma_path.exists():
        shutil.rmtree(chroma_path)
        msg = "Carpeta chroma_db borrada completamente."
        print(f"[OK] {msg}")
        log_indexing(msg)
    else:
        msg = "chroma_db no existía, se creará desde cero."
        print(f"[INFO] {msg}")
        log_indexing(msg)

    # Inicializa el modelo de embeddings
    embeddings = HuggingFaceEndpointEmbeddings(
        repo_id=EMBEDDING_MODEL,
        huggingfacehub_api_token=HF_TOKEN,
    )

    # Carga, divide e indexa todos los PDFs desde cero
    docs = load_pdf_documents()
    if not docs:
        msg = "No se encontraron PDFs en /data. Añade PDFs y vuelve a ejecutar."
        print(f"[AVISO] {msg}")
        log_indexing(msg)
        return

    chunks = split_into_chunks(docs)
    add_documents_to_chroma(chunks, embeddings)

    msg = "Índice Chroma reconstruido desde cero correctamente."
    print(f"[OK] {msg}")
    log_indexing(msg)

if __name__ == "__main__":
    reset_chroma_index()