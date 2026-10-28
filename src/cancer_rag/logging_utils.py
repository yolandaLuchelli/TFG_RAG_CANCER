from cancer_rag.config import CONVERSATIONS_LOG, INDEXING_LOG
from datetime import datetime
from pathlib import Path

def log_conversation(question: str, rag_answer: str, retrieved_docs: list, llm_prompt_answer: str = "", llm_answer: str = ""):
    """
    Guarda en conversations.log la pregunta, los chunks recuperados y las tres respuestas.
    """
    with open(CONVERSATIONS_LOG, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M')}]\n")
        f.write(f"USUARIO: {question}\n")
        f.write("=" * 60 + "\n")

        f.write("\nCHUNKS RECUPERADOS:\n")
        for i, doc in enumerate(retrieved_docs, 1):
            source = Path(doc.metadata.get("source", "")).name
            # @YOLANDA: antes el registro usaba el índice interno ``page``, que
            # empieza en 0, y podía mostrar una página distinta de la cita RAG.
            # Usamos ``page_label`` y, si falta, sumamos 1 al índice interno,
            # siguiendo el mismo criterio que las citas de las respuestas.
            page = doc.metadata.get("page_label")
            if page is None or not str(page).strip():
                page_index = doc.metadata.get("page")
                page = page_index + 1 if isinstance(page_index, int) else "unknown"
            f.write(f"\n--- RECUPERADO #{i} ---\n")
            f.write(f"Fuente: {source} | Página: {page}\n")
            f.write(doc.page_content + "\n")

        f.write("\nRESPUESTA RAG:\n")
        f.write(rag_answer + "\n")

        f.write("\n" + "-" * 40 + "\n")
        f.write("RESPUESTA LLM + PROMPT:\n")
        f.write(llm_prompt_answer + "\n")

        f.write("\n" + "-" * 40 + "\n")
        f.write("RESPUESTA LLM SOLO:\n")
        f.write(llm_answer + "\n")

        f.write("=" * 60 + "\n")
        
def log_indexing(message: str):
    """
    Guarda mensajes del proceso de indexado en indexing.log.
    """
    with open(INDEXING_LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M')}] {message}\n")