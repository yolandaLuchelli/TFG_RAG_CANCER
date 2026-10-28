from cancer_rag.config import CONVERSATIONS_LOG, INDEXING_LOG, TELEGRAM_LOGS_DIR
from datetime import datetime
from pathlib import Path
from cancer_rag.rag_core import _display_page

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

            page = _display_page(doc.metadata)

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

def log_telegram(chat_id: int, question: str, answer: str, retrieved_docs: list):
    """
    Guarda la conversación de Telegram en logs/telegram/<chat_id>.log,
    un archivo por usuario, con la pregunta, los chunks recuperados y la respuesta.
    """
    TELEGRAM_LOGS_DIR.mkdir(parents=True, exist_ok=True)   # crea la carpeta si no existe
    with open(TELEGRAM_LOGS_DIR / f"{chat_id}.log", "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M')}]\n")
        f.write(f"USUARIO: {question}\n")
        f.write("=" * 60 + "\n")
        f.write("\nCHUNKS RECUPERADOS:\n")
        for i, doc in enumerate(retrieved_docs, 1):
            source = Path(doc.metadata.get("source", "")).name
            page = _display_page(doc.metadata)
            f.write(f"\n--- RECUPERADO #{i} ---\n")
            f.write(f"Fuente: {source} | Página: {page}\n")
            f.write(doc.page_content + "\n")
        f.write("\nRESPUESTA:\n")
        f.write(answer + "\n")
        f.write("=" * 60 + "\n")