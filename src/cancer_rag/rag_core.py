from pathlib import Path
from langchain_chroma import Chroma
from cancer_rag.config import PERSIST_DIR, COLLECTION_NAME, NO_RAG_PROMPT_PATH, RAG_PROMPT_PATH
from cancer_rag.sentiment import detect_emotional_risk, log_escalation, EMOTIONAL_SUPPORT_MESSAGE

# Carga los templates de los prompts desde los archivos de texto
with open(RAG_PROMPT_PATH, "r", encoding="utf-8") as f:
    RAG_PROMPT_TEMPLATE = f.read()

with open(NO_RAG_PROMPT_PATH, "r", encoding="utf-8") as f:
    NO_RAG_PROMPT_TEMPLATE = f.read()

def answer_with_rag(question: str, chat_model, embeddings, k: int = 8):
    """
    Responde una pregunta usando RAG: recupera chunks relevantes de ChromaDB,
    construye el contexto y genera una respuesta con el LLM.
    Si detecta riesgo emocional, devuelve un mensaje de apoyo sin ejecutar el RAG.
    Devuelve la respuesta y la lista de chunks recuperados.
    """
    # Primero comprueba si hay riesgo emocional antes de ejecutar el RAG
    if detect_emotional_risk(question, chat_model):
        log_escalation(question)  # Guarda el caso en escalation.log
        return EMOTIONAL_SUPPORT_MESSAGE, [] # [] = no hay chunks recuperados, porque no se llegó a buscar en Chroma

    # Abre la base vectorial ya persistida en disco
    vector_store = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

    # Busca los 12 chunks más similares a la pregunta, devolviendo también su puntuación de distancia
    results_with_scores = vector_store.similarity_search_with_score(question, k=12)

    if results_with_scores:
        best_score = results_with_scores[0][1]  # Puntuación del chunk más similar

        # Filtra chunks cuya distancia no sea peor que un 40% más que el mejor
        # En Chroma menor puntuación = más similar (es distancia, no similitud)
        retrieved_docs = [
            doc for doc, score in results_with_scores
            if score <= best_score * 1.4
        ][:8]  # Máximo 8 chunks
    else:
        retrieved_docs = []

    # Descarta chunks con contenido vacío o insignificante
    retrieved_docs = [d for d in retrieved_docs if len(d.page_content.strip()) > 10]

    # DEBUG: muestra en terminal los chunks recuperados
    for i, d in enumerate(retrieved_docs, 1):
        print(f"\n--- RECUPERADO #{i} ---")
        print("fuente:", Path(d.metadata.get("source", "")).name, "página:", d.metadata.get("page"))
        print(d.page_content)

    if not retrieved_docs:
        return "No encuentro información específica sobre ese tema. Te recomiendo consultarlo con tu oncólogo o equipo médico de referencia.", []   

    # Construye el contexto uniendo todos los chunks con su fuente y página
    context_parts = []
    for d in retrieved_docs:
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "unknown")
        context_parts.append(f"[Source: {source}, Page: {page}]\n{d.page_content}")

    context = "\n\n".join(context_parts)

    # Construye el prompt final y llama al LLM
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
    response = chat_model.invoke(prompt)
    return response.content, retrieved_docs

def answer_with_llm(question: str, chat_model) -> str:
    """
    Responde usando únicamente el LLM, sin RAG ni prompt de sistema.
    """
    response = chat_model.invoke(question)
    return response.content

def answer_with_llm_and_prompt(question: str, chat_model) -> str:
    """
    Responde usando el LLM con el prompt de sistema pero sin RAG.
    """
    prompt = NO_RAG_PROMPT_TEMPLATE.format(question=question)
    response = chat_model.invoke(prompt)
    return response.content