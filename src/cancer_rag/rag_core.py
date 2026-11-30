from pathlib import Path
from langchain_chroma import Chroma
from cancer_rag.config import PERSIST_DIR, COLLECTION_NAME, NO_RAG_PROMPT_PATH, RAG_PROMPT_PATH
from cancer_rag.sentiment import detect_emotional_risk, log_escalation, EMOTIONAL_SUPPORT_MESSAGE
from cancer_rag.reranker import rerank
from cancer_rag.bm25_search import bm25_search, merge_candidates

# Carga los templates de los prompts desde los archivos de texto
with open(RAG_PROMPT_PATH, "r", encoding="utf-8") as f:
    RAG_PROMPT_TEMPLATE = f.read()

with open(NO_RAG_PROMPT_PATH, "r", encoding="utf-8") as f:
    NO_RAG_PROMPT_TEMPLATE = f.read()


def _display_page(metadata: dict) -> str:
    """Devuelve el número de página tal como debe mostrarse en una cita."""
    # @YOLANDA: PyPDFLoader guarda ``page`` como un índice interno que empieza
    # en 0. Al usarlo directamente, las citas mostraban una página menos de la
    # real (e incluso "página 0"). ``page_label`` conserva la numeración que
    # ve la persona en el PDF; si no existe, convertimos el índice a base 1.
    page_label = metadata.get("page_label")
    if page_label is not None and str(page_label).strip():
        return str(page_label)

    page_index = metadata.get("page")
    if isinstance(page_index, int):
        return str(page_index + 1)

    return "unknown"

_VECTOR_STORE = None  # Base vectorial abierta; se guarda aquí para abrirla una sola vez


def get_vector_store(embeddings):
    """Abre la base vectorial la primera vez y la reutiliza en las siguientes preguntas."""
    global _VECTOR_STORE
    if _VECTOR_STORE is None:
        if not Path(PERSIST_DIR).is_dir():  # La carpeta del índice tiene que existir
            raise FileNotFoundError(
                f"No existe el índice RAG en {PERSIST_DIR}. "
                "Créalo ejecutando: python scripts/index_documents.py"
            )
        store = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
            create_collection_if_not_exists=False,  # No crea una colección vacía si falta la original
        )
        if not store.get(limit=1)["ids"]:  # Comprueba que la colección tiene al menos un chunk
            raise ValueError(
                f"El índice RAG en {PERSIST_DIR} está vacío. "
                "Añade los documentos ejecutando: python scripts/index_documents.py"
            )
        _VECTOR_STORE = store
    return _VECTOR_STORE


def answer_with_rag(
    question: str,
    chat_model,
    embeddings,
    candidate_k: int = 50,
    bm25_k: int = 20,      # Candidatos extra por palabras clave
    context_k: int = 8,
):
    """
    Responde una pregunta usando RAG: recupera ``candidate_k`` chunks de ChromaDB
    por similitud de embeddings, añade hasta ``bm25_k`` chunks más por coincidencia
    de palabras (BM25), los reordena con un reranker según su relevancia para la
    pregunta y envía los ``context_k`` mejores al LLM.
    Si detecta riesgo emocional, devuelve un mensaje de apoyo sin ejecutar el RAG.
    Devuelve la respuesta y la lista de chunks recuperados.
    """
    if candidate_k < 1 or context_k < 1:
        raise ValueError("candidate_k y context_k deben ser mayores que cero.")

    # Primero comprueba si hay riesgo emocional antes de ejecutar el RAG
    if detect_emotional_risk(question, chat_model):
        log_escalation(question)  # Guarda el caso en escalation.log
        return EMOTIONAL_SUPPORT_MESSAGE, [] # [] = no hay chunks recuperados, porque no se llegó a buscar en Chroma

    vector_store = get_vector_store(embeddings)  # Abre Chroma (solo la primera vez)

    # @YOLANDA: antes la función aceptaba un parámetro ``k``, pero la búsqueda
    # usaba siempre 12 candidatos y el contexto siempre se limitaba a 8. Esto
    # hacía que cambiar ``k`` en una prueba no tuviera efecto. Separamos ambos
    # límites para poder ajustar y evaluar recuperación y contexto por separado.
    results_with_scores = vector_store.similarity_search_with_score(
        question,
        k=candidate_k,
    )

    # Candidatos de la búsqueda por embeddings (sin la distancia, ya no se usa)
    candidates = [doc for doc, score in results_with_scores]

    # Búsqueda por palabras clave (BM25) y unión con los candidatos de embeddings
    if bm25_k > 0:
        candidates = merge_candidates(candidates, bm25_search(question, vector_store, k=bm25_k))

    # El reranker reordena los candidatos según si responden a la pregunta
    # y se queda con los context_k mejores
    retrieved_docs = rerank(question, candidates, top_k=context_k)

    # Descarta chunks con contenido vacío o insignificante
    retrieved_docs = [d for d in retrieved_docs if len(d.page_content.strip()) > 10]

    # DEBUG: muestra en terminal los chunks recuperados
    for i, d in enumerate(retrieved_docs, 1):
        print(f"\n--- RECUPERADO #{i} ---")
        print("fuente:", Path(d.metadata.get("source", "")).name, "página:", _display_page(d.metadata))
        print(d.page_content)

    if not retrieved_docs:
        return "No encuentro información específica sobre ese tema. Te recomiendo consultarlo con tu oncólogo o equipo médico de referencia.", []   

    # Construye el contexto uniendo todos los chunks con su fuente y página
    context_parts = []
    for d in retrieved_docs:
        source = d.metadata.get("source", "unknown")
        page = _display_page(d.metadata)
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
