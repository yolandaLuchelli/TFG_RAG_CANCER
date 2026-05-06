import os
from dotenv import load_dotenv
from pathlib import Path  
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings, ChatHuggingFace
from langchain_chroma import Chroma # Base de datos vectorial (persistente)
from datetime import datetime

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not HF_TOKEN:
    raise ValueError("HUGGINGFACEHUB_API_TOKEN not found in .env file")

BASE_DIR = Path(__file__).resolve().parents[1]  # Sube 2 niveles desde src/main.py hasta la raíz del proyecto
PERSIST_DIR = str(BASE_DIR / "chroma_db")  # Ruta donde se guardará Chroma en disco (convertida a str por compatibilidad)
COLLECTION_NAME = "cancer_rag"  # Nombre de la colección dentro de Chroma
RAG_PROMPT_PATH = BASE_DIR / "prompts" / "rag_prompt.txt" # Ruta al archivo de prompt que se usa para el RAG
LLM_PROMPT_PATH = BASE_DIR / "prompts" / "no_rag_prompt.txt"
# Genera automáticamente un nombre de fichero único con la fecha y hora de inicio de la conversación
LOG_PATH = BASE_DIR / f"conversacion_{datetime.now().strftime('%Y-%m-%d_%H-%M')}.txt"
EMOTIONAL_PROMPT_PATH = BASE_DIR / "prompts" / "emotional_detection_prompt.txt"

with open(EMOTIONAL_PROMPT_PATH, "r", encoding="utf-8") as f:
    EMOTIONAL_PROMPT_TEMPLATE = f.read()
    
# Abre el archivo de prompt, lo lee (r->read) en formato UTF-8 y guarda el texto en PROMPT_TEMPLATE
# f es el archivo abierto
with open(RAG_PROMPT_PATH, "r", encoding="utf-8") as f:
    RAG_PROMPT_TEMPLATE = f.read()

with open(LLM_PROMPT_PATH, "r", encoding="utf-8") as f:
    LLM_PROMPT_TEMPLATE = f.read()

def save_to_log(text: str):
    """Guarda texto en el archivo de log."""
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text + "\n")

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct", # Nombre del modelo que se va a usar
    temperature=0, # Controla la aleatoriedad de las respuestas (0 = más preciso, menos creativo)
    huggingfacehub_api_token=HF_TOKEN, # token de la API de Hugging Face
)# Crea una conexión mediante la API de Hugging Face con un modelo LLM

chat_model = ChatHuggingFace(llm=llm) # Crea un modelo de chat compatible con LangChain usando el LLM conectado a Hugging Face mediante la API

embeddings = HuggingFaceEndpointEmbeddings(
    repo_id="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    huggingfacehub_api_token=HF_TOKEN,
) # Inicializa el modelo que crea vectores (embeddings)

def answer_with_rag(question: str, k: int = 8) -> str:
    """
    Responde una pregunta usando RAG clásico: retrieve top-k + prompt + LLM.
    Si detecta riesgo emocional en la pregunta, devuelve un mensaje de apoyo
    en lugar de buscar en los documentos.
    """
    # Detección de riesgo emocional antes de ejecutar el RAG
    prompt_deteccion = EMOTIONAL_PROMPT_TEMPLATE.format(question=question)
    deteccion = chat_model.invoke(prompt_deteccion)
    riesgo_emocional = "SI" in deteccion.content.upper()
    
    if riesgo_emocional:
        # Si hay riesgo emocional, devolvemos un mensaje de apoyo y no ejecutamos el RAG
        mensaje_apoyo = (
            "Entiendo que no es fácil lo que estás viviendo. "
            "Este asistente puede ayudarte con dudas médicas, pero para lo que "
            "me estás contando, hablar con tu médico o un psicólogo especializado "
            "en oncología será mucho más útil que cualquier cosa que yo pueda decirte."
        )
        return mensaje_apoyo, []

    vector_store = Chroma(  # Abre la base Chroma ya persistida
        persist_directory=PERSIST_DIR,  # Misma carpeta donde se guardó el índice
        embedding_function=embeddings,  # Misma función de embeddings (para la query)
        collection_name=COLLECTION_NAME, # Misma colección
    )

    #retrieved_docs = vector_store.similarity_search(question, k=k)  # Busca los k chunks más similares a la pregunta
    #retrieved_docs = vector_store.max_marginal_relevance_search(question, k=k, fetch_k=40) # Recupera k chunks relevantes usando MMR; primero busca fetch_k candidatos y luego elige los mejores k
    # Busca los 12 chunks más similares a la pregunta, devolviendo también su puntuación
    results_with_scores = vector_store.similarity_search_with_score(question, k=12)

    if results_with_scores:
        # La puntuación del chunk más similar (el primero, que es el mejor)
        best_score = results_with_scores[0][1]
    
        # Filtra: solo acepta chunks cuya puntuación no sea peor que el 40% del mejor
        # En Chroma, menor puntuación = más similar (es distancia, no similitud)
        # Por eso usamos <= en lugar de >=
        retrieved_docs = [
            doc for doc, score in results_with_scores
            if score <= best_score * 1.4  # acepta hasta un 40% peor que el mejor
        ][:8]  # se queda con los 8 primeros que pasen el filtro
    else:
        retrieved_docs = []  # si no hay resultados, lista vacía

    # Validación de seguridad: solo nos quedamos con fragmentos que tengan algo de texto real
    retrieved_docs = [d for d in retrieved_docs if len(d.page_content.strip()) > 10]
    # DEBUG: ver qué chunks se han recuperado
    
    for i, d in enumerate(retrieved_docs, 1):
        print(f"\n--- RETRIEVED #{i} ---")
        print("source:", Path(d.metadata.get("source","")).name, "page:", d.metadata.get("page"))
        print(d.page_content)

    if not retrieved_docs:  # Si no recupera nada
        return "No lo sé basándome en los documentos disponibles.", []

    context_parts = []
    for d in retrieved_docs:
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "unknown")

        context_parts.append(
            f"[Source: {source}, Page: {page}]\n{d.page_content}"
        )

    context = "\n\n".join(context_parts) #Une todos los chunks en un solo string separado por líneas.

    prompt = RAG_PROMPT_TEMPLATE.format(
        context=context,
        question=question
    )

    response = chat_model.invoke(prompt)
    return response.content, retrieved_docs  # Llama al LLM con el prompt y devuelve el texto de respuesta y los chunks

def answer_with_llm(question: str) -> str:
    """
    Responde usando únicamente el modelo LLM (sin prompt y sin RAG).
    """

    response = chat_model.invoke(question)

    return response.content

def answer_with_llm_and_prompt(question: str) -> str:
    """
    Responde usando el modelo LLM con el prompt del sistema pero sin RAG.
    """

    prompt = LLM_PROMPT_TEMPLATE.format(
        question=question
    )

    response = chat_model.invoke(prompt)

    return response.content

def chat_loop():
    """Bucle de chat por terminal: lee una pregunta, llama al RAG y muestra la respuesta."""
    
    print("=== Chat RAG sobre Cáncer ===")
    print("Escribe 'salir' para terminar.") 

    while True:  
        
        question = input("Pregunta: ").strip()  
        # Lee la pregunta escrita por el usuario en la terminal
        # .strip() elimina espacios al inicio y final

        if question.lower() in {"exit", "salir"}: # Si el usuario escribe "exit" o "quit"
            break  

        try:
            rag_answer, retrieved_docs = answer_with_rag(question, k=8)
            # Llama a la función RAG que:
            # 1. Busca los 5 chunks más relevantes en Chroma
            # 2. Construye el contexto
            # 3. Envía el prompt al modelo GPT
            # 4. Devuelve la respuesta generada
            llm_prompt_answer = answer_with_llm_and_prompt(question)
            llm_answer = answer_with_llm(question)
            
            print("\nRespuesta RAG:")
            print(rag_answer)

            print("\nRespuesta LLM + Prompt:")
            print(llm_prompt_answer)

            print("\nRespuesta LLM solo:")
            print(llm_answer)

            save_to_log("\n" + "=" * 60)
            save_to_log(f"USUARIO: {question}")
            save_to_log("=" * 60)

            save_to_log("\nCHUNKS RECUPERADOS:")

            for i, d in enumerate(retrieved_docs, 1):
                source = Path(d.metadata.get("source", "")).name
                page = d.metadata.get("page", "unknown")

                save_to_log(f"\n--- RECUPERADO #{i} ---")
                save_to_log(f"Fuente: {source} | Página: {page}")
                save_to_log(d.page_content)

            save_to_log("\nRESPUESTA RAG:")
            save_to_log(rag_answer)

            save_to_log("\n" + "-" * 40)

            save_to_log("RESPUESTA LLM + PROMPT:")
            save_to_log(llm_prompt_answer)

            save_to_log("\n" + "-" * 40)

            save_to_log("RESPUESTA LLM SOLO:")
            save_to_log(llm_answer)

            save_to_log("\n" + "=" * 60)

        except Exception as e:
            # Si ocurre algún error (API caída, error de red, etc.)
            print("[ERROR] No se pudo responder:", repr(e))
            # Se muestra el error pero el chat sigue funcionando


if __name__ == "__main__":  # Ejecutar con: python src/main.py
    chat_loop()  # Se inicia el chat que usa el índice ya creado