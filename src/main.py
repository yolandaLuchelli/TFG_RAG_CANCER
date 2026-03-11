import os
from dotenv import load_dotenv
from pathlib import Path  
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings, ChatHuggingFace
from langchain_community.vectorstores import Chroma  # Base de datos vectorial (persistente)

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not HF_TOKEN:
    raise ValueError("HUGGINGFACEHUB_API_TOKEN not found in .env file")

BASE_DIR = Path(__file__).resolve().parents[1]  # Sube 2 niveles desde src/main.py hasta la raíz del proyecto
PERSIST_DIR = str(BASE_DIR / "chroma_db")  # Ruta donde se guardará Chroma en disco (convertida a str por compatibilidad)
COLLECTION_NAME = "cancer_rag"  # Nombre de la colección dentro de Chroma
PROMPT_PATH = BASE_DIR / "prompts" / "rag_prompt.txt"

with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    PROMPT_TEMPLATE = f.read()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    temperature=0,
    huggingfacehub_api_token=HF_TOKEN,
)# Inicializa el modelo LLM que generará las respuestas

chat_model = ChatHuggingFace(llm=llm)

embeddings = HuggingFaceEndpointEmbeddings(
    repo_id="sentence-transformers/all-mpnet-base-v2",
    huggingfacehub_api_token=HF_TOKEN,
) # Inicializa el modelo que crea vectores (embeddings)

def answer_with_rag(question: str, k: int = 6) -> str:
    """
    Responde una pregunta usando RAG clásico: retrieve top-k + prompt + LLM.
    """
    vector_store = Chroma(  # Abre la base Chroma ya persistida
        persist_directory=PERSIST_DIR,  # Misma carpeta donde se guardó el índice
        embedding_function=embeddings,  # Misma función de embeddings (para la query)
        collection_name=COLLECTION_NAME, # Misma colección
    )

    #retrieved_docs = vector_store.similarity_search(question, k=k)  # Busca los k chunks más similares a la pregunta
    retrieved_docs = vector_store.max_marginal_relevance_search(question, k=k, fetch_k=20)
    # Filtrar chunks con muy poco texto (suelen ser portadas o títulos)
    filtered_docs = []

    for d in retrieved_docs:
        text = d.page_content.strip()  # quitar espacios al inicio y final

        if len(text) < 80:  # si el chunk es muy corto
            continue        # lo ignoramos

        # eliminar texto con muy pocas palabras únicas (portadas repetitivas)
        words = text.split() # dividir el texto en palabras
        if len(set(words)) < 10: # contar palabras únicas (set elimina repetidas)
            continue # si hay muy pocas, probablemente es una portada → ignorar

        filtered_docs.append(d)  # guardar chunk válido

    retrieved_docs = filtered_docs  # reemplazar lista original por la filtrada
    # DEBUG: ver qué chunks se han recuperado
    for i, d in enumerate(retrieved_docs, 1):
        print(f"\n--- RETRIEVED #{i} ---")
        print("source:", Path(d.metadata.get("source","")).name, "page:", d.metadata.get("page"))
        print(d.page_content)

    if not retrieved_docs:  # Si no recupera nada
        return "I don't know based on the available documents."  

    context_parts = []
    for d in retrieved_docs:
        source = Path(d.metadata.get("source", "unknown")).name
        page = d.metadata.get("page", "unknown")

        context_parts.append(
            f"[Source: {source}, Page: {page}]\n{d.page_content}"
        )

    context = "\n\n".join(context_parts)

    prompt = PROMPT_TEMPLATE.format(
        context=context,
        question=question
    )

    response = chat_model.invoke(prompt)
    return response.content  # Llama al LLM con el prompt y devuelve solo el texto de respuesta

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

    prompt = PROMPT_TEMPLATE.format(
        context="",
        question=question
    )

    response = chat_model.invoke(prompt)

    return response.content

def chat_loop():
    """Bucle de chat por terminal: lee una pregunta, llama al RAG y muestra la respuesta."""
    
    print("\n=== Cancer RAG Chat ===")  
    print("Type 'exit' to quit.\n")  

    while True:  
        
        question = input("You: ").strip()  
        # Lee la pregunta escrita por el usuario en la terminal
        # .strip() elimina espacios al inicio y final

        if question.lower() in {"exit", "quit"}: # Si el usuario escribe "exit" o "quit"
            break  

        try:
            rag_answer = answer_with_rag(question, k=6)
            # Llama a la función RAG que:
            # 1. Busca los 5 chunks más relevantes en Chroma
            # 2. Construye el contexto
            # 3. Envía el prompt al modelo GPT
            # 4. Devuelve la respuesta generada
            llm_prompt_answer = answer_with_llm_and_prompt(question)
            llm_answer = answer_with_llm(question)
            
            print("\nRAG answer:")
            print(rag_answer)

            print("\nLLM + Prompt answer:")
            print(llm_prompt_answer)

            print("\nLLM only answer:")
            print(llm_answer)

        except Exception as e:
            # Si ocurre algún error (API caída, error de red, etc.)
            print("[ERROR] Failed to answer:", repr(e))
            # Se muestra el error pero el chat sigue funcionando


if __name__ == "__main__":  # Ejecutar con: python src/main.py
    chat_loop()  # Se inicia el chat que usa el índice ya creado