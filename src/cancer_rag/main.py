import sys
from pathlib import Path

# Añade src/ al path para que Python encuentre el paquete cancer_rag
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings, ChatHuggingFace
from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from cancer_rag.rag_core import answer_with_rag, answer_with_llm, answer_with_llm_and_prompt
from cancer_rag.logging_utils import log_conversation

load_dotenv()

# Inicializa el modelo LLM conectado a Hugging Face mediante la API
llm = HuggingFaceEndpoint(
    repo_id=LLM_MODEL,
    #provider="featherless-ai",
    provider="auto",
    temperature=LLM_TEMPERATURE,
    max_new_tokens=LLM_MAX_TOKENS,
    huggingfacehub_api_token=HF_TOKEN,
)

# Crea un modelo de chat compatible con LangChain
chat_model = ChatHuggingFace(llm=llm, temperature=LLM_TEMPERATURE)

# Inicializa el modelo de embeddings para buscar en ChromaDB
embeddings = HuggingFaceEndpointEmbeddings(
    repo_id=EMBEDDING_MODEL,
    huggingfacehub_api_token=HF_TOKEN,
)

def chat_loop():
    """Bucle de chat por terminal: lee una pregunta, llama al RAG y muestra la respuesta."""
    print("=== Chat RAG sobre Cáncer ===")
    print("Escribe 'salir' para terminar.")

    while True:
        question = input("Pregunta: ").strip()

        if question.lower() in {"exit", "salir"}:
            break
        if not question:
            print("Por favor, escribe una pregunta.")
            continue

        try:
            # Respuesta RAG (con recuperación de documentos)
            rag_answer, retrieved_docs = answer_with_rag(question, chat_model, embeddings)

            # Respuestas alternativas para comparación
            llm_prompt_answer = answer_with_llm_and_prompt(question, chat_model)
            llm_answer = answer_with_llm(question, chat_model)

            print("\nRespuesta RAG:")
            print(rag_answer)
            print("\nRespuesta LLM + Prompt:")
            print(llm_prompt_answer)
            print("\nRespuesta LLM solo:")
            print(llm_answer)

            # Guarda la conversación en conversations.log
            log_conversation(question, rag_answer, retrieved_docs, llm_prompt_answer, llm_answer)

        except Exception as e:
            print("[ERROR] No se pudo responder:", repr(e))

if __name__ == "__main__":
    chat_loop()