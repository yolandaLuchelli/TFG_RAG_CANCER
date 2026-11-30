import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Rutas base ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]  # Raíz del proyecto (TFG_RAG_CANCER/)
DATA_DIR         = BASE_DIR / "data"
PERSIST_DIR      = str(BASE_DIR / "chroma_db_bge_v3") #se convierte a str porque Chroma espera una cadena de texto, no un objeto Path
PROMPTS_DIR      = BASE_DIR / "prompts"
LOGS_DIR         = BASE_DIR / "logs"
TELEGRAM_LOGS_DIR = LOGS_DIR / "telegram"

# ── ChromaDB ─────────────────────────────────────────────────
COLLECTION_NAME  = "cancer_rag" #El nombre de la "tabla" dentro de la base de datos vectorial Chroma.

# ── Modelos ──────────────────────────────────────────────────
#EMBEDDING_MODEL  = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
EMBEDDING_MODEL  = "BAAI/bge-m3"
RERANKER_MODEL   = "BAAI/bge-reranker-v2-m3"
RERANKER_URL     = f"https://router.huggingface.co/hf-inference/models/{RERANKER_MODEL}"
#LLM_MODEL        = "Qwen/Qwen2.5-7B-Instruct"
#LLM_MODEL        = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
LLM_MODEL        = "google/gemma-3-27b-it"
LLM_TEMPERATURE  = 0 #mas bajo = menos aleatorio el modelo
LLM_MAX_TOKENS   = 2048 #longitud máxima de la respuesta generada.

# ── Prompts ──────────────────────────────────────────────────
RAG_PROMPT_PATH       = PROMPTS_DIR / "rag_prompt.txt"
NO_RAG_PROMPT_PATH    = PROMPTS_DIR / "no_rag_prompt.txt"
EMOTIONAL_PROMPT_PATH = PROMPTS_DIR / "emotional_detection_prompt.txt"

# ── Logs ─────────────────────────────────────────────────────
CONVERSATIONS_LOG = LOGS_DIR / "conversations.log"
ESCALATION_LOG    = LOGS_DIR / "escalation.log"
INDEXING_LOG      = LOGS_DIR / "indexing.log"

# ── API Key ──────────────────────────────────────────────────
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not HF_TOKEN:
    raise ValueError("No se encontró HUGGINGFACEHUB_API_TOKEN en el archivo .env")

# Mensaje que ven los usuarios cuando no se puede contactar con la API
SERVICE_UNAVAILABLE_MESSAGE = (
    "En este momento no puedo conectar con el servicio que genera las respuestas. "
    "Inténtalo de nuevo en unos minutos. Si tu duda es urgente, contacta con tu "
    "equipo médico."
)