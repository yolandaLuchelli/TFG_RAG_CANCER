import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Rutas base ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]  # Raíz del proyecto (TFG_RAG_CANCER/)

DATA_DIR         = BASE_DIR / "data"
PERSIST_DIR      = str(BASE_DIR / "chroma_db")
PROMPTS_DIR      = BASE_DIR / "prompts"
LOGS_DIR         = BASE_DIR / "logs"

# ── ChromaDB ─────────────────────────────────────────────────
COLLECTION_NAME  = "cancer_rag"

# ── Modelos ──────────────────────────────────────────────────
EMBEDDING_MODEL  = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
LLM_MODEL        = "Qwen/Qwen2.5-7B-Instruct"
LLM_TEMPERATURE  = 0
LLM_MAX_TOKENS   = 2048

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