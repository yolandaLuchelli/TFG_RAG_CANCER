import sys
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cancer_rag.config import HF_TOKEN

headers = {"Authorization": f"Bearer {HF_TOKEN}"}
base = "https://router.huggingface.co/hf-inference/models"

# 1. bge-m3: pedir el embedding de una frase
try:
    r = requests.post(f"{base}/BAAI/bge-m3/pipeline/feature-extraction",
                      headers=headers, json={"inputs": "Hola"}, timeout=30)
    print("bge-m3:", r.status_code, r.text[:200])
except Exception as e:
    print("bge-m3: ERROR", e)

# 2. Reranker: puntuar un par pregunta-fragmento
try:
    r = requests.post(f"{base}/BAAI/bge-reranker-v2-m3",
                      headers=headers,
                        json={"inputs": [{"text": "¿Qué es el quimiocerebro?",
                                        "text_pair": "El quimiocerebro son problemas de memoria y concentración tras el tratamiento."}]},
                      timeout=30)
    print("Reranker:", r.status_code, r.text[:200])
except Exception as e:
    print("Reranker: ERROR", e)