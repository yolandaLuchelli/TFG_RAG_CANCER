import sys
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cancer_rag.config import HF_TOKEN

url = "https://router.huggingface.co/hf-inference/models/BAAI/bge-m3/pipeline/feature-extraction"
headers = {"Authorization": f"Bearer {HF_TOKEN}"}

def embed(text):
    r = requests.post(url, headers=headers, json={"inputs": text}, timeout=60)
    r.raise_for_status()
    return r.json()

final_1 = "La supervivencia a 5 años en el estadio I es de más del 98%."
final_2 = "La quimioterapia puede producir náuseas y vómitos."

for n in [150, 600, 2000]:
    principio = "casa " * n
    a = embed(principio + final_1)
    b = embed(principio + final_2)
    print(f"Unos {n} tokens:", "IGUALES" if a == b else "DISTINTOS")