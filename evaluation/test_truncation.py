import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_huggingface import HuggingFaceEndpointEmbeddings
from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL

emb = HuggingFaceEndpointEmbeddings(repo_id=EMBEDDING_MODEL, huggingfacehub_api_token=HF_TOKEN)

final_1 = "La supervivencia a 5 años en el estadio I es de más del 98%."
final_2 = "La quimioterapia puede producir náuseas y vómitos."

# Control: principio corto, el final siempre se lee, deben salir distintos
corto = "casa " * 10
a = emb.embed_query(corto + final_1)
b = emb.embed_query(corto + final_2)
print("Corto (unos 10 tokens):", "IGUALES" if a == b else "DISTINTOS")

# Prueba: principio de unos 150 tokens, el final queda pasado el 128
largo = "casa " * 150
a = emb.embed_query(largo + final_1)
b = emb.embed_query(largo + final_2)
print("Largo (unos 150 tokens):", "IGUALES" if a == b else "DISTINTOS")