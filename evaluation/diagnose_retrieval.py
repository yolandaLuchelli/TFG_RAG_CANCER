"""
Diagnóstico de la recuperación hecho en la fase 1 (modelo de embeddings
paraphrase-multilingual-mpnet-base-v2 y después bge-m3, con la selección antigua:
12 candidatos, umbral de distancia de 1,4 veces la mejor y máximo 8 chunks).

Para las 7 preguntas en las que el RAG fallaba por recuperación (16, 17, 19,
20, 23, 32 y 39) busca los 50 chunks más parecidos, comprueba en qué posición
aparece el chunk con la respuesta y por qué no llegaba al modelo. Sirvió para
justificar el cambio de modelo de embeddings.

NOTA: el RAG actual usa 50 candidatos y un reranker, así que este script ya
no simula la selección real. Para evaluar la recuperación actual se usa
automatic_evaluation/run_benchmark.py.

Uso, desde la raíz del proyecto:
    python evaluation/diagnose_retrieval.py
"""

import sys
import unicodedata
from pathlib import Path
from datetime import datetime

# Añade la carpeta src/ a las rutas donde Python busca módulos, para poder importar cancer_rag
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL, PERSIST_DIR, COLLECTION_NAME, LOGS_DIR

# Pregunta, parte del nombre del PDF que tiene la respuesta y un trozo de texto
# que solo aparece en el chunk correcto
CASES = [
    (16, "¿Qué es un cáncer de mama triple negativo?",
     "Cancer-de-Mama-Guia", "se describen como tumores triple"),
    (17, "¿Cuál es la supervivencia a 5 años del cáncer de mama en estadio I y en estadio IV?",
     "SEOM", "más del 98%"),
    (19, "¿Con qué frecuencia aparece linfedema tras un vaciamiento ganglionar axilar y tras una biopsia del ganglio centinela?",
     "Recomendaciones_Seguimiento", "3-10%"),
    (20, "¿Cómo se hace la respiración diafragmática recomendada para prevenir el linfedema?",
     "GuiaLinfedema", "durante unos 4"),
    (23, "¿Qué diferencias hay entre una ileostomía y una colostomía en cuanto a las características de las heces y sus riesgos?",
     "ostomizadas", "riesgo de deshidrata"),
    (32, "¿Qué complicaciones pueden aparecer si no se controlan adecuadamente las náuseas y vómitos en pacientes con quimioterapia?",
     "TOXICIDAD", "desequilibrios electrol"),
    (39, "¿Qué es el «quimiocerebro» y qué problemas produce?",
     "sobrevivencia", "quimiocerebro"),
]

K_SEARCH = 50     # Cuántos chunks se miran en el diagnóstico
K_RAG = 12        # @YOLANDA: este diagnóstico solo considera 12 candidatos para seleccionar el contexto; el RAG actual utiliza 50 y un reranker.
FACTOR = 1.4
MAX_CHUNKS = 8


def norm(text: str) -> str:
    """Pasa a minúsculas y unifica tildes y espacios, para comparar textos sin fallos."""
    text = unicodedata.normalize("NFC", text or "").lower()
    return " ".join(text.split())


def is_good(doc, src_key: str, marker: str) -> bool:
    """True si el chunk es del PDF correcto y contiene el texto de la respuesta."""
    return norm(src_key) in norm(doc.metadata.get("source", "")) and norm(marker) in norm(doc.page_content)


embeddings = HuggingFaceEndpointEmbeddings(repo_id=EMBEDDING_MODEL, huggingfacehub_api_token=HF_TOKEN)
vector_store = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings, collection_name=COLLECTION_NAME)

# Todos los chunks guardados, para comprobar si la respuesta está indexada
everything = vector_store.get(include=["documents", "metadatas"])

lines = []
for qid, question, src_key, marker in CASES:
    lines.append("=" * 70)
    lines.append(f"PREGUNTA {qid}: {question}")

    # 1. ¿Está la respuesta en la base de datos?
    in_index = [
        meta.get("page") for text, meta in zip(everything["documents"], everything["metadatas"])
        if norm(src_key) in norm(meta.get("source", "")) and norm(marker) in norm(text)
    ]
    if not in_index:
        lines.append(f"  NO INDEXADO: ningún chunk de '{src_key}' contiene '{marker}'.")
        lines.append("  Causa probable: extracción del texto del PDF o filtro de chunks de ruido.")
        continue
    lines.append(f"  Indexado en {len(in_index)} chunk(s), página(s) {in_index}")

    for text, meta in zip(everything["documents"], everything["metadatas"]):
        if norm(src_key) in norm(meta.get("source", "")) and norm(marker) in norm(text):
            lines.append(f"\n  --- Chunk indexado, página {meta.get('page')} ---")
            lines.append(text)
    lines.append("")

    # 2. Búsqueda amplia y simulación del filtro de rag_core.py
    results = vector_store.similarity_search_with_score(question, k=K_SEARCH) #Busca los 50 chunks más parecidos a la pregunta. results es una lista de parejas (chunk, distancia), ordenada de más a menos parecido.
    best = results[0][1] #results[0] es el primer resultado (el más parecido) y [1] es su distancia
    limit = best * FACTOR #El umbral. Los chunks más lejos que esto se descartan.
    kept = [doc for doc, score in results[:K_RAG] if score <= limit][:MAX_CHUNKS]
    #De los 12 chunks más parecidos se queda con los que no superan el umbral, hasta un máximo de 8: esos son los que el LLM lee de verdad.

    found = False
    for rank, (doc, score) in enumerate(results, 1):
        if is_good(doc, src_key, marker): #¿Este chunk es el de la respuesta? Si no lo es, pasa al siguiente.
            found = True
            if any(doc.page_content == k.page_content for k in kept):  #¿Está este chunk dentro de kept?
                reason = "SÍ llega al modelo (revisar la generación)"
            elif rank > K_RAG:  #Si no, ¿está más allá de la posición 12?
                reason = f"queda fuera de los {K_RAG} primeros"
            elif score > limit:  #Si no, ¿su distancia supera el umbral?
                reason = f"descartado por el umbral (límite {limit:.3f})"  
            else:  #Si no es nada de lo anterior, es que no cupo en el máximo de 8.
                reason = f"descartado por el máximo de {MAX_CHUNKS} chunks"
            lines.append(f"  Posición {rank} | distancia {score:.3f} (mejor {best:.3f}) | página {doc.metadata.get('page')} -> {reason}")
            lines.append(f"  Texto del chunk encontrado:\n{doc.page_content}")
            break
    if not found:
        lines.append(f"  No aparece en los {K_SEARCH} chunks más parecidos: el embedding no lo relaciona con la pregunta.")

text = "\n".join(lines)
print(text)

output_path = LOGS_DIR / f"diagnostico_recuperacion_{datetime.now().strftime('%Y%m%d_%H%M')}.txt"
output_path.write_text(text, encoding="utf-8")
print(f"\n[OK] Guardado en: {output_path}")