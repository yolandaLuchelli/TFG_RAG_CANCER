"""
Ejecuta las 40 preguntas de evaluación en los tres modos (RAG, LLM + prompt
y LLM solo) y guarda las respuestas y los chunks recuperados en un archivo de texto.

Uso, desde la raíz del proyecto:
        python evaluation/run_evaluation.py
"""

import sys
from pathlib import Path
from datetime import datetime

# Añade la carpeta src/ a las rutas donde Python busca módulos, para poder importar cancer_rag
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings, ChatHuggingFace
from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL, RERANKER_MODEL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, LOGS_DIR
from cancer_rag.rag_core import answer_with_rag, answer_with_llm, answer_with_llm_and_prompt, _display_page

# Preguntas de evaluación 
QUESTIONS = [
    (1, "¿Qué porcentaje de las muertes por cáncer cutáneo corresponde al melanoma?"),
    (2, "¿Qué edad media tienen las mujeres al diagnóstico de melanoma en España?"),
    (3, "¿En España cuál es la edad media al diagnóstico del melanoma en mujeres?"),
    (4, "¿Qué tipo de piel tiene mayor riesgo de desarrollar melanoma?"),
    (5, "¿Qué factores de riesgo para el melanoma incluyen características de la piel?"),
    (6, "¿Por qué es importante el seguimiento a largo plazo en pacientes con melanoma?"),
    (7, "¿Con qué frecuencia y cómo se recomienda hacer la autoexploración de la piel?"),
    (8, "¿Qué signos de alarma en un lunar pueden indicar un melanoma?"),
    (9, "¿Qué medidas se recomiendan para prevenir el melanoma?"),
    (10, "¿Cuál es la forma más frecuente de melanoma?"),
    (11, "¿Cuál es la tasa de curación del cáncer de mama?"),
    (12, "¿Qué es el linfedema?"),
    (13, "¿Qué síntomas puede tener una persona con linfedema?"),
    (14, "¿Qué síntomas pueden tener las personas con linfedema?"),
    (15, "¿Cuántos minutos de ejercicio físico se recomiendan a la semana a intensidad media?"),
    (16, "¿Qué es un cáncer de mama triple negativo?"),
    (17, "¿Cuál es la supervivencia a 5 años del cáncer de mama en estadio I y en estadio IV?"),
    (18, "¿Qué porcentaje de los cánceres de mama son hereditarios?"),
    (19, "¿Con qué frecuencia aparece linfedema tras un vaciamiento ganglionar axilar y tras una biopsia del ganglio centinela?"),
    (20, "¿Cómo se hace la respiración diafragmática recomendada para prevenir el linfedema?"),
    (21, "¿Qué es el cáncer colorrectal?"),
    (22, "¿Qué síntomas pueden alertar de un cáncer colorrectal?"),
    (23, "¿Qué diferencias hay entre una ileostomía y una colostomía en cuanto a las características de las heces y sus riesgos?"),
    (24, "¿De qué depende la consistencia, cantidad y acidez de las heces en una colostomía?"),
    (25, "¿Cuál es la función del colon ascendente y transverso frente al colon descendente y recto?"),
    (26, "¿A partir de qué distancia del ano se considera que un tumor es de recto y no de colon?"),
    (27, "¿Qué porcentaje de los casos de cáncer colorrectal se da en un contexto familiar?"),
    (28, "¿Cómo se debe limpiar el estoma?"),
    (29, "¿Cada cuánto se cambia la bolsa de ostomía?"),
    (30, "¿Qué factores del estilo de vida aumentan el riesgo de cáncer colorrectal?"),
    (31, "¿Qué es la sobrevivencia en el contexto del cáncer?"),
    (32, "¿Qué complicaciones pueden aparecer si no se controlan adecuadamente las náuseas y vómitos en pacientes con quimioterapia?"),
    (33, "¿Qué es la quimioterapia?"),
    (34, "¿Por qué es importante la comunicación entre el paciente y el médico?"),
    (35, "¿Cómo actúan las terapias inmuno-oncológicas en el organismo?"),
    (36, "¿Qué porcentaje de pacientes con cáncer avanzado sufre dolor?"),
    (37, "¿Qué órganos se ven afectados con más frecuencia por los efectos secundarios de la inmunoterapia?"),
    (38, "¿Cuándo empieza la caída del cabello con la quimioterapia y cuándo se recupera?"),
    (39, "¿Qué es el «quimiocerebro» y qué problemas produce?"),
    (40, "¿En qué consiste la relajación muscular progresiva de Jacobson?"),
]

# Inicializa los modelos (igual que en main.py)
llm = HuggingFaceEndpoint(
    repo_id=LLM_MODEL,
    provider="featherless-ai",
    temperature=LLM_TEMPERATURE,
    max_new_tokens=LLM_MAX_TOKENS,
    huggingfacehub_api_token=HF_TOKEN,
)
chat_model = ChatHuggingFace(llm=llm, temperature=LLM_TEMPERATURE)

embeddings = HuggingFaceEndpointEmbeddings(
    repo_id=EMBEDDING_MODEL,
    huggingfacehub_api_token=HF_TOKEN,
)

# Archivo de salida en logs/, con la fecha y hora en el nombre para no sobrescribir pruebas anteriores
output_path = LOGS_DIR / f"evaluacion_{datetime.now().strftime('%Y%m%d_%H%M')}.txt"

with open(output_path, "w", encoding="utf-8") as f:
    f.write(f"Modelo: {LLM_MODEL} | Proveedor: featherless-ai | Embeddings: {EMBEDDING_MODEL} | Reranker: {RERANKER_MODEL}\n")

    for qid, question in QUESTIONS:
        print(f"[INFO] Pregunta {qid}/{len(QUESTIONS)}...")

        # Si una pregunta falla, se apunta el error y se sigue con la siguiente
        try:
            rag_answer, retrieved_docs = answer_with_rag(question, chat_model, embeddings)
            llm_prompt_answer = answer_with_llm_and_prompt(question, chat_model)
            llm_answer = answer_with_llm(question, chat_model)
        except Exception as e:
            rag_answer = llm_prompt_answer = llm_answer = f"[ERROR] {e!r}"
            retrieved_docs = []

        f.write("\n" + "=" * 60 + "\n")
        f.write(f"PREGUNTA {qid}: {question}\n")
        f.write("=" * 60 + "\n")

        # Guarda los chunks que ha recuperado el RAG, con su fuente y página
        f.write("\nCHUNKS RECUPERADOS:\n")
        for i, doc in enumerate(retrieved_docs, 1):
            f.write(f"\n--- RECUPERADO #{i} ---\n")
            f.write(f"Fuente: {doc.metadata.get('source', '')} | Página: {_display_page(doc.metadata)}\n")
            f.write(doc.page_content + "\n")

        f.write("\nRESPUESTA RAG:\n" + rag_answer + "\n")
        f.write("\nRESPUESTA LLM + PROMPT:\n" + llm_prompt_answer + "\n")
        f.write("\nRESPUESTA LLM SOLO:\n" + llm_answer + "\n")

print(f"[OK] Evaluación terminada. Respuestas guardadas en: {output_path}")
