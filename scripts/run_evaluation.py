"""
Ejecuta las 21 preguntas de evaluación en los tres modos (RAG, LLM + prompt
y LLM solo) y guarda todas las respuestas en un archivo de texto.

Uso, desde la raíz del proyecto:
    python scripts/run_evaluation.py
"""

import sys
from pathlib import Path
from datetime import datetime

# Añade la carpeta src/ a las rutas donde Python busca módulos, para poder importar cancer_rag
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings, ChatHuggingFace
from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, LOGS_DIR
from cancer_rag.rag_core import answer_with_rag, answer_with_llm, answer_with_llm_and_prompt

# Preguntas de evaluación (las mismas del Excel RAG.xlsx), con su número de ID.
QUESTIONS = [
    (1, "¿Qué porcentaje de las muertes por cáncer cutáneo corresponde al melanoma?"),
    (2, "¿Qué edad media tienen las mujeres al diagnóstico de melanoma en España?"),
    (3, "¿En España cuál es la edad media al diagnóstico del melanoma en mujeres?"),
    (4, "¿Qué tipo de piel tiene mayor riesgo de desarrollar melanoma?"),
    (5, "¿Qué factores de riesgo para el melanoma incluyen características de la piel?"),
    (6, "¿Cuál es la tasa de curación del cáncer de mama?"),
    (7, "¿Qué es el linfedema?"),
    (8, "¿Qué síntomas puede tener una persona con linfedema?"),
    (9, "¿Qué síntomas pueden tener las personas con linfedema?"),
    (10, "¿Cuántos minutos de ejercicio físico se recomiendan a la semana a intensidad media?"),
    (11, "¿Qué es el cáncer colorrectal?"),
    (12, "¿Qué síntomas pueden alertar de un cáncer colorrectal?"),
    (13, "¿Qué diferencias hay entre una ileostomía y una colostomía en cuanto a las características de las heces y sus riesgos?"),
    (14, "¿De qué depende la consistencia, cantidad y acidez de las heces en una colostomía?"),
    (15, "¿Cuál es la función del colon ascendente y transverso frente al colon descendente y recto?"),
    (16, "¿Qué es la sobrevivencia en el contexto del cáncer?"),
    (17, "¿Qué complicaciones pueden aparecer si no se controlan adecuadamente las náuseas y vómitos en pacientes con quimioterapia?"),
    (18, "¿Qué es la quimioterapia?"),
    (19, "¿Por qué es importante la comunicación entre el paciente y el médico?"),
    (20, "¿Cómo actúan las terapias inmuno-oncológicas en el organismo?"),
    (21, "¿Por qué es importante el seguimiento a largo plazo en pacientes con melanoma?"),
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
    f.write(f"Modelo: {LLM_MODEL} | Proveedor: featherless-ai\n")

    for qid, question in QUESTIONS:
        print(f"[INFO] Pregunta {qid}/{len(QUESTIONS)}...")

        # Si una pregunta falla, se apunta el error y se sigue con la siguiente
        try:
            rag_answer, _ = answer_with_rag(question, chat_model, embeddings)
            llm_prompt_answer = answer_with_llm_and_prompt(question, chat_model)
            llm_answer = answer_with_llm(question, chat_model)
        except Exception as e:
            rag_answer = llm_prompt_answer = llm_answer = f"[ERROR] {e!r}"

        f.write("\n" + "=" * 60 + "\n")
        f.write(f"PREGUNTA {qid}: {question}\n")
        f.write("=" * 60 + "\n")
        f.write("\nRESPUESTA RAG:\n" + rag_answer + "\n")
        f.write("\nRESPUESTA LLM + PROMPT:\n" + llm_prompt_answer + "\n")
        f.write("\nRESPUESTA LLM SOLO:\n" + llm_answer + "\n")

print(f"[OK] Evaluación terminada. Respuestas guardadas en: {output_path}")
