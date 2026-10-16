from cancer_rag.config import EMOTIONAL_PROMPT_PATH, ESCALATION_LOG
from datetime import datetime
import unicodedata

#abre y lee el archivo
with open(EMOTIONAL_PROMPT_PATH, "r", encoding="utf-8") as f:
    EMOTIONAL_PROMPT_TEMPLATE = f.read() #lee todo el contenido del archivo de golpe y lo guarda como texto en EMOTIONAL_PROMPT_TEMPLATE.

def detect_emotional_risk(question: str, chat_model) -> bool:
    """
    Devuelve True si detecta riesgo emocional en la pregunta del usuario.
    """
    prompt = EMOTIONAL_PROMPT_TEMPLATE.format(question=question)
    response = chat_model.invoke(prompt)

    # @YOLANDA: antes se buscaba la subcadena "SI". Esto no reconocía "SÍ"
    # por la tilde y marcaba como riesgo respuestas como "NO, sin riesgo",
    # porque también contienen las letras "si". Normalizamos tildes y solo
    # aceptamos la etiqueta completa que exige el prompt: "SI".
    label = unicodedata.normalize("NFD", response.content.strip().upper())
    label = "".join(char for char in label if unicodedata.category(char) != "Mn")
    return label == "SI"

def log_escalation(question: str):
    """
    Guarda en escalation.log los casos donde se detectó riesgo emocional.
    """
    with open(ESCALATION_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M')}] ESCALACIÓN EMOCIONAL\n")
        f.write(f"Pregunta: {question}\n")
        f.write("-" * 40 + "\n")

EMOTIONAL_SUPPORT_MESSAGE = (
    "Entiendo que no es fácil lo que estás viviendo. "
    "Este asistente puede ayudarte con dudas médicas, pero para lo que "
    "me estás contando, hablar con tu médico o un psicólogo especializado "
    "en oncología será mucho más útil que cualquier cosa que yo pueda decirte."
)
