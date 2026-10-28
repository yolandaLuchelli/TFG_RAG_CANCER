"""
Bot de Telegram que responde con el RAG. Uso, desde la raíz:
    python app/telegram_bot.py

Mientras el script está en marcha, el bot responde en Telegram en
t.me/asistente_oncologico_bot (comando /start para empezar).

Cómo funciona: la persona escribe al bot, el mensaje llega a los servidores de
Telegram, este script lo recoge, lo pasa por el RAG y devuelve la respuesta a
Telegram, que se la muestra a la persona. Cada chat es privado: cada persona
solo ve su conversación.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings, ChatHuggingFace
from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from cancer_rag.rag_core import answer_with_rag
from cancer_rag.logging_utils import log_telegram

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")

# Modelos, igual que en main.py
llm = HuggingFaceEndpoint(repo_id=LLM_MODEL, provider="featherless-ai", temperature=LLM_TEMPERATURE,
                          max_new_tokens=LLM_MAX_TOKENS, huggingfacehub_api_token=HF_TOKEN)
chat_model = ChatHuggingFace(llm=llm, temperature=LLM_TEMPERATURE)
embeddings = HuggingFaceEndpointEmbeddings(repo_id=EMBEDDING_MODEL, huggingfacehub_api_token=HF_TOKEN)

BIENVENIDA = (
    "Hola, soy un asistente de información para pacientes oncológicos.\n\n"
    "Puedo responder dudas sobre melanoma, cáncer de mama y colorrectal, y sobre "
    "aspectos generales del cáncer, a partir de guías oficiales para pacientes. "
    "En cada respuesta te indico de qué guía y página sale la información.\n\n"
    "Es un prototipo de Trabajo Fin de Grado: no sustituye a tu médico ni a tu equipo "
    "de referencia."
)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(BIENVENIDA) # contesta con el texto de bienvenida al recibir /start


async def responder(update: Update, context: ContextTypes.DEFAULT_TYPE):
    pregunta = update.message.text #Saca el texto que ha escrito la persona y lo guarda en pregunta.
    await update.message.chat.send_action("typing")   # muestra "escribiendo..."
    try:
        respuesta, docs = answer_with_rag(pregunta, chat_model, embeddings) #Llama al RAG, que devuelve la respuesta y los chunks usados.
    except Exception as e: #Si el RAG falla, en vez de que el bot se rompa: pone un mensaje de disculpa como respuesta, deja docs vacío y escribe el error en la terminal.
        respuesta = "Ha habido un problema al procesar tu pregunta. Inténtalo de nuevo en un momento."
        docs = []
        print(f"[ERROR] {e!r}")
    log_telegram(update.effective_chat.id, pregunta, respuesta, docs) # Guarda la conversación en logs/telegram/<chat_id>.log, un archivo por usuario
    await update.message.reply_text(respuesta) #Envía la respuesta a la persona.


if __name__ == "__main__":
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build() #Crea el bot y se guarda en app
    app.add_handler(CommandHandler("start", start)) # registra una regla: cuando llegue /start, ejecuta start
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, responder)) # cuando llegue texto que no sea comando, ejecuta responder
    print("[OK] Bot en marcha. Ctrl+C para parar.") 
    app.run_polling()  # Arranca el bot: recoge los mensajes nuevos de Telegram y aplica las reglas registradas.