import time
import requests
from cancer_rag.config import HF_TOKEN, RERANKER_URL


def rerank(question: str, docs: list, top_k: int) -> list:
    """
    Reordena los chunks según lo bien que responden a la pregunta y devuelve
    los top_k mejores. Usa el reranker de Hugging Face: recibe pares
    (pregunta, chunk) y devuelve una puntuación de relevancia para cada uno.
    Reintenta hasta 3 veces si la API falla.
    """
    if not docs:
        return []

    pairs = [{"text": question, "text_pair": d.page_content} for d in docs] #crea un diccionario por chunk, con la pregunta y el texto del chunk

    for intento in range(3): #hasta 3 intentos si la API falla (timeouts o errores del servidor)
        try:
            response = requests.post(
                RERANKER_URL,
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
                json={"inputs": pairs},
                timeout=60,
            ) #Manda los pares al modelo. headers lleva mi token, json los datos, timeout=60 corta a los 60 segundos si no contesta.
            response.raise_for_status() #Si la API devuelve un error, lanza una excepción en vez de seguir con datos malos.
            break #ha ido bien: sale del bucle de intentos
        except Exception as e:
            if intento == 2: #tercer fallo: deja que el error suba (las interfaces muestran el mensaje de API no disponible)
                raise
            print(f"[AVISO] Reranker falló ({e}), reintentando en 10 s...")
            time.sleep(10) #espera antes de volver a intentarlo

    # La API devuelve los resultados dentro de una lista extra: [0] la abre
    # y el bucle saca la puntuación de cada chunk
    scores = [item["score"] for item in response.json()[0]] 

    # Empareja cada chunk con su puntuación, ordena de mayor a menor y corta
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    # zip empareja cada chunk con su puntuación (chunk, puntuación).
    # sorted ordena por la puntuación (x[1]); reverse=True pone primero las más altas,
    # porque el reranker da un valor de 0 a 1 y cuanto más alto, más relevante.
    return [doc for doc, score in ranked[:top_k]] #se queda con los top_k (8) primeros y devuelve solo los chunks