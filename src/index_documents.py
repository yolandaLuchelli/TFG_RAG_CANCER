import os
from dotenv import load_dotenv
from pathlib import Path  
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma # Base de datos vectorial (persistente)
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader  # Para cargar PDFs desde carpetas
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Para dividir texto en chunks
import re
import time
load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not HF_TOKEN:
    raise ValueError("HUGGINGFACEHUB_API_TOKEN not found in .env file")

BASE_DIR = Path(__file__).resolve().parents[1]  # Sube 2 niveles desde src/index_documents.py hasta la raíz del proyecto
DATA_DIR = BASE_DIR / "data"  # Ruta donde están los PDFs (carpeta data)
PERSIST_DIR = str(BASE_DIR / "chroma_db")  # Ruta donde se guardará Chroma en disco (convertida a str por compatibilidad)
COLLECTION_NAME = "cancer_rag"  # Nombre de la colección dentro de Chroma

embeddings = HuggingFaceEndpointEmbeddings(
    repo_id="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    huggingfacehub_api_token=HF_TOKEN,
) # Inicializa el modelo que crea vectores (embeddings)

def clean_text(text):
    text = text.replace('-\n', '')  # Une palabras cortadas
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)  # Une líneas del mismo párrafo
    text = re.sub(r'\s+', ' ', text)  # Limpia espacios extra
    return text.strip()
    
def load_pdf_documents():
    """Carga todos los PDFs de la carpeta data y devuelve una lista de Documents."""
    pdf_loader = DirectoryLoader(  # Crea un cargador que recorre una carpeta
        str(DATA_DIR),  # Carpeta raíz donde buscar archivos
        glob="**/*.pdf",  # Patrón: busca PDFs también en subcarpetas
        loader_cls=PyPDFLoader  # Para cada PDF encontrado usa PyPDFLoader
    )
    pdf_docs = pdf_loader.load()  # Carga todos los PDFs y los convierte en objetos Document
    for doc in pdf_docs:
        doc.page_content = clean_text(doc.page_content)
        # Extraemos solo el nombre del archivo de la ruta completa
        full_path = doc.metadata.get("source", "")
        doc.metadata["source"] = Path(full_path).name
    print(f"[INFO] Loaded {len(pdf_docs)} PDF documents from: {DATA_DIR}")  # Muestra cuántos Documents se cargaron
    return pdf_docs  # Devuelve la lista de Documents


def split_into_chunks(docs):
    """Divide los Documents en chunks más pequeños y devuelve la lista de chunks."""
    splitter = RecursiveCharacterTextSplitter(  # Crea un divisor de texto 
        chunk_size=800,  # Tamaño máximo aproximado de cada chunk (en caracteres)
        chunk_overlap=250,  # Solapamiento entre chunks para no perder contexto
        add_start_index=True  # Guarda en metadata el índice donde empieza cada chunk en el texto original
    )
    chunks = splitter.split_documents(docs)  # Aplica el split a la lista de Documents y crea chunks
    def is_noise_chunk(text: str) -> bool:
        text = text.strip()
        if len(text) < 80:
            return True
        words = text.lower().split()
        if len(set(words)) < 15:
            return True
        if text.count('...') > 3 or text.count('....') > 2:
            return True
        return False

    chunks = [c for c in chunks if not is_noise_chunk(c.page_content)]
    print(f"[INFO] Split into {len(chunks)} chunks.")  # Muestra cuántos chunks se generaron
    return chunks  # Devuelve los chunks


def build_or_update_chroma_index():
    """Crea/actualiza la base vectorial en disco: carga PDFs, chunking, embeddings y guardado."""
    docs = load_pdf_documents()  # Carga todos los PDFs desde data
    if not docs:  # Si no hay documentos cargados
        print("[WARNING] No PDFs found in /data. Add PDFs first and re-run.")  
        return  # Sale de la función

    chunks = split_into_chunks(docs)  # Divide los documentos en chunks

    vector_store = Chroma(  # Crea o abre una base Chroma persistente
        persist_directory=PERSIST_DIR,  # Carpeta en disco donde se guardan los datos
        embedding_function=embeddings,  # Función/modelo que transforma texto en vectores
        collection_name=COLLECTION_NAME, # Colección donde se guardarán los chunks
    )

    batch_size = 20 # Número de chunks que se procesan en cada lote

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        print(f"[INFO] Indexing batch {i // batch_size + 1} / {(len(chunks) + batch_size - 1) // batch_size}")
    
        for intento in range(3):  # hasta 3 intentos por batch
            try:
                print(f"  Intento {intento + 1}...")
                vector_store.add_documents(batch)
                print(f"  Batch OK")
                break
            except Exception as e:
                if intento < 2:
                    print(f"[WARN] Error en batch, reintentando en 5s... ({e})")
                    time.sleep(5)
                else:
                    print(f"[ERROR] Batch fallido tras 3 intentos: {e}")
                    raise

    print(f"[OK] Chroma index updated and saved to: {PERSIST_DIR}")  # Confirma dónde se guardó
    print("[OK] You can now run: python .\\src\\main.py to chat.")  # Instrucción rápida


if __name__ == "__main__":  #python src/index_documents.py
    build_or_update_chroma_index()
    # Se reconstruye el índice vectorial:
        # 1. Se cargan los PDFs
        # 2. Se dividen en chunks
        # 3. Se generan embeddings
        # 4. Se guardan en la base vectorial Chroma
