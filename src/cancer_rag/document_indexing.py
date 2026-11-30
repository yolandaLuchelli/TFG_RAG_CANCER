import re
import time
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma #base de datos vectorial donde se guardan los chunks convertidos en vectores.
from cancer_rag.config import DATA_DIR, PERSIST_DIR, COLLECTION_NAME
from cancer_rag.logging_utils import log_indexing

def clean_text(text: str) -> str:
    """Limpia el texto extraído de los PDFs."""
    # @YOLANDA: antes se borraba cualquier guion al final de línea, convirtiendo
    # intervalos como "15-\n20%" en "1520%". Ahora solo unimos cortes entre
    # letras (incluidas las tildes), conservando los guiones de los números.
    text = re.sub(r"([^\W\d_][ \t]*)-\r?\n(?=[ \t]*[^\W\d_])", r"\1", text)
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)     # Une líneas del mismo párrafo
    text = re.sub(r'\s+', ' ', text)                  # Elimina espacios extra
    return text.strip() #.strip(): quita espacios sobrantes al principio y al final.

def load_pdf_documents() -> list:
    """Carga todos los PDFs de la carpeta data/ y devuelve una lista de Documents."""
    # Recorre todas las subcarpetas de data/ buscando PDFs
    pdf_loader = DirectoryLoader(
        str(DATA_DIR),
        glob="**/*.pdf",      # ** significa que busca también en subcarpetas
        loader_cls=PyPDFLoader
    )
    pdf_docs = pdf_loader.load() #.load(): ejecuta la búsqueda y devuelve una lista de objetos Document de LangChain. 
    #Cada Document tiene dos partes: page_content (el texto) y metadata (diccionario con datos extra, como la ruta del archivo y el número de página).

    # Limpia el texto y simplifica la ruta al nombre del archivo
    for doc in pdf_docs:
        doc.page_content = clean_text(doc.page_content)
        full_path = doc.metadata.get("source", "")
        doc.metadata["source"] = Path(full_path).name  # Guarda solo el nombre del PDF, no la ruta completa

    msg = f"Se han cargado {len(pdf_docs)} documentos PDF desde: {DATA_DIR}"
    print(f"[INFO] {msg}")
    log_indexing(msg)  # Guarda el mensaje en indexing.log
    return pdf_docs

def split_into_chunks(docs: list) -> list:
    """Divide los Documents en chunks más pequeños para el índice vectorial."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,       # Tamaño máximo de cada chunk en caracteres
        chunk_overlap=250,    # Solapamiento entre chunks para no perder contexto
        #separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],  #Dónde cortar, por orden de preferencia: antes se cortaba por espacios, ahora por fin de frase
        #keep_separator="end",  # El punto se queda al final del chunk, no al principio del siguiente
        add_start_index=True  # Guarda en metadata la posición del chunk en el texto original
    )
    chunks = splitter.split_documents(docs)

    # Filtra chunks que son ruido (demasiado cortos, repetitivos o con puntos suspensivos)
    def is_noise_chunk(text: str) -> bool:
        text = text.strip()
        if len(text) < 80:
            return True
        words = text.lower().split()
        if len(set(words)) < 15:    # Muy pocas palabras únicas = contenido repetitivo
            return True
        if text.count('...') > 3 or text.count('....') > 2:  # Índices o tablas de contenido
            return True
        return False

    citation_pattern = re.compile(r"(19|20)\d{2}\s*;\s*\d+\s*(\(\d+\))?\s*:\s*\d+")  # Formato de cita de revista: año;volumen(número):página, p. ej. "2011;378(9804):1707"

    def is_reference_chunk(text: str) -> bool:
        return len(citation_pattern.findall(text)) >= 2  # findall cuenta las citas que hay en el chunk; con 2 o más es bibliografía

    n_total = len(chunks)
    chunks = [c for c in chunks if not is_noise_chunk(c.page_content)]  # Quita los chunks de ruido
    n_noise = n_total - len(chunks)
    chunks = [c for c in chunks if not is_reference_chunk(c.page_content)]  # Quita los chunks de bibliografía
    n_refs = n_total - n_noise - len(chunks)

    msg = f"Se han generado {len(chunks)} chunks (descartados {n_noise} de ruido y {n_refs} de bibliografía)."
    print(f"[INFO] {msg}")
    log_indexing(msg)  # Guarda el mensaje en indexing.log
    return chunks

def add_documents_to_chroma(chunks: list, embeddings):
    """Añade chunks a ChromaDB en lotes de 20 para evitar errores de la API."""
    vector_store = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )# Abre (o crea si no existe) la base de datos vectorial en la carpeta chroma_db

    # Mira qué PDFs ya están en la base de datos
    existing = vector_store.get(include=["metadatas"])
    indexed_sources = {m.get("source") for m in existing["metadatas"]}

    # Se queda solo con los chunks de los PDFs nuevos, para no duplicar
    chunks = [c for c in chunks if c.metadata.get("source") not in indexed_sources]
    if not chunks:
        msg = "No hay PDFs nuevos. El índice ya estaba actualizado."
        print(f"[INFO] {msg}")
        log_indexing(msg)
        return

    batch_size = 20 # Número de chunks por lote, para no mandar todo de golpe a la API
    total_batches = (len(chunks) + batch_size - 1) // batch_size # Calcula cuántos lotes hacen falta en total, redondeando hacia arriba

    for i in range(0, len(chunks), batch_size): # Recorre los chunks de 20 en 20
        batch = chunks[i:i + batch_size] #coge el trozo desde la posición i hasta i+20 (sin incluir esta última)
        batch_num = i // batch_size + 1
        print(f"[INFO] Indexando lote {batch_num} / {total_batches}")

        # Reintenta hasta 3 veces si falla la llamada a la API
        for intento in range(3):
            try:
                vector_store.add_documents(batch) # Convierte el lote en vectores y lo guarda en Chroma
                log_indexing(f"Lote {batch_num}/{total_batches} completado correctamente.")
                break
            except Exception as e:
                if intento < 2:
                    print(f"[AVISO] Error en el lote, reintentando en 5s... ({e})")
                    time.sleep(5)
                else:
                    # registra el fallo y detiene el programa
                    log_indexing(f"Lote {batch_num}/{total_batches} fallido tras 3 intentos: {e}")
                    raise
