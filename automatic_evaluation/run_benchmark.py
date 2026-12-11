"""Evaluación experimental independiente del RAG de producción.

Entrada: banco de preguntas en Excel. Salida: informe Excel y trazas JSON.
Las trazas permiten recalcular métricas sin volver a llamar a los modelos.
"""

import argparse
import json
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
NO_INFORMATION = (
    "No encuentro información específica sobre ese tema. Te recomiendo "
    "consultarlo con tu oncólogo o equipo médico de referencia."
)
CITATION = re.compile(
    r"\[\s*Fuente:\s*(.+?\.pdf)\s*,\s*Página:\s*([^\[\],]+?)\s*\]",
    re.IGNORECASE,
)


def normalize(text):
    """Unifica Unicode, mayúsculas y espacios, sin cambiar las palabras."""
    return " ".join(unicodedata.normalize("NFC", str(text)).casefold().split())


def source_name(source):
    # Acepta rutas de Windows y Linux, aunque el índice guarde solo el nombre.
    return str(source).replace("\\", "/").rsplit("/", 1)[-1]


def read_questions(path):
    """Se presupone que el Excel tiene las columnas y referencias acordadas."""
    book = load_workbook(path, read_only=True, data_only=True)
    rows = book["Preguntas"].iter_rows(values_only=True)
    headers = next(rows)
    questions = [dict(zip(headers, row)) for row in rows if any(v is not None for v in row)]
    book.close()
    return questions


def make_chunk(text, metadata, position, distance=None):
    page = metadata.get("page")
    label = metadata.get("page_label")
    if label is None or not str(label).strip():
        label = str(page + 1) if isinstance(page, int) else "unknown"
    return {
        "fragmento_id": f"c{position:03d}",
        "documento": source_name(metadata.get("source", "")),
        "pagina_indice": page,
        "pagina_etiqueta": str(label),
        "texto": text,
        "distancia_embedding": float(distance) if distance is not None else None,
        "puntuacion_reranker": None,
    }


def is_evidence(chunk, question):
    return (
        normalize(chunk["documento"]) == normalize(question["documento"])
        and chunk["pagina_indice"] == question["pagina_indice"]
        and normalize(question["texto_evidencia"]) in normalize(chunk["texto"])
    )


def rerank(question, candidates):
    """Reordena los candidatos con el reranker del proyecto y guarda su puntuación.

    Reintenta hasta 3 veces si la API falla (timeouts o errores del servidor).
    """
    import time
    import requests
    from cancer_rag.config import HF_TOKEN, RERANKER_URL

    pairs = [{"text": question, "text_pair": chunk["texto"]} for chunk in candidates]
    for intento in range(3):
        try:
            response = requests.post(
                RERANKER_URL,
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
                json={"inputs": pairs},
                timeout=120,
            )
            response.raise_for_status()
            break
        except Exception as error:
            if intento == 2:
                raise
            print(f"  Reranker falló ({error}), reintentando en 10 s...", flush=True)
            time.sleep(10)
    scores = [item["score"] for item in response.json()[0]]
    for chunk, score in zip(candidates, scores):
        chunk["puntuacion_reranker"] = score
    return sorted(candidates, key=lambda chunk: chunk["puntuacion_reranker"], reverse=True)


def make_prompt(template, question, context):
    parts = [
        f"[Source: {chunk['documento']}, Page: {chunk['pagina_etiqueta']}]\n{chunk['texto']}"
        for chunk in context
    ]
    return template.format(context="\n\n".join(parts), question=question)


def load_runtime(args):
    """Carga modelos solo al ejecutar; el modo score no necesita token ni API."""
    sys.path.insert(0, str(ROOT / "src"))
    from cancer_rag import config
    from langchain_chroma import Chroma
    from langchain_huggingface import (
        ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings,
    )

    # Evita que una ejecución con una ruta incorrecta cree un índice vacío.
    if not Path(config.PERSIST_DIR).is_dir():
        raise FileNotFoundError(f"No existe el índice: {config.PERSIST_DIR}")
    embeddings = HuggingFaceEndpointEmbeddings(
        repo_id=config.EMBEDDING_MODEL, huggingfacehub_api_token=config.HF_TOKEN,
    )
    store = Chroma(
        persist_directory=config.PERSIST_DIR,
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        create_collection_if_not_exists=False,
    )
    chat = None
    if not args.retrieval_only:
        llm = HuggingFaceEndpoint(
            repo_id=config.LLM_MODEL, provider="auto",
            temperature=config.LLM_TEMPERATURE, max_new_tokens=config.LLM_MAX_TOKENS,
            huggingfacehub_api_token=config.HF_TOKEN,
        )
        chat = ChatHuggingFace(llm=llm, temperature=config.LLM_TEMPERATURE)
    settings = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "embeddings": config.EMBEDDING_MODEL,
        "modelo_final": config.LLM_MODEL,
        "proveedor": "auto",
        "temperatura": config.LLM_TEMPERATURE,
        "max_tokens": config.LLM_MAX_TOKENS,
        "indice": config.PERSIST_DIR,
        "coleccion": config.COLLECTION_NAME,
        "candidate_k": args.candidate_k,
        "context_k": args.context_k,
        "bm25_k": args.bm25_k,
        "reranker": "solicitado" if args.rerank else "no ejecutado",
        "solo_recuperacion": args.retrieval_only,
        "seleccion": "primeros context_k; sin umbral de distancia ni detector emocional",
    }
    template = config.RAG_PROMPT_PATH.read_text(encoding="utf-8")
    return store, chat, template, settings


def run_questions(questions, store, chat, template, args):
    from cancer_rag.bm25_search import bm25_search  # Búsqueda por palabras clave (src/ ya está en el path)

    # Se consulta una vez para distinguir evidencia no indexada de no recuperada.
    indexed = store.get(include=["documents", "metadatas"])
    indexed_chunks = [
        make_chunk(text, metadata, position)
        for position, (text, metadata) in enumerate(
            zip(indexed["documents"], indexed["metadatas"]), 1
        )
    ]
    cases = []
    for question in questions:
        print(f"Pregunta {question['pregunta_id']}...", flush=True)
        case = {
            "referencia": question,
            "indexada": any(is_evidence(chunk, question) for chunk in indexed_chunks),
            "candidatos": None, "reordenados": None, "contexto": None,
            "prompt": None, "respuesta": None, "estado": "ok",
            "etapa_error": None, "error": None,
        }
        for intento in range(10):      # Hasta 10 intentos por pregunta
            # @YOLANDA: antes los reintentos conservaban resultados parciales
            # de intentos anteriores, pudiendo mezclar búsquedas y métricas.
            case.update(candidatos=None, reordenados=None, contexto=None,
                        prompt=None, respuesta=None)
            stage = "recuperacion"
            try:
                results = store.similarity_search_with_score(question["pregunta"], k=args.candidate_k)
                case["candidatos"] = [
                    make_chunk(doc.page_content, doc.metadata, position, distance)
                    for position, (doc, distance) in enumerate(results, 1)
                ]
                if args.bm25_k > 0:
                    # Añade los chunks de BM25 que no estén ya, detrás de los de embeddings
                    seen = {chunk["texto"] for chunk in case["candidatos"]}
                    for doc in bm25_search(question["pregunta"], store, k=args.bm25_k):
                        if doc.page_content not in seen:
                            case["candidatos"].append(
                                make_chunk(doc.page_content, doc.metadata, len(case["candidatos"]) + 1)
                            )
                            seen.add(doc.page_content)
                ranking = case["candidatos"]
                if args.rerank:
                    stage = "reranking"
                    # Copias para que el reranker no sobrescriba el ranking inicial.
                    ranking = rerank(question["pregunta"], [dict(chunk) for chunk in ranking])
                    case["reordenados"] = ranking
                case["contexto"] = ranking[:args.context_k]
                case["prompt"] = make_prompt(template, question["pregunta"], case["contexto"])
                if chat is not None:
                    stage = "generacion"
                    case["respuesta"] = (
                        chat.invoke(case["prompt"]).content if case["contexto"] else NO_INFORMATION
                    )
                case.update(estado="ok", etapa_error=None, error=None)   # La pregunta ha ido bien
                break                                                    # Sale del bucle de intentos
            except Exception as error:
                # Un fallo de API no impide evaluar el resto de preguntas.
                case.update(estado="error", etapa_error=stage, error=str(error))
                print(f"  Error en {stage} (intento {intento + 1}/10): {error}", flush=True)
                if intento < 9:
                    time.sleep(60)      # Espera 1 min antes de repetir
        cases.append(case)
    return cases


def read_pdf_pages(data_dir):
    """Catálogo de páginas visibles, leído de los PDF, no del índice vectorial."""
    from pypdf import PdfReader

    return {
        normalize(path.name): {normalize(label) for label in PdfReader(path).page_labels}
        for path in Path(data_dir).rglob("*.pdf")
    }

def split_grouped_citations(answer):
    """Convierte corchetes con varias fuentes en un corchete por fuente.

    [Fuente: a.pdf, Página: 5, 17] -> [Fuente: a.pdf, Página: 5] [Fuente: a.pdf, Página: 17]
    [Fuente: a.pdf, Página: 3; b.pdf, Página: 9] -> [Fuente: a.pdf, Página: 3] [Fuente: b.pdf, Página: 9]
    """
    def expand(match):
        inner = match.group(1)
        pieces = []
        for part in inner.split(";"):
            m = re.fullmatch(r"\s*(?:Fuente:)?\s*(.+?\.pdf)\s*,\s*Página:\s*(.+?)\s*", part, re.IGNORECASE)
            if not m:
                return match.group(0)   # no se entiende: se deja como estaba
            source, pages = m.groups()
            pieces += [f"[Fuente: {source.strip()}, Página: {p.strip()}]" for p in pages.split(",") if p.strip()]
        return " ".join(pieces)
    return re.sub(r"\[([^\[\]\n]*\.pdf[^\[\]\n]*)\]", expand, answer)

def evaluate_citations(answer, context, question, pdf_pages):
    citations = []
    for bracket in re.findall(r"\[[^\[\]\n]*(?:\]|(?=\n|$))", split_grouped_citations(answer)):
        # Ignora corchetes ajenos a referencias; conserva citas mal formadas.
        if "fuente" not in normalize(bracket) and ".pdf" not in normalize(bracket):
            continue
        match = CITATION.fullmatch(bracket)
        source, page = match.groups() if match else ("", "")
        source, page = source.strip(), page.strip()
        source_key, page_key = normalize(source), normalize(page)
        in_context = any(
            source_key == normalize(chunk["documento"])
            and page_key == normalize(chunk["pagina_etiqueta"])
            for chunk in context
        )
        citations.append({
            "cita": bracket, "documento": source, "pagina": page,
            "formato_correcto": bool(match),
            "documento_existe": bool(match) and source_key in pdf_pages,
            "pagina_existe": bool(match) and page_key in pdf_pages.get(source_key, set()),
            "en_contexto": bool(match) and in_context,
            "coincide_referencia": bool(match)
                and source_key == normalize(question["documento"])
                and page_key == normalize(question["pagina_etiqueta"]),
        })
    return citations


def ranking_metrics(chunks, question, prefix, context_k):
    if chunks is None:  # Etapa no ejecutada o fallida: no es un acierto ni un fallo.
        return {}
    rank = next((i for i, chunk in enumerate(chunks, 1) if is_evidence(chunk, question)), None)
    return {
        f"{prefix}_cantidad": len(chunks),
        f"{prefix}_acierto": int(rank is not None),
        f"{prefix}_posicion": rank,
        f"{prefix}_rr": 1 / rank if rank else 0,
        f"{prefix}_acierto_top_contexto": int(rank is not None and rank <= context_k),
    }


def score_run(trace, pdf_pages):
    questions, fragments, citations = [], [], []
    context_k = trace["configuracion"]["context_k"]
    for case in trace["casos"]:
        question = case["referencia"]
        row = dict(question, estado=case["estado"], etapa_error=case["etapa_error"],
                   error=case["error"], indexada=int(case["indexada"]))
        for stage in ("candidatos", "reordenados", "contexto"):
            chunks = case[stage]
            row.update(ranking_metrics(chunks, question, stage, context_k))
            for position, chunk in enumerate(chunks or [], 1):
                fragments.append(dict(
                    pregunta_id=question["pregunta_id"], etapa=stage, posicion=position,
                    **chunk, es_evidencia=is_evidence(chunk, question),
                ))
        row["origen_contexto"] = (
            "no construido" if case["contexto"] is None else
            "reranker" if case["reordenados"] is not None else "embeddings"
        )
        row["estado_reranker"] = (
            "ejecutado" if case["reordenados"] is not None else
            "error" if case["etapa_error"] == "reranking" else "no ejecutado"
        )
        row["respuesta"] = case["respuesta"]
        row["prompt"] = case["prompt"]
        if case["respuesta"] is None:
            row["estado_citas"] = "no evaluadas"
        else:
            found = evaluate_citations(case["respuesta"], case["contexto"], question, pdf_pages)
            citations.extend(dict(pregunta_id=question["pregunta_id"], **cite) for cite in found)
            row["estado_citas"] = (
                "con citas" if found else "sin informacion"
                if normalize(case["respuesta"]) == normalize(NO_INFORMATION) else "sin citas"
            )
            valid = sum(
                cite["formato_correcto"] and cite["pagina_existe"] and cite["en_contexto"]
                for cite in found
            )
            row.update(citas_cantidad=len(found), citas_validas=valid,
                       citas_proporcion_validas=valid / len(found) if found else None,
                       cita_referencia=int(any(cite["coincide_referencia"] for cite in found)))
        questions.append(row)

    metrics = ["indexada"]
    for stage in ("candidatos", "reordenados", "contexto"):
        metrics.extend([f"{stage}_acierto", f"{stage}_rr", f"{stage}_acierto_top_contexto"])
    metrics.extend(["citas_proporcion_validas", "cita_referencia"])
    summary = []
    groups = [("global", "todos", questions)]
    groups.extend(("tema", theme, [q for q in questions if q["tema"] == theme])
                  for theme in dict.fromkeys(q["tema"] for q in questions))
    for group_type, name, rows in groups:
        summary.append(dict(agrupacion=group_type, grupo=name, metrica="errores_ejecucion",
                            casos=len(rows), valor=sum(q["estado"] == "error" for q in rows)))
        for metric in metrics:
            values = [q[metric] for q in rows if q.get(metric) is not None]
            summary.append(dict(agrupacion=group_type, grupo=name, metrica=metric,
                                casos=len(values), valor=sum(values) / len(values) if values else None))
    return {"Resumen": summary, "Preguntas": questions, "Fragmentos": fragments, "Citas": citations}


def save_report(trace, path, pdf_pages):
    sheets = score_run(trace, pdf_pages)
    sheets["Configuracion"] = [
        {"parametro": key, "valor": value} for key, value in trace["configuracion"].items()
    ]
    book = Workbook()
    book.remove(book.active)
    for name, rows in sheets.items():
        sheet = book.create_sheet(name)
        if not rows:
            sheet.append(["Sin datos para esta etapa"])
            continue
        headers = list(dict.fromkeys(key for row in rows for key in row))
        sheet.append(headers)
        for row in rows:
            sheet.append([row.get(key) for key in headers])
        for cells in sheet.iter_rows():
            for cell in cells:
                if isinstance(cell.value, str):
                    # Texto literal: evita que Excel interprete una respuesta como fórmula.
                    cell.value = ILLEGAL_CHARACTERS_RE.sub("", cell.value)
                    cell.data_type = "s"
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    book.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Ejecutar el banco de preguntas")
    run.add_argument("--benchmark", type=Path, default=HERE / "benchmark.xlsx")
    run.add_argument("--candidate-k", type=int, default=50)
    run.add_argument("--context-k", type=int, default=8)
    run.add_argument("--bm25-k", type=int, default=0, help="Candidatos extra por BM25 (0 = desactivado)")
    run.add_argument("--retrieval-only", action="store_true", help="No llamar al modelo final")
    run.add_argument("--rerank", action="store_true", help="Reservado para el futuro reranker")
    run.add_argument("--output-dir", type=Path, default=HERE / "results")
    score = commands.add_parser("score", help="Recalcular métricas sin llamar a modelos")
    score.add_argument("trace", type=Path, help="Archivo trazas.json de una ejecución")
    score.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    if args.command == "run":
        if args.candidate_k < 1 or args.context_k < 1:
            parser.error("candidate-k y context-k deben ser mayores que cero")
        questions = read_questions(args.benchmark)
        if not questions:
            parser.error("El banco está vacío: añade preguntas a benchmark.xlsx")
        store, chat, template, settings = load_runtime(args)
        settings["banco"] = str(args.benchmark.resolve())
        folder = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        trace = {"configuracion": settings,
                 "casos": run_questions(questions, store, chat, template, args)}
        # Guarda primero los datos completos, aunque falle la creación del informe.
        trace_path = folder / "trazas.json"
        trace_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
        data_dir = ROOT / "data"
        output = folder / "resultados.xlsx"
    else:
        trace = json.loads(args.trace.read_text(encoding="utf-8"))
        data_dir = args.data_dir
        output = args.trace.with_name("resultados_recalculados.xlsx")
    pages = read_pdf_pages(data_dir) if any(c["respuesta"] is not None for c in trace["casos"]) else {}
    save_report(trace, output, pages)
    print(f"Informe guardado en: {output}")


if __name__ == "__main__":
    main()
