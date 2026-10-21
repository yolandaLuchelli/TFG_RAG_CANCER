"""Pruebas pequeñas con documentos y modelos simulados, sin API ni token."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpyxl import Workbook, load_workbook

import run_benchmark as benchmark


class Store:
    def __init__(self):
        self.docs = [
            SimpleNamespace(page_content=f"Fragmento irrelevante {i}",
                            metadata={"source": "guia.pdf", "page": 0, "page_label": "i"})
            for i in range(9)
        ]
        self.docs.append(SimpleNamespace(
            page_content="Aquí está la EVIDENCIA\n EXACTA de prueba.",
            metadata={"source": "guia.pdf", "page": 1, "page_label": "1"},
        ))

    def get(self, include):
        return {"documents": [d.page_content for d in self.docs],
                "metadatas": [d.metadata for d in self.docs]}

    def similarity_search_with_score(self, question, k):
        self.requested_k = k
        return [(doc, i / 10) for i, doc in enumerate(self.docs[:k])]


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.question = {
            "pregunta_id": "AUTO_TEST", "pregunta": "Pregunta de prueba", "tema": "prueba",
            "documento": "guia.pdf", "pagina_indice": 1, "pagina_etiqueta": "1",
            "texto_evidencia": "evidencia exacta",
        }
        self.args = SimpleNamespace(candidate_k=50, context_k=8, rerank=False)
        self.store = Store()

    def run_case(self, chat=None):
        cases = benchmark.run_questions(
            [self.question], self.store, chat, "{context}\nPregunta: {question}", self.args,
        )
        return {"configuracion": {"context_k": 8}, "casos": cases}

    def test_retrieval_keeps_initial_ranking_and_actual_context(self):
        trace = self.run_case()
        case = trace["casos"][0]
        self.assertEqual(self.store.requested_k, 50)
        self.assertEqual(len(case["candidatos"]), 10)
        self.assertEqual(len(case["contexto"]), 8)
        self.assertIsNone(case["reordenados"])
        self.assertNotIn("EVIDENCIA", case["prompt"])
        report = benchmark.score_run(trace, {})
        row = report["Preguntas"][0]
        self.assertEqual(row["candidatos_posicion"], 10)
        self.assertEqual(row["candidatos_rr"], 0.1)
        self.assertEqual(row["contexto_acierto"], 0)
        self.assertNotIn("reordenados_acierto", row)
        rerank_summary = next(r for r in report["Resumen"] if r["metrica"] == "reordenados_acierto")
        self.assertEqual(rerank_summary["casos"], 0)
        self.assertIsNone(rerank_summary["valor"])

    def test_future_reranker_changes_order_without_overwriting_candidates(self):
        self.args.rerank = True

        def reverse(question, chunks):
            for chunk in chunks:
                chunk["puntuacion_reranker"] = 1.0
            return list(reversed(chunks))

        with patch.object(benchmark, "rerank", side_effect=reverse):
            trace = self.run_case()
        row = benchmark.score_run(trace, {})["Preguntas"][0]
        self.assertEqual(row["candidatos_posicion"], 10)
        self.assertEqual(row["reordenados_posicion"], 1)
        self.assertEqual(row["contexto_acierto"], 1)
        self.assertIsNone(trace["casos"][0]["candidatos"][0]["puntuacion_reranker"])

    def test_citations_distinguish_valid_context_from_reference(self):
        context = [benchmark.make_chunk(d.page_content, d.metadata, i) for i, d in enumerate(self.store.docs, 1)]
        answer = (
            "[Fuente: guia.pdf, Página: 1] [Fuente: guia.pdf, Página: i] "
            "[Fuente: inventada.pdf, Página: 1] [Fuente: guia.pdf, Página: 999] "
            "[Fuente: guia.pdf sin página] [Fuente: guia.pdf, Página: 1"
        )
        cites = benchmark.evaluate_citations(answer, context, self.question, {"guia.pdf": {"i", "1"}})
        self.assertEqual(len(cites), 6)
        self.assertTrue(cites[0]["coincide_referencia"])
        self.assertTrue(cites[1]["en_contexto"])
        self.assertFalse(cites[1]["coincide_referencia"])
        self.assertFalse(cites[2]["documento_existe"])
        self.assertFalse(cites[3]["pagina_existe"])
        self.assertFalse(cites[4]["formato_correcto"])
        self.assertFalse(cites[5]["formato_correcto"])
        outside = benchmark.evaluate_citations(answer, context[:8], self.question, {"guia.pdf": {"i", "1"}})
        self.assertFalse(outside[0]["en_contexto"])

    def test_generation_error_preserves_retrieval_and_is_not_a_citation_failure(self):
        chat = SimpleNamespace(invoke=lambda prompt: (_ for _ in ()).throw(RuntimeError("API caída")))
        trace = self.run_case(chat)
        row = benchmark.score_run(trace, {})["Preguntas"][0]
        self.assertEqual(row["estado"], "error")
        self.assertEqual(row["etapa_error"], "generacion")
        self.assertEqual(row["candidatos_acierto"], 1)
        self.assertEqual(row["estado_citas"], "no evaluadas")
        self.assertNotIn("cita_referencia", row)

    def test_excel_input_and_offline_report_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            book = Workbook()
            book.active.title = "Preguntas"
            book.active.append(list(self.question))
            book.active.append(list(self.question.values()))
            book.save(path / "banco.xlsx")
            self.assertEqual(benchmark.read_questions(path / "banco.xlsx"), [self.question])
            prompts = []

            def invoke(prompt):
                prompts.append(prompt)
                return SimpleNamespace(content="=Texto literal [Fuente: guia.pdf, Página: i]")

            trace = self.run_case(SimpleNamespace(invoke=invoke))
            self.assertEqual(prompts, [trace["casos"][0]["prompt"]])
            restored = json.loads(json.dumps(trace))
            benchmark.save_report(restored, path / "informe.xlsx", {"guia.pdf": {"i", "1"}})
            report = load_workbook(path / "informe.xlsx")
            self.assertEqual(report.sheetnames, ["Resumen", "Preguntas", "Fragmentos", "Citas", "Configuracion"])
            columns = {cell.value: cell.column for cell in report["Preguntas"][1]}
            answer = report["Preguntas"].cell(2, columns["respuesta"])
            self.assertEqual(answer.data_type, "s")
            self.assertTrue(answer.value.startswith("=Texto literal"))
            report.close()


if __name__ == "__main__":
    unittest.main()
