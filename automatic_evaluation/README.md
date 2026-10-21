# Evaluación automática experimental

Este script evalúa recuperación y referencias de las citas. No evalúa el
contenido de la respuesta y no utiliza un LLM como juez. Todo el código está
separado de `evaluation/` y del RAG de producción.

## Banco de preguntas

El archivo `benchmark.xlsx`, hoja `Preguntas`, contiene 300 preguntas nuevas
generadas a partir de los 22 PDF de `data/`: 100 de información general, 100 de
cáncer de mama, 50 de colon y recto y 50 de melanoma. Cada PDF tiene al menos
10 preguntas. Todas las filas con datos se ejecutan y pueden editarse en Excel.
Las preguntas están en español y las evidencias conservan el idioma del PDF.
Las páginas y los pasajes se han comprobado contra los documentos; el banco
evalúa la recuperación del contenido del corpus, no la vigencia clínica de
sus recomendaciones. No se han copiado las preguntas de la evaluación manual.

| Columna | Contenido |
| --- | --- |
| `pregunta_id` | Identificador único, por ejemplo `AUTO_001` |
| `pregunta` | Pregunta que se enviará al sistema |
| `tema` | Categoría para agrupar resultados |
| `documento` | Nombre exacto del PDF, incluida la extensión |
| `pagina_indice` | Posición física de la página desde cero |
| `pagina_etiqueta` | Etiqueta visible, como texto: `1`, `iv`, etc. |
| `texto_evidencia` | Pasaje literal, breve y específico que permite responder |

Cada pregunta tiene una sola evidencia, localizada en una página. Se presupone
que el Excel y las referencias son correctos: el script no los valida. Se omiten
las filas completamente vacías. La comprobación de evidencia indexada es una
métrica del índice, no una validación del banco.

Una evidencia se reconoce por documento, índice físico de página y presencia
del pasaje en el chunk. Se normalizan Unicode, mayúsculas y espacios. No se usa
similitud semántica ni coincidencia aproximada. Si el pasaje cruza dos chunks,
ninguno contará como evidencia completa. Elegir pasajes cortos evita que esta
regla sea demasiado restrictiva. Una fuente alternativa no anotada podría ser
útil, pero no se contará como acierto de recuperación.

## Preparación

Desde la raíz del repositorio, activar el entorno que ya utiliza el proyecto:

```bash
source .venv/bin/activate
python -m pip install openpyxl
```

Para ejecutar preguntas se necesita el `.env` con
`HUGGINGFACEHUB_API_TOKEN`, el índice `chroma_db` ya construido y acceso a las
API de los modelos. El modelo de embeddings configurado debe ser el utilizado
al construir ese índice. Este script no lo reconstruye, no añade documentos y
no cambia archivos de producción. La comprobación de páginas de las citas usa
los PDF de `data/` y `pypdf`, que ya es una dependencia del proyecto.

## Ejecutar

```bash
# Recuperación, contexto final, respuesta y citas
python automatic_evaluation/run_benchmark.py run

# Solo recuperación y contexto: no llama al modelo final
python automatic_evaluation/run_benchmark.py run --retrieval-only

# Los límites son configurables (por defecto, 50 y 8)
python automatic_evaluation/run_benchmark.py run --candidate-k 50 --context-k 8
```

El flujo consulta Chroma con el modelo de embeddings del proyecto, conserva
hasta 50 candidatos y selecciona hasta ocho. No aplica el umbral de distancia
`1.4` ni el detector emocional del RAG actual. Construye el contexto con esos
mismos fragmentos, lee `prompts/rag_prompt.txt` y utiliza la configuración actual
de Mistral y el proveedor Featherless AI. No llama a `answer_with_rag()`.

El reranker **no está implementado**. Sin él, se conservan el orden de embeddings
y sus primeros ocho fragmentos. Las métricas de reranking quedan vacías, con
cero casos evaluados; no se inventa un segundo ranking.

Cuando exista, implementar la función local `rerank(question, candidates)` y
ejecutar con `--rerank`. Debe devolver los mismos diccionarios reordenados,
conservando `fragmento_id` y `distancia_embedding` y rellenando
`puntuacion_reranker`. Hasta entonces, `--rerank` registra un error de reranking
en cada pregunta y no genera respuestas.

## Resultados

Cada ejecución crea una carpeta distinta en `automatic_evaluation/results/`:

- `resultados.xlsx`: informe para consultar en Excel.
- `trazas.json`: datos internos completos, incluidos el banco usado, cada
  ranking, el contexto, el prompt y la respuesta. No hay que editar este archivo.

El Excel tiene cinco hojas:

| Hoja | Contenido |
| --- | --- |
| `Resumen` | Promedios globales y por tema, denominadores y errores |
| `Preguntas` | Referencia, métricas, estados, respuesta y prompt por pregunta |
| `Fragmentos` | Una fila por fragmento y etapa, con posición y puntuaciones |
| `Citas` | Una fila por referencia detectada y sus comprobaciones |
| `Configuracion` | Modelos, parámetros, índice, banco y reglas de selección |

Las métricas `*_acierto` valen 1 si aparece la evidencia y 0 si no aparece.
`*_posicion` indica su primera posición. `*_rr` es el inverso de esa posición
(por ejemplo, posición 4 da 0,25); su promedio es MRR. Si no aparece, vale cero.
`*_acierto_top_contexto` comprueba si está entre los primeros `context_k`.
Las medias de aciertos son proporciones entre 0 y 1. Una etapa que no se ejecutó
o falló no se incluye en su promedio: revisar siempre la columna `casos`.

Se comprueban citas con el formato `[Fuente: archivo.pdf, Página: X]`:

- Formato correcto y existencia del documento y de la etiqueta de página.
- Presencia de ese documento y página en el contexto final.
- Coincidencia con documento y etiqueta de la evidencia del Excel.

Una cita se cuenta como referencia válida si tiene formato correcto, la página
existe en el PDF y esa fuente/página estaba en el contexto. Coincidir con la
referencia del banco es otra medida: citar otra página no se marca automáticamente
como referencia inválida. No se comprueba si la afirmación citada es verdadera
ni si el pasaje respalda su significado.

`citas_proporcion_validas` es la proporción por pregunta; el resumen promedia
esas proporciones, dando el mismo peso a cada pregunta con citas. Una respuesta
sin citas queda identificada como tal y no tiene proporción calculable.
`cita_referencia` vale cero si hay respuesta pero no cita la referencia del banco.
El mensaje fijo de ausencia de información tiene un estado diferenciado.
Los errores de API se registran por pregunta y etapa, manteniendo las etapas
anteriores que sí se completaron.

Para recalcular el informe, sin token ni llamadas a modelos:

```bash
python automatic_evaluation/run_benchmark.py score automatic_evaluation/results/FECHA/trazas.json
```

Se crea `resultados_recalculados.xlsx`. Se usan las preguntas y respuestas
guardadas en la traza, no una versión posterior del banco. La existencia de
fuentes y páginas se comprueba contra los PDF actuales de `data/`; para mantener
la comparación, conservar los documentos utilizados en la ejecución. Puede
indicarse otra carpeta con `--data-dir`.

El informe describe el flujo experimental del script. Para trasladar sus
conclusiones a producción, el sistema final deberá utilizar los mismos modelos,
índice, prompt, filtros y selección de contexto.

## Pruebas sin API

```bash
python -m unittest discover -s automatic_evaluation -p 'test_*.py'
```
