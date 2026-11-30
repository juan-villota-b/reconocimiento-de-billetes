# Documentación

Índice de la documentación del proyecto. Los documentos raíz (`resumen.md`, `plan.md`, `hardware.md`) se mantienen en la raíz para no romper enlaces históricos; el resto vive en esta carpeta.

## Vista general

| Documento | Contenido |
|---|---|
| [`../resumen.md`](../resumen.md) | Resumen del proyecto, problema, alcance y plan original |
| [`../plan.md`](../plan.md) | Plan detallado de trabajo y fases |
| [`../hardware.md`](../hardware.md) | Auditoría de la Orange Pi 4A, CPU, RAM, térmica, Docker y benchmarks |
| [`estado-tareas.md`](estado-tareas.md) | Estado de tareas, pendientes, bloqueos e incidentes |
| [`00-hallazgos.md`](00-hallazgos.md) | Hallazgos que corrigen el resumen inicial |
| [`resumen-render.md`](resumen-render.md) | Resumen de render y artefactos visuales |

## Dataset

| Documento | Contenido |
|---|---|
| [`dataset/README.md`](dataset/README.md) | Estructura, splits, reglas y reproducción del dataset |
| [`dataset/auditoria-dataset.md`](dataset/auditoria-dataset.md) | Auditoría del original, duplicados, fugas y dataset derivado |
| [`dataset/data.yaml`](dataset/data.yaml) | Configuración de clases y splits |
| [`dataset/stats.json`](dataset/stats.json) | Conteos y estadísticas |

## Modelo

| Documento | Contenido |
|---|---|
| [`modelo/ficha-baseline.md`](modelo/ficha-baseline.md) | Ficha del YOLOv8n de billetes: entrenamiento, métricas, hashes y uso |
| [`modelo/seleccion-modelo.md`](modelo/seleccion-modelo.md) | Comparación de YOLOv8n/s, YOLO11, YOLO26 y alternativas |
| [`../models/README.md`](../models/README.md) | Artefactos de modelos y reglas de versionado |

## Optimización

| Documento | Contenido |
|---|---|
| [`optimizacion/formulacion.md`](optimizacion/formulacion.md) | Formulación matemática, poda, cuantización y búsqueda multiobjetivo |
| [`optimizacion/b2-cuantizacion-mixta.md`](optimizacion/b2-cuantizacion-mixta.md) | Ruta B2: cuantización mixta por bloques, resolución, NSGA-II y resultados |
| [`../slides/billetes-optimizacion/README.md`](../slides/billetes-optimizacion/README.md) | Deck de 30 slides y guion de exposición |

## Entorno y evidencias

| Documento | Contenido |
|---|---|
| [`entorno/entorno.md`](entorno/entorno.md) | Versiones, instalación, reproducibilidad y despliegue |
| [`entorno/requirements-freeze.txt`](entorno/requirements-freeze.txt) | Versiones congeladas del entorno |
| [`evidencias/README.md`](evidencias/README.md) | Índice de evidencias y figuras |
| [`investigacion/README.md`](investigacion/README.md) | Notas de investigación y fuentes |

## Scripts y resultados

| Recurso | Contenido |
|---|---|
| [`../scripts/README.md`](../scripts/README.md) | Catálogo de scripts por etapa |
| [`../results/`](../results) | Benchmarks, métricas y evidencias crudas |
| [`../experiments/`](../experiments) | Experimentos de entrenamiento, poda y B2 |
| [`../dist/`](../dist) | Paquetes de entrega del baseline y del modelo optimizado |
| [`../pagina-web/README.md`](../pagina-web/README.md) | Laboratorio web desplegado en la Orange Pi |
