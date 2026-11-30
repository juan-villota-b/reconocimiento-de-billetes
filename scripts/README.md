# Scripts

Catálogo de scripts del proyecto. Todos asumen que se ejecutan desde la raíz del repositorio con el entorno `.venv` activo, salvo que se indique otra cosa.

```bash
source .venv/bin/activate
python scripts/<script>.py --help
```

## Dataset y auditoría

| Script | Qué hace |
|---|---|
| `analyze_dataset.py` | Audita el export original: integridad, clases, duplicados y grupos |
| `build_dataset.py` | Convierte polígonos a cajas y construye `billetes_det_v1` con splits agrupados |
| `deep_check_dataset.py` | Detecta imágenes con billete visible pero sin anotar |
| `verify_dataset.py` | Verificación independiente del dataset derivado |
| `make_contact_sheets.py` | Hojas de contacto para revisar muestras por clase |
| `make_figures.py` | Figuras de evidencia del dataset y del hardware |
| `render_evidence_png.py` | Render de tablas y figuras de evidencia |

## Entrenamiento y verificación del baseline

| Script | Qué hace |
|---|---|
| `verify_baseline.py` | Verifica métricas, ONNX vs PyTorch y latencia del baseline |
| `validate_toolchain.py` | Valida ONNX Runtime, exportación y cadena de inferencia |
| `bench_pi.py` | Benchmark genérico en la Orange Pi (COCO y modelos de prueba) |

El entrenamiento principal vive en `kaggle/train_billetes/train_billetes.py` y se ejecuta como kernel de Kaggle.

## Poda (resultado negativo documentado)

| Script | Qué hace |
|---|---|
| `test_pruning.py` | Poda con Torch-Pruning/DepGraph y parche `C2f_v2` |
| `prune_validate.py` | Materializa el modelo podado y mide mAP en validación |

La poda se descartó porque el harness no fue confiable: el control sin poda conservó 0.9240 y la poda colapsó a 0.0024/0.6411.

## B2: cuantización mixta y resolución

| Script | Qué hace |
|---|---|
| `b2_common.py` | Núcleo: bloques, MACs/params, proxy, Pareto, QDQ y selección de candidatos |
| `b2_search.py` | Enumera las 512 políticas y corre NSGA-II sobre el proxy |
| `b2_eval_map.py` | Evalúa mAP con Ultralytics sobre ONNX/`.pt` |
| `b2_bench_pc.py` | Latencia, p95 y RSS en el PC |
| `b2_bench_pi.py` | Latencia, p95/p99, RSS, temperatura y frecuencia en la Orange Pi |
| `b2_summarize.py` | Resume los resultados de los benchmarks |
| `quantize_onnx.py` | PTQ QDQ del baseline |

## Despliegue e inferencia

| Script | Qué hace |
|---|---|
| `predict_pi.py` | Inferencia sobre una imagen: cajas, conteo y valor total |
| `b2_demo_pi.py` | Video o cámara → cajas → MP4, con métricas end-to-end |
| `make_demo_video.py` | Genera un video sintético de paneo/zoom desde una imagen |

## Orden recomendado

```text
analyze_dataset → build_dataset → verify_dataset
train_billetes (Kaggle)
verify_baseline → b2_eval_map → b2_bench_pc → b2_bench_pi
b2_demo_pi / predict_pi
```

## Notas

- Los scripts usan `ROOT = Path(__file__).resolve().parents[1]`; por eso se ejecutan desde la raíz.
- Los resultados se guardan en `results/` y `experiments/`; los modelos grandes están ignorados por `.gitignore`.
- El dataset y los pesos intermedios no se versionan; se reconstruyen con los scripts y los enlaces documentados.
