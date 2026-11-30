# Estado de tareas

**Fecha:** 2026-11-28.
**Alcance:** fase de investigación, planificación, auditoría de hardware, dataset y entorno, **entrenamiento, verificación y medición del baseline de billetes**, y **laboratorio web `pagina-web/` desplegado en la placa**. No incluye aún la poda/cuantización finales.

Leyenda: **✅ completado**, **🟡 pendiente**, **🔴 bloqueado**, **⚪ no aplica / fuera de alcance**.

---

## 1. Completado

| # | Tarea | Evidencia |
|---:|---|---|
| 1 | Leer y analizar `resumen.md` | `docs/00-hallazgos.md` |
| 2 | Acceder por SSH a la Orange Pi 4A | `evidence/hardware/raw_audit_*.txt` |
| 3 | Identificar board, SoC, OS y kernel | `hardware.md` §2–3 |
| 4 | Auditar CPU, RAM, almacenamiento, red, GPU, NPU, térmica y periféricos | `hardware.md` §3–10 |
| 5 | Inventariar servicios y contenedores Docker | `hardware.md` §11 |
| 6 | Detener temporalmente los contenedores para el benchmark limpio | `hardware.md` §14; `results/pi_bench/clean_run_log.txt` |
| 7 | Restaurar los contenedores y verificar salud | `hardware.md` §14; `docker ps` healthy; HTTP 200 |
| 8 | Auditar el dataset original (integridad, clases, duplicados, fuga) | `results/dataset_audit/summary.json`; `docs/dataset/auditoria-dataset.md` |
| 9 | Identificar las 6 denominaciones visualmente | `results/dataset_audit/class_bbox_median_samples.png` |
| 10 | Convertir polígonos a cajas y construir `billetes_det_v1` | `dataset/billetes_det_v1/`; `scripts/build_dataset.py` |
| 11 | Verificar el dataset derivado (0 errores, 0 fugas) | `results/dataset_audit/derived_verification.json` |
| 12 | Generar figuras de evidencia | `evidence/figures/*.png` |
| 13 | Investigar y comparar modelos YOLO y alternativas | `docs/modelo/seleccion-modelo.md` |
| 14 | Seleccionar YOLOv8n como base y justificar el cambio | `docs/modelo/seleccion-modelo.md` §7 |
| 15 | Formular el problema de optimización | `docs/optimizacion/formulacion.md` |
| 16 | Crear el entorno local `.venv` con versiones fijadas | `docs/entorno/entorno.md`; `requirements-freeze.txt` |
| 17 | Clonar Torch-Pruning y fijar commit | `repos/Torch-Pruning/` (`c3be490`) |
| 18 | Exportar YOLOv8n a ONNX y validar ORT | `results/toolchain/pc_toolchain.json` |
| 19 | Implementar y validar la poda con `C2f_v2` | `results/toolchain/pruning_test.json` |
| 20 | Cuantizar a INT8 QDQ y validar tamaño | `results/quant/*.json` |
| 21 | Medir en la Orange Pi FP32, podado, INT8 y podado+INT8 | `results/pi_bench/all_runs.csv`; `hardware.md` §12 |
| 22 | Smoke test de entrenamiento (320 px) | `runs/detect/experiments/pilot/smoke/` |
| 23 | Piloto de 2 épocas a 640 px | `runs/detect/experiments/pilot/yolov8n_640_e2/` |
| 24 | Verificar Kaggle y recursos GPU | `kaggle/gpu_probe/`; 2×T4, 15.36 GB |
| 25 | Escribir `plan.md`, `hardware.md` y docs de detalle | este repositorio |
| 26 | Documentar hallazgos que corrigen el resumen | `docs/00-hallazgos.md` |
| 27 | Documentar el entorno y la reproducibilidad | `docs/entorno/entorno.md` |
| 28 | Detectar y excluir 8 imágenes con billete visible sin anotar; reconstruir el derivado sin cambiar el split | `docs/dataset/auditoria-dataset.md` §5.2/§11; `results/dataset_audit/deep_check.json` |
| 29 | Entrenar YOLOv8n 50 épocas en Kaggle T4 con el dataset de billetes | `models/baseline/billetes_yolov8n_best.pt`; `experiments/baseline/` |
| 30 | Evaluar val/test y exportar ONNX | `experiments/baseline/metrics.json`; `models/baseline/billetes_yolov8n.onnx` |
| 31 | Verificar localmente métricas, ONNX vs PyTorch y latencia ORT | `experiments/baseline/local_verification.json` |
| 32 | Prueba de humo de poda 10 % y PTQ INT8 sobre el modelo de billetes | `results/toolchain/billetes_pruning_test.json`; `results/quant/billetes_yolov8n_int8*.json` |
| 33 | Documentar la ficha del modelo y actualizar plan/README | `docs/modelo/ficha-baseline.md` |
| 34 | Medir el baseline de billetes en la Orange Pi (FP32/INT8, 8 y 4 hilos), con contenedores detenidos y restauración | `results/pi_bench/billetes_summary.json`; `billetes_clean_run_log.txt`; `hardware.md` §12.6 |
| 35 | Corregir el mapeo de clases 4/5 (2.000/20.000) en `data.yaml`, checkpoint, scripts y docs | `docs/modelo/ficha-baseline.md` §1; `metrics_corrected.json` |
| 36 | Transferir el modelo a la Orange Pi (`~/billetes-model/`) y verificar hashes + inferencia | `docs/entorno/entorno.md` §4.3; hashes `ef2fa9d6…`/`f9030641…` |
| 37 | Implementar la página web `pagina-web/` con el pipeline de 12 etapas y paridad con `predict_pi.py` | `pagina-web/`; 20/20 FP32 y 20/20 INT8; `tests/test_parity.py` |
| 38 | Construir la UI estilo TAM: workbench, rail, matrices, cascada y página `/modelo` | `pagina-web/app/static/`; capturas en `pagina-web/evidence/` |
| 39 | Contenedor `billetes-lab:1.0.0` no-root, read-only, 384 MB, 4 CPU y healthcheck | `docker ps` healthy; 28 pruebas pasan |
| 40 | Documentar arquitectura, pipeline, validación, despliegue y decisiones | `pagina-web/docs/`; `odd/tasks/pagina-web-billetes.md` |
| 41 | Añadir anatomía de pesos/kernels y sonda de activaciones (4 etapas) | `pagina-web/app/static/anatomia/`; `assets/models/billetes_probe.onnx`; `/anatomia` |
| 42 | Desplegar en la Orange Pi con Caddy `/billetes/` y dejar solo `billetes-lab` | `https://orange-server.tail3e4997.ts.net:8443/billetes/` (HTTPS) y `http://orange-server.local/billetes/`; health 200; INT8 297–318 ms; TAM detenidos |
| 43 | Descartar la poda: el podado 10 % con `C2f_v2` da 0.0024 y el conservador 0.6411 por un fallo del harness | `experiments/opt/pruned10/pruned10_val.json`; `experiments/opt/prune_ignore_c2f/` |
| 44 | Implementar B2: cuantización mixta por bloques + resolución, NSGA-II y harness PTQ | `scripts/b2_common.py`; `scripts/b2_search.py`; `experiments/opt/b2/search.json` |
| 45 | Medir B2 en PC: 9 políticas, mAP val, latencia, p95, RSS y tamaño | `experiments/opt/b2/results_384.json`; `experiments/opt/b2/bench_pc/` |
| 46 | Medir B2 en la Orange Pi con `billetes-lab` healthy y sin detener servicios | `~/billetes-model/b2/bench/`; `docs/optimizacion/b2-cuantizacion-mixta.md` §6 |
| 47 | Evaluar test una sola vez el modelo elegido `int8_384`: 0.9313 mAP50-95, −0.0028 vs FP32 | `experiments/opt/b2/res384/int8_test.json`; `docs/optimizacion/b2-cuantizacion-mixta.md` §6 |
| 48 | Demo en tiempo real en la Pi: 120 frames, 5.93 FPS, 127 ms end-to-end, 150.9 MB RSS | `results/pi_bench/b2_demo/`; `evidence/figures/b2_demo_frame_0040.jpg` |
| 49 | Integrar el `int8_384` en `pagina-web` 1.2.0: selector de tres modelos, pipeline multi-resolución y pre/post optimizados | `pagina-web/`; 35 pruebas; INT8 384 114–118 ms y página 236–245 ms en la placa |
| 50 | Verificar las tres URLs de Caddy con el nuevo HTML y el health 1.2.0 | `/billetes/`, `/billetes/modelo`, `/billetes/health` → 200 en LAN y Tailscale |

---

## 2. Pendiente

> **Ruta activa (2026-11-29):** P2 y P5–P11 (poda + NSGA-II sobre ratios de canales) quedan **superseded** por B2 (cuantización mixta + resolución). Ver `docs/optimizacion/b2-cuantizacion-mixta.md`. Se conservan como referencia histórica.

| # | Tarea | Depende de | Próximo paso | Prioridad |
|---:|---|---|---|---|
| P2 | Definir $\Delta$ con el IC bootstrap del baseline | — | Bootstrap sobre val; congelar $\Delta$ | Alta |
| P5 | Implementar la búsqueda multi-fidelidad (NSGA-II sobre proxy) y generar 12–16 candidatos | P2 | Espacio de 5 macro-grupos (57.915 combinaciones factibles); proxy barato; NSGA-II; diversificación; `test_pruning.py` para materializar | Alta |
| P6 | Evaluar mAP de los candidatos con pesos heredados | P5 | `yolo val` de cada ONNX/`.pt` podado | Alta |
| P7 | Medir 3–5 finalistas en la placa y calibrar el surrogate de latencia | P6 | `bench_pi.py`; 8 y 4 hilos; 10–15 mediciones cortas para el surrogate; Spearman proxy vs medido | Alta |
| P8 | Fine-tuning del finalista (0 o 1) | P7 | Solo si $\Delta$ no se cumple | Media |
| P9 | PTQ INT8 final del modelo podado | P7 | `quantize_onnx.py` con calibración de train (el INT8 del baseline ya está medido) | Alta |
| P10 | Benchmark INT8 del podado en la placa | P9 | `bench_pi.py`; comparar con FP32 y con el baseline INT8 | Alta |
| P11 | Test final y video con varios billetes | P10 | Script de demo; reportar conteo y fallos | Media |
| P12 | Validar la cámara (MIPI o USB) | — | `david` ya está en el grupo `video`; `/dev/video0` se abre con `sg video`, pero `VIDIOC_S_FMT` falla (pipeline ISP/sunxi-vin sin configurar). El demo se hizo con video. Falta `libcamera`/media-ctl o una webcam USB. | Media |
| P13 | Añadir refrigeración (ventilador/disipador) | — | Medir temperatura estable; repetir benchmark | Alta |
| P14 | Documento final de resultados | P11 | Tabla comparativa, figuras, conclusiones | Alta |
| P15 | Paquete de reproducibilidad | P11 | `requirements-freeze.txt`, scripts, comandos, seeds | Media |
| P16 | Revisar licencias (AGPL-3.0 de Ultralytics) | — | Decidir si el proyecto se publica; citar | Baja |
| P17 | Revisar el orden de clases con el autor del dataset | — | Confirmar 0=100k, 1=5k, etc. | Media |

---

## 3. Bloqueado

| # | Tarea | Bloqueo | Qué se necesita | Estado |
|---:|---|---|---|---|
| B1 | Desplegar en la NPU | No hay toolchain AWNN/ACUITY instalado; el driver reporta 4 MB de página; no se validó un NBG | SDK de Allwinner/VeriSilicon, documentación del target VIP9000, placa de prueba, validación de memoria | 🔴 |
| B2 | Entrenamiento completo en CPU en tiempo razonable | ~35 min/época extrapolado; 100 épocas ≈ 58 h | Usar Kaggle T4 o reducir épocas/subconjunto; decidir con el presupuesto | ✅ resuelto: 50 épocas en T4 (58.2 min) |
| B3 | Captura de cámara | No se validó el pipeline V4L2 ni hay cámara USB conectada; `david` no está en el grupo `video` | Agregar `david` a `video` (`sudo usermod -aG video david`), re-login y validar `v4l2-ctl`/`media-ctl`; o conectar una webcam USB | 🔴 |
| B4 | Benchmark sostenido sin throttling | No hay ventilador; 80–83 °C | Disipador/ventilador; protocolo de enfriamiento | 🟡 (mitigable) |
| B5 | Kaggle desde el navegador Brave | La extensión `browse` estaba `paired-offline` | Reconectar la extensión o usar la API (ya usada) | ✅ resuelto vía API |
| B6 | Verificar el SKU exacto del T527 (M02/M00) | No se puede leer el eFuse sin documentación/vendor | Herramienta de Allwinner o schematic | 🔴 |

---

## 4. Incidentes y cómo se resolvieron

| Incidente | Causa | Resolución | Estado |
|---|---|---|---|
| `docker compose up -d` como `david` falló con `permission denied` en `db.env` | `db.env`, `rag.env` y `backups/` son `root:root` 600/700 | `sudo docker compose -f /srv/apps/tam-labs/compose.yaml up -d` | ✅ restaurado y healthy |
| `tam-rag` no responde en `127.0.0.1:8010` desde el host | Su puerto no está publicado; se accede por Caddy/Tailscale | No se modificó; healthcheck interno healthy | ✅ esperado |
| El primer intento de poda no redujo parámetros | `C2f` usa `chunk`; DepGraph no poda esos grupos | Parche `C2f_v2` (equivalencia 4.8e-7) | ✅ resuelto |
| `torch.onnx.export` falló por `onnxscript` | PyTorch 2.15 usa el exporter nuevo por defecto | `dynamo=False` (legacy) | ✅ resuelto |
| El benchmark inicial tenía p95 inestable | Throttling térmico y contenedores | Corrida limpia con enfriamiento y contenedores detenidos | ✅ documentado |
| La extensión de Brave no estaba conectada | `browse.status` → `paired-offline` | Kaggle vía API con `~/.kaggle/kaggle.json` | ✅ resuelto |
| `lscpu -C` no reporta cachés | El kernel no expone `cpu0/cache/index*` | Se documenta como limitación; no se inventan valores | ⚪ aceptado |
| 8 labels vacíos con billete visible | Anotación faltante del export de Roboflow | Excluidos del derivado sin cambiar el split de las 14.261 imágenes restantes | ✅ resuelto |
| Kernel Kaggle v1: `train: 0 images` | Copió `/kaggle/input/datasets` (541 MB, 23 min) en vez del dataset anidado | Payload de un solo `.bin` y extracción secuencial; v2 completa | ✅ resuelto |
| `data.yaml` con `path: .` fallaba fuera del directorio del dataset | Ultralytics resuelve `path` contra el cwd | Se eliminó `path`; ahora usa el directorio del YAML | ✅ resuelto |
| `cache='ram'` en Kaggle | Ultralytics advierte resultados no deterministas | Se documenta; para reproducción estricta usar `cache='disk'` | ⚪ aceptado |
| Mapeo 4/5 invertido | Lectura visual inicial del dataset | Corregido a 4=2.000 (azul, Débora Arango) y 5=20.000 (naranja, Alfonso López); checkpoint y `data.yaml` re-guardados; sin reentrenar | ✅ resuelto |

---

## 5. Evidencia por tipo

| Tipo | Archivo | Qué prueba |
|---|---|---|
| Hardware crudo | `evidence/hardware/raw_audit_20261128_0212.txt` | CPU, RAM, storage, red, térmica, Docker |
| Hardware privilegiado | `evidence/hardware/sudo_readonly_audit.txt` | dmesg, NPU, mmc, zram |
| Hardware extra | `evidence/hardware/extra_facts.txt` | board release, Ethernet 100M, NPU IRQ |
| Benchmark | `results/pi_bench/all_runs.csv` | latencia/RSS/temperatura por modelo |
| Benchmark limpio | `results/pi_bench/clean_run_log.txt` | stop/restore de contenedores y corrida limpia |
| Toolchain | `results/toolchain/*.json` | ONNX, poda, ORT |
| Cuantización | `results/quant/*.json` | tamaño y nodos INT8 |
| Dataset | `results/dataset_audit/summary.json` | integridad, duplicados, clases |
| Dataset derivado | `dataset/billetes_det_v1/stats.json` | splits, fugas, conteos |
| Verificación | `results/dataset_audit/derived_verification.json` | 0 errores, 0 fugas |
| Figuras | `evidence/figures/*.png` | latencia, clases, áreas, temperatura |
| Baseline en placa | `results/pi_bench/billetes_summary.json` | FP32/INT8/podado, 8 y 4 hilos |
| Log de la placa | `results/pi_bench/billetes_clean_run_log.txt` | stop/restore de contenedores y enfriamiento |
| Clases | `results/dataset_audit/class_bbox_median_samples.png` | 6 denominaciones |
| Piloto | `runs/detect/experiments/pilot/*` | tiempo/época y curvas |
| Kaggle | `kaggle/gpu_probe/` | 2×T4, 15.36 GB |
| Baseline de billetes | `models/baseline/billetes_yolov8n_best.pt` + `.onnx` | modelo entrenado (50 épocas) |
| Métricas del baseline | `experiments/baseline/metrics.json` | val/test mAP, P/R por clase |
| Verificación local | `experiments/baseline/local_verification.json` | métricas idénticas + ONNX vs PyTorch |
| Ficha del modelo | `docs/modelo/ficha-baseline.md` | configuración, hashes, uso, limitaciones |
| Humo de poda | `results/toolchain/billetes_pruning_test.json` | poda 10 % sobre el modelo entrenado |
| Humo INT8 | `results/quant/billetes_yolov8n_int8.json` | PTQ QDQ sobre el ONNX de billetes |
| Página web | `pagina-web/` + `pagina-web/evidence/` | laboratorio visual, 28 pruebas, desplegado en la placa; solo `billetes-lab` |

---

## 6. Cómo retomar

1. Leer `plan.md` §10, `docs/estado-tareas.md` §2 y `docs/modelo/ficha-baseline.md`.
2. Confirmar el dataset: `.venv/bin/python scripts/verify_dataset.py` y `scripts/deep_check_dataset.py`.
3. Confirmar el baseline: `models/baseline/billetes_yolov8n_best.pt` y `.onnx` (hashes en la ficha).
4. **P1 (hecho):** el baseline FP32/INT8 ya está medido en la placa (376.3/220.4 ms a 8 hilos; `results/pi_bench/billetes_summary.json`).
5. **P2:** congelar $\Delta$ con bootstrap sobre val antes de ver candidatos.
6. Seguir P5–P11 en orden. No medir candidatos en la placa sin la línea base en las mismas condiciones.
7. Para la placa: detener contenedores solo si es necesario; restaurar con `sudo docker compose`.
8. No usar test hasta el final; no calibrar INT8 con val/test.
9. La página web está desplegada en `~/billetes-web/` de la placa y sirve `/billetes/`. Leer `pagina-web/README.md` y `pagina-web/docs/despliegue.md` antes de cambiarla; solo `billetes-lab` queda corriendo.

---

## 7. Criterio de cierre de esta fase

La fase de preparación se considera cerrada porque:

- El hardware está auditado y documentado con evidencia verificable.
- El dataset está auditado, convertido, dividido sin fuga y verificado.
- El modelo está seleccionado con criterios y medición real.
- La formulación matemática está escrita.
- El entorno está instalado, versionado y validado.
- La cadena ONNX/poda/INT8/ORT está validada de punta a punta.
- El benchmark real de la placa está hecho y documentado.
- Los pendientes y bloqueos están identificados con próximo paso.

**Fase 1 (entrenamiento) y medición del baseline cerradas:** el baseline de billetes está entrenado y verificado (test mAP50-95 0.9341), medido en la Orange Pi (FP32 376.3 ms / INT8 220.4 ms a 8 hilos) y con la cadena de poda/INT8 validada. La siguiente fase es congelar Δ y ejecutar la poda/cuantización con el modelo de billetes.
