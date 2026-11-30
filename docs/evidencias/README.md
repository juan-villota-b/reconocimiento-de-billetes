# Índice de evidencias

Las evidencias están separadas por tipo: **salidas crudas de terminal** (texto, verificables y difíciles de falsificar), **figuras** (PNG generadas a partir de datos) y **JSON/CSV** (resultados estructurados). No se presentan capturas de pantalla inventadas; cuando se muestra una figura, se indica el script que la generó.

---

## 1. Hardware (`evidence/hardware/`)

| Archivo | Qué contiene | Qué prueba |
|---|---|---|
| `raw_audit_20261128_0212.txt` | Salida completa de la auditoría: `lscpu`, `free`, `lsblk`, `df`, `ip`, `ss`, `lsusb`, `docker`, `systemctl`, térmicas, devfreq, módulos | Identidad de la placa, CPU, RAM, microSD, red, GPU/NPU, Docker |
| `sudo_readonly_audit.txt` | Auditoría con `sudo`: `dmesg`, `vipcore`, MMC, zram, PMIC, I2C, V4L2 | NPU real, tipo de almacenamiento, sensores, temperatura |
| `extra_facts.txt` | Board release, Ethernet 100 Mb/s, IRQ de NPU, topología, permisos de compose | Correcciones de red y almacenamiento |
| `npu_docker_detail.txt` | Detalle de NPU, contenedores, límites, mounts, imágenes | Estado de Docker y de la NPU (pre-`sudo`; leer con la nota) |
| `README.md` | Orden de lectura de las evidencias | Aclara qué archivo es definitivo para la NPU |

**Cómo leerlas:** son salidas literales de comandos; los valores están en la misma unidad que reporta Linux (`kB`, `mHz`, `°C` en milésimas para `thermal_zone`). Las interpretaciones están en `hardware.md`, no en los logs.

---

## 2. Figuras (`evidence/figures/`)

| Archivo | Qué muestra | Script |
|---|---|---|
| `latencia_pi.png` | Latencia mediana de FP32, podado, INT8 y podado+INT8, 8 vs 4 hilos | `scripts/make_figures.py` |
| `tamano_vs_latencia.png` | Tamaño ONNX vs latencia | `scripts/make_figures.py` |
| `temperatura_benchmark.png` | Temperatura antes/después de 100 inferencias | `scripts/make_figures.py` |
| `distribucion_clases.png` | Instancias por clase en train/valid original | `scripts/make_figures.py` |
| `area_bounding_boxes.png` | Distribución del área relativa de las cajas por clase | `scripts/make_figures.py` |
| `benchmark_table.png` | Tabla formateada del benchmark (render de terminal) | `scripts/render_evidence_png.py` |
| `estructura_proyecto.png` | Árbol del proyecto con tamaños (render de terminal) | `scripts/render_evidence_png.py` |
| `verificacion_dataset.png` | Resumen de la verificación del dataset (render de terminal) | `scripts/render_evidence_png.py` |
| `kaggle_baseline_complete.png` | Captura real (navegador Brave) del kernel v2 COMPLETE: 59m 38s, GPU T4 x2, dataset payload | — (captura del navegador) |
| `baseline_pred_sample.jpg` | Predicción del modelo sobre una imagen de test (clase 100.000, conf 0.91) | `yolo predict` |
| `pi_billetes_pred.jpg` | Predicción real en la Orange Pi: 2 billetes (100.000 y 5.000), 105.000 COP | `scripts/predict_pi.py` |

Las figuras se generan a partir de `results/pi_bench/all_runs.csv` y de los labels del dataset; no son dibujos manuales. Las tres imágenes `benchmark_table.png`, `estructura_proyecto.png` y `verificacion_dataset.png` son **renders de terminal** (PIL) de datos reales, no capturas de pantalla literales; se etiquetan así para no confundirlas con una captura del escritorio.

---

## 3. Dataset (`results/dataset_audit/`)

| Archivo | Qué contiene |
|---|---|
| `summary.json` | Conteos, clases, formatos, duplicados, fugas, problemas |
| `records.csv` | Una fila por imagen: split, tamaño, MD5, dHash, clases, instancias, áreas |
| `duplicates.csv` | Grupos de duplicados exactos y perceptuales |
| `problems.csv` | 963 labels sin imagen y otros problemas |
| `source_overlap.json` | Detalle de grupos que cruzan splits |
| `derived_verification.json` | Verificación independiente del derivado: 0 errores, 0 fugas |
| `deep_check.json` | Chequeo estricto: 14.261 imágenes decodificadas, labels de 5 campos, cajas dentro de imagen, 0 duplicados cross-split |
| `class_contact_sheet.png` | Muestras de las instancias más grandes por clase |
| `class_bbox_median_samples.png` | Muestras medianas por clase con caja superpuesta (evidencia de las 6 denominaciones) |

---

## 4. Toolchain y modelos (`results/toolchain/`, `results/quant/`)

| Archivo | Qué contiene |
|---|---|
| `pc_toolchain.json` | Export ONNX, entrada/salida, ORT en PC, poda básica |
| `pruning_test.json` | Poda 10 % con `C2f_v2`: params, MACs, ONNX, ORT |
| `yolov8n_pruned10.onnx` | Modelo podado exportado |
| `yolov8n_int8.json`, `yolov8n_pruned10_int8.json` | Tamaño, nodos, QDQ del INT8 |
| `yolov8n_int8_pc.json`, `yolov8n_pruned10_int8_pc.json` | Latencia INT8 en el PC (más lenta que FP32, evidencia de que no se extrapola) |
| `billetes_pruning_test.json` | Humo de poda 10 % sobre el modelo de billetes: params/MACs/ONNX/ORT |
| `billetes_yolov8n_int8.json`, `billetes_yolov8n_int8_ort.json` | Humo de PTQ INT8 sobre el ONNX de billetes |

---

## 5. Benchmark en la placa (`results/pi_bench/`)

| Archivo | Qué contiene |
|---|---|
| `all_runs.csv` | Todas las corridas: modelo, hilos, CPUs, mediana, p95, p99, RSS, temperatura |
| `clean_run_log.txt` | Stop/restore de contenedores, enfriamiento y corrida limpia |
| `clean_*.json` | Corridas limpias FP32/podado, 8 y 4 hilos |
| `int8_*.json` | Corridas INT8/podado+INT8, 8 y 4 hilos |
| `res_*.json` | Primera corrida exploratoria (con contenedores activos y sin enfriar) |
| `pi_bench_raw.txt` | Salida cruda de la primera corrida |
| `billetes_summary.json` | Baseline de billetes en la placa: FP32/INT8/podado, 8 y 4 hilos |
| `pi_billetes_*.json` | JSON crudos por corrida del modelo de billetes |
| `billetes_clean_run_log.txt` | Stop/restore de contenedores, enfriamiento y corridas del modelo de billetes |

**Nota:** las corridas `res_*` y `clean_*` no son intercambiables; las conclusiones usan las `clean_*` y `int8_*`, con la salvedad de la temperatura.

---

## 6. Piloto de entrenamiento (`runs/detect/experiments/pilot/`)

| Ruta | Qué contiene |
|---|---|
| `smoke/` | 1 época, 320 px, 600 imágenes; valida el dataset |
| `yolov8n_640_e2/` | 2 épocas, 640 px, 600/150; mide tiempo/época y curvas |

No es la línea base; es una prueba de viabilidad. Los resultados (mAP 0.283 tras 2 épocas) no se usan para conclusiones de precisión.

---

## 7. Kaggle (`kaggle/gpu_probe/`)

| Archivo | Qué contiene |
|---|---|
| `gpu_probe.ipynb` | Notebook que imprime GPU/CPU/RAM/versiones |
| `kernel-metadata.json` | Configuración del kernel (GPU, privado) |
| Salida | 2× Tesla T4, 15.36 GB, 4 CPU, 33.66 GB RAM, PyTorch 2.11+cu130 |

---

## 7b. Baseline de billetes (`experiments/baseline/`, `models/baseline/`)

| Archivo | Qué contiene |
|---|---|
| `models/baseline/billetes_yolov8n_best.pt` | Mejor checkpoint (época 49) del YOLOv8n de billetes |
| `models/baseline/billetes_yolov8n.onnx` | Export ONNX opset 17, salida `[1,10,8400]` |
| `experiments/baseline/metrics.json` | mAP/P/R por clase en val y test |
| `experiments/baseline/local_verification.json` | Verificación local + ONNX vs PyTorch + ORT |
| `experiments/baseline/train_meta.json` | Configuración, tiempos, hashes |
| `experiments/baseline/results.csv`, `results.png` | Curvas de las 50 épocas |
| `experiments/baseline/train.log` | Log completo del kernel de Kaggle |
| `docs/modelo/ficha-baseline.md` | Ficha del modelo y limitaciones |
| `dist/billetes_yolov8n_baseline.zip` | Paquete comprimido de entrega (17 MB) |

---

## 8. Reproducir las figuras

```bash
.venv/bin/python scripts/make_figures.py
```

Salida: `evidence/figures/*.png`. Los datos de entrada son `results/pi_bench/all_runs.csv` y los labels del dataset.
