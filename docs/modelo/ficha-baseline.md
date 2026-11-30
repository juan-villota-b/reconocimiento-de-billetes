# Ficha del modelo baseline — YOLOv8n billetes colombianos

**Modelo:** YOLOv8n (Ultralytics 8.4.220), transferencia de aprendizaje desde COCO.
**Dataset:** `billetes_det_v1` (14.261 imágenes, 6 denominaciones).
**Entrenamiento:** Kaggle, 1× Tesla T4, 50 épocas, 640 px, batch 32, seed 42.
**Fecha:** 2026-11-28.
**Artefactos:** `models/baseline/billetes_yolov8n_best.pt`, `models/baseline/billetes_yolov8n.onnx`, `experiments/baseline/`.

> **Modelo optimizado (2026-11-29):** `models/optimized/billetes_yolov8n_int8_384.onnx` — INT8 PTQ a 384×384, test mAP50-95 **0.9313** (−0.0028), **100–112 ms** y **94.1 MB** en la Pi, 3.48 MB. Ficha: [`docs/optimizacion/b2-cuantizacion-mixta.md`](../optimizacion/b2-cuantizacion-mixta.md).

---

## 1. Identificación y hashes

| Artefacto | Tamaño | SHA-256 |
|---|---:|---|
| `billetes_yolov8n_best.pt` | 6.529.383 B (6.53 MB) | `ef2fa9d6d482815621991708a1feccf248690671bf55eccdf73bf1fc8c69de93` |
| `billetes_yolov8n.onnx` | 12.778.085 B (12.78 MB) | `f90306417a25eb4e60612f52eae52891c7622ecc22f7ff6f7b8332552944bde5` |
| `billetes_yolov8n_last.pt` | 6.529.447 B | (checkpoint época 50, en `experiments/baseline/`) |

> **Nota de hashes (2026-11-28):** el `.pt` se re-guardó para corregir los nombres de clase (IDs 4/5). Los pesos no cambiaron, pero el archivo sí: `0abe04b7…` era el hash del checkpoint original de Kaggle (registrado en `experiments/baseline/train_meta.json`). El ONNX no cambió (`f9030641…`).

> **Corrección de mapeo (2026-11-28):** el dataset se documentó inicialmente con 4=20.000 y 5=2.000. La foto real de un billete naranja de 20.000 (predicho como clase 5) y las muestras del dataset (clase 4 azul con Débora Arango = 2.000; clase 5 naranja con Alfonso López = 20.000) confirman que los nombres estaban invertidos. Se corrigieron `data.yaml`, el checkpoint y la documentación; **los pesos no cambiaron**. El mAP por clase se reasignó: 2.000 = 0.894 en test, 20.000 = 0.953.

- Arquitectura: 73 capas fusionadas, **3.139.218 parámetros**, **8.76 GFLOPs** a 640.
- ONNX: opset 17, entrada `images` `[1,3,640,640]` float32, salida `output0` `[1,10,8400]` (6 clases + 4 coords), 233 nodos.
- Clases: `0=100000`, `1=5000`, `2=50000`, `3=10000`, `4=2000`, `5=20000`.

## 2. Entrenamiento

| Parámetro | Valor |
|---|---|
| Checkpoint inicial | `yolov8n.pt` (COCO) |
| `imgsz` / `batch` | 640 / 32 |
| Épocas | **50** (presupuesto fijo; sin early stopping, `patience=50`) |
| Optimizador | `auto` → SGD, `cos_lr=True` |
| Augmentación | Por defecto (mosaico, HSV, flip, escala); `close_mosaic=10` |
| `cache` | `ram` |
| Semilla / determinismo | 42 / `deterministic=True` |
| GPU | 1× Tesla T4 (la segunda no se usó) |
| Tiempo de entrenamiento | **3.489,7 s ≈ 58,2 min** |
| Mejor época | **49** (mAP50-95 val 0.92396) |

**Nota de reproducibilidad:** Ultralytics advierte que `cache='ram'` puede producir resultados no deterministas. El entrenamiento es reproducible en configuración y semilla, pero no se garantiza bit a bit; para una reproducción estricta usar `cache='disk'`. El dataset, las épocas y el resto de hiperparámetros están fijados en `experiments/baseline/args.yaml`.

## 3. Resultados

### 3.1 Validación (2.198 imágenes, 2.208 instancias)

| Métrica | Valor |
|---|---:|
| **mAP50-95** | **0.9240** |
| **mAP50** | **0.9884** |
| Precisión | 0.9892 |
| Recall | 0.9883 |

| Clase | mAP50-95 | AP50 |
|---|---:|---:|
| 100.000 | 0.7792 | 0.9525 |
| 5.000 | 0.9364 | 0.9880 |
| 50.000 | 0.9530 | 1.0000 |
| 10.000 | 0.9637 | 1.0000 |
| 2.000 | 0.9628 | 0.9995 |
| 20.000 | 0.9491 | 0.9901 |

### 3.2 Test (2.231 imágenes, 2.243 instancias) — evaluación final, una sola vez

| Métrica | Valor |
|---|---:|
| **mAP50-95** | **0.9341** |
| **mAP50** | **0.9949** |
| Precisión | 0.9925 |
| Recall | 0.9906 |

| Clase | mAP50-95 | AP50 |
|---|---:|---:|
| 100.000 | 0.9047 | 0.9893 |
| 5.000 | 0.9272 | 0.9889 |
| 50.000 | 0.9785 | 0.9996 |
| 10.000 | 0.9476 | 1.0000 |
| 2.000 | 0.8936 | 0.9999 |
| 20.000 | 0.9528 | 0.9914 |

**Lectura:** el modelo supera ampliamente el umbral de reversión del plan (mAP50-95 test < 0.60) y no requiere cambiar a YOLOv8s. La clase más difícil es 2.000 (0.894), seguida de 100.000 (0.905); 20.000 queda en 0.953. La diferencia val/test es pequeña (+0.010), señal de que el split reservado no está sobreajustado.

### 3.3 Verificación independiente

`scripts/verify_baseline.py` repitió la validación en el PC (CPU, mismas imágenes) y reprodujo **exactamente** las métricas de Kaggle:

- val mAP50-95 0.924015, test 0.934050 (idénticos a los del kernel).
- ONNX checker OK; `max|Δ|` PyTorch vs ONNX Runtime ≈ **4e-4** (3.97e-4 en la última corrida).
- ORT CPU x86 (8 hilos): mediana **30.69 ms**, p95 33.82 ms, 50 runs tras 10 warmups (28–37 ms según la carga del PC).

### 3.4 Comprobación cualitativa

Una imagen de test por clase: **6/6 detecciones correctas**, confianza 0.910–0.974. Salida en `experiments/baseline/qualitative_predictions.json`; figura en `evidence/figures/baseline_pred_sample.jpg`.

### 3.5 Medición en la Orange Pi 4A

Protocolo: contenedores detenidos, 120 s de enfriamiento entre bloques, 20 warmup + 100 runs, batch 1, ORT 1.32.0 CPU, entrada 640×640.

**8 hilos (CPU 0–7):**

| Modelo | Latencia mediana | p95 | FPS | Tamaño | RSS pico | Temp. máx. |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | **376.3 ms** | 393.1 ms | 2.66 | 12.78 MB | 127.8 MB | 76.4 °C |
| INT8 (PTQ, 100 calib) | **220.4 ms** | 297.9 ms | 4.54 | 3.58 MB | 133.8 MB | 75.5 °C |
| Podado 10 % FP32* | **318.7 ms** | 694.1 ms* | 3.14 | 10.27 MB | 119.4 MB | 78.3 °C |

**4 hilos (clúster rápido 4–7):**

| Modelo | Latencia mediana | p95 | FPS | RSS pico | Temp. máx. |
|---|---:|---:|---:|---:|---:|
| FP32 | 511.3 ms | 516.3 ms | 1.96 | 127.8 MB | 69.1 °C |
| INT8 | 265.8 ms | 266.7 ms | 3.76 | 134.6 MB | 66.3 °C |

- FP32 → INT8: **−41.4 %** de latencia y **−72 %** de tamaño. 8 vs 4 hilos: −26.4 % (FP32), −17.1 % (INT8).
- p95/mediana FP32 = 1.045; RSS ≤ 134.6 MB; temperatura máxima 78.3 °C. En los bloques de 8 hilos la frecuencia se mantuvo en 1.416/1.8 GHz.
- **\*Podado 10 %:** smoke test sin fine-tuning, export de humo con 6 salidas; el p95 no es comparable. La poda real se hará en la fase 3 con export limpio.
- Evidencia: `results/pi_bench/billetes_summary.json`, `pi_billetes_*.json`, `billetes_clean_run_log.txt`; detalle en `hardware.md` §12.6.

## 4. Artefactos

```text
models/baseline/
├── billetes_yolov8n_best.pt     # entregable principal (mejor época 49)
├── billetes_yolov8n.onnx        # export para poda/cuantización/despliegue
└── yolov8n.onnx                 # baseline COCO de la validación de toolchain (no es el entregable)

experiments/baseline/
├── metrics.json                 # métricas val/test del kernel
├── local_verification.json      # verificación local + ONNX
├── train_meta.json              # configuración, tiempos, hashes
├── results.csv / results.png    # 50 épocas
├── args.yaml                    # hiperparámetros exactos
├── train.log                    # log completo del kernel
├── {val,test}_*.png             # curvas, matrices de confusión
├── confusion_matrix*.png        # validación durante el entrenamiento
└── billetes_yolov8n_last.pt     # checkpoint época 50

results/pi_bench/
├── billetes_summary.json        # medición en la placa (FP32/INT8/podado, 8 y 4 hilos)
├── pi_billetes_*.json           # JSON crudos por corrida
└── billetes_clean_run_log.txt   # stop/restore, enfriamiento y corridas
```

## 5. Uso

```bash
# Validar en test (desde la raíz del proyecto)
.venv/bin/yolo detect val model=models/baseline/billetes_yolov8n_best.pt \
  data=dataset/billetes_det_v1/data.yaml split=test imgsz=640 device=cpu

# Predecir una imagen
.venv/bin/yolo detect predict model=models/baseline/billetes_yolov8n_best.pt \
  source=ruta/a/imagen.jpg imgsz=640 conf=0.25

# Exportar de nuevo (si se necesita otro formato)
.venv/bin/yolo export model=models/baseline/billetes_yolov8n_best.pt \
  format=onnx imgsz=640 opset=17 dynamic=False simplify=True nms=False
```

## 6. Compatibilidad con la fase de optimización

Medición en la placa del baseline y su PTQ: FP32 376.3 ms → INT8 220.4 ms (−41.4 %) a 8 hilos; el podado de humo al 10 % dio 318.7 ms de mediana (p95 no comparable por el export con 6 salidas). Detalle en §3.5.

Pruebas de humo ejecutadas sobre el modelo entrenado (no son resultados finales de poda/cuantización):

| Prueba | Resultado |
|---|---|
| Poda estructurada 10 % (`scripts/test_pruning.py --model ... --ratio 0.1`) | forward OK; params 3.139.218 → 2.519.234 (0.8025); MACs 4.352G → 3.480G (0.7996); ONNX 10.27 MB; ORT x86 27.52 ms |
| PTQ INT8 (`scripts/quantize_onnx.py`, 100 imágenes de train) | 3.58 MB, 606 nodos, QDQ S8S8; salida `[1,10,8400]`; ORT x86 65.7 ms (más lento que FP32 en x86) |

**Advertencia:** el INT8 en el PC x86 fue más lento que FP32, igual que con COCO. No se puede extrapolar a la Orange Pi; la medición válida es en la CPU A55 con dotprod. La poda y la cuantización finales se deciden en la fase 3–6 del plan.

## 7. Limitaciones

1. **Un billete por imagen** (211 imágenes con 2–3). El mAP de test mide el dataset individual; no garantiza escenas con varios billetes, oclusión o perspectiva. La demo de video es una prueba aparte.
2. **No hay 1.000 COP** en el dataset; el modelo no reconoce esa denominación.
3. **El test es una partición nueva**, no la partición oficial de Roboflow (el original no tenía test). Se reservó y se usó una sola vez.
4. **8 imágenes con billete sin anotar** se excluyeron; el dataset no es perfecto.
5. **El entrenamiento fue en T4**, no en la Orange Pi; los tiempos de entrenamiento no son comparables con la latencia de inferencia.
6. **La clase 100.000 tiene el mAP más bajo en val (0.779)**; revisar casos y balance si se requiere más precisión.
7. **Licencia:** Ultralytics es AGPL-3.0; revisar antes de publicar/distribuir.
8. **Escenas amplias:** en una foto de escritorio de 1600×1200 el billete de 20.000 ocupaba ~6 % del área y el modelo lo confundió con 5.000 (0.78). Al recortarlo y llenar el frame lo clasificó como 20.000 (0.92). El modelo está entrenado con close-ups; para escenas amplias hay que acercar/recortar o reentrenar con contexto y varios billetes.
9. **Falsos positivos en papel:** una servilleta en el borde se detectó como 5.000 con 0.34 a `conf=0.25`; con `conf=0.5` desaparece. El modelo no tiene objectness y el umbral bajo es permisivo.

## 8. Reproducción

```bash
# 1. Dataset (local)
.venv/bin/python scripts/verify_dataset.py
.venv/bin/python scripts/deep_check_dataset.py

# 2. Subir payload a Kaggle (si no existe)
cd dataset/billetes_det_v1
zip -q -r -1 ../../kaggle/dataset-payload/billetes_det_v1.zip.bin data.yaml images labels
cd ../..
kaggle datasets create -p kaggle/dataset-payload -r skip

# 3. Entrenar
kaggle kernels push -p kaggle/train_billetes
kaggle kernels status juandavid03/billetes-yolov8n-train
kaggle kernels output juandavid03/billetes-yolov8n-train -p /tmp/kaggle-out

# 4. Verificar localmente
.venv/bin/python scripts/verify_baseline.py \
  --weights models/baseline/billetes_yolov8n_best.pt \
  --onnx models/baseline/billetes_yolov8n.onnx \
  --out experiments/baseline/local_verification.json
```

Los hiperparámetros exactos están en `experiments/baseline/args.yaml`; el log completo, en `experiments/baseline/train.log`.
