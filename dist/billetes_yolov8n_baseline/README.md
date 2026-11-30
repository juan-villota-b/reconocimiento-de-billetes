# Entrega: YOLOv8n baseline para billetes colombianos

Modelo YOLOv8n entrenado con el dataset `billetes_det_v1` (6 denominaciones: 100.000, 50.000, 20.000, 10.000, 5.000 y 2.000 COP), listo para la fase de poda estructurada y cuantización PTQ INT8.

## Contenido

| Archivo | Descripción |
|---|---|
| `billetes_yolov8n_best.pt` | Mejor checkpoint (época 49), Ultralytics 8.4.220; nombres de clase corregidos |
| `billetes_yolov8n.onnx` | Export ONNX opset 17, entrada `[1,3,640,640]`, salida `[1,10,8400]` |
| `metrics.json` | mAP50, mAP50-95, P/R y métricas por clase en val y test (artefacto crudo de Kaggle) |
| `metrics_corrected.json` | Las mismas métricas con los nombres de clase corregidos (4=2.000, 5=20.000) |
| `train_meta.json` | Configuración, GPU, tiempos, parámetros, GFLOPs, hashes |
| `local_verification.json` | Validación local independiente + comparación ONNX/PyTorch + ORT CPU |
| `qualitative_predictions.json` | Predicciones sobre una imagen de test por clase (6/6 correctas) |
| `pi_results.json` | Latencia medida en la Orange Pi 4A (FP32/INT8/podado, 8 y 4 hilos) |
| `ficha-baseline.md` | Ficha completa: dataset, entrenamiento, resultados, uso, limitaciones |

## Resultados

| Split | mAP50-95 | mAP50 | Precisión | Recall |
|---|---:|---:|---:|---:|
| val (2.198 imágenes) | 0.9240 | 0.9884 | 0.9892 | 0.9883 |
| test (2.231 imágenes) | **0.9341** | **0.9949** | **0.9925** | **0.9906** |

- 3.139.218 parámetros, 8.76 GFLOPs a 640.
- Entrenamiento: 50 épocas, 1× Tesla T4, 58.2 min, seed 42.
- ONNX verificado: `max|Δ|` vs PyTorch 4.58e-4; ORT CPU x86 37.15 ms mediana (8 hilos).

## Medición en la Orange Pi 4A (8 hilos, CPU 0–7)

| Modelo | Latencia mediana | p95 | FPS | Tamaño | RSS pico |
|---|---:|---:|---:|---:|---:|
| FP32 | **376.3 ms** | 393.1 ms | 2.66 | 12.78 MB | 127.8 MB |
| INT8 (PTQ) | **220.4 ms** | 297.9 ms | 4.54 | 3.58 MB | 133.8 MB |

- FP32 → INT8: **−41.4 %** de latencia y **−72 %** de tamaño.
- 4 hilos: FP32 511.3 ms, INT8 265.8 ms.
- Protocolo: contenedores detenidos, 120 s de enfriamiento, 20 warmup + 100 runs, batch 1, ORT 1.32.0.

## En la Orange Pi

El modelo está en `~/billetes-model/`. La placa no tiene torch/Ultralytics; use el ONNX con el venv de `~/onnx-bench/venv`:

```bash
cd ~/billetes-model
~/onnx-bench/venv/bin/python predict_pi.py \
  --model billetes_yolov8n.onnx --image foto.jpg --out pred.jpg --conf 0.5
```

`billetes_yolov8n_best.pt` es el checkpoint canónico (para PC/entrenamiento); `billetes_yolov8n.onnx` es el artefacto de inferencia en la placa.

## Uso rápido

```bash
# Validar en test
yolo detect val model=billetes_yolov8n_best.pt data=data.yaml split=test imgsz=640

# Predecir
yolo detect predict model=billetes_yolov8n_best.pt source=imagen.jpg imgsz=640 conf=0.25
```

`data.yaml` debe apuntar al dataset `billetes_det_v1`; no incluye `path` (Ultralytics usa el directorio del YAML).

## Hashes SHA-256

```text
ef2fa9d6d482815621991708a1feccf248690671bf55eccdf73bf1fc8c69de93  billetes_yolov8n_best.pt
f90306417a25eb4e60612f52eae52891c7622ecc22f7ff6f7b8332552944bde5  billetes_yolov8n.onnx
```

> **Nota:** el `.pt` se re-guardó el 2026-11-28 para corregir los nombres de clase (4=2.000, 5=20.000). Los pesos no cambiaron; `0abe04b7…` era el hash del checkpoint original de Kaggle (en `train_meta.json`).

## Limitaciones

- Dataset de un billete por imagen (211 con 2–3); no garantiza escenas con varios billetes.
- No hay 1.000 COP en el dataset.
- El test es una partición nueva, reservada y usada una sola vez.
- El modelo se midió en la Orange Pi (FP32 376.3 ms / INT8 220.4 ms a 8 hilos); la demo con cámara y video aún no está hecha.
