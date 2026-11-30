# experiments/baseline — YOLOv8n billetes (50 épocas)

Entrenamiento en Kaggle, kernel `juandavid03/billetes-yolov8n-train` (v2), 1× Tesla T4.

| Dato | Valor |
|---|---|
| Dataset | `billetes_det_v1`: 9.832 train / 2.198 val / 2.231 test |
| Configuración | 640 px, batch 32, SGD auto, `cos_lr`, `close_mosaic=10`, seed 42 |
| Épocas | 50 (mejor: 49) |
| Tiempo | 3.489,7 s ≈ 58,2 min |
| Val | mAP50-95 0.9240, mAP50 0.9884 |
| Test | mAP50-95 0.9341, mAP50 0.9949 |
| Pesos | `../../models/baseline/billetes_yolov8n_best.pt` (6.51 MB) |
| ONNX | `../../models/baseline/billetes_yolov8n.onnx` (12.78 MB) |

## Contenido

| Archivo | Descripción |
|---|---|
| `metrics.json` | Métricas del kernel en val y test, por clase |
| `metrics_corrected.json` | Las mismas métricas con los nombres de clase corregidos (4=2.000, 5=20.000) |
| `local_verification.json` | Verificación local: mismas métricas + ONNX vs PyTorch + ORT CPU |
| `train_meta.json` | GPU, versiones, tiempo, params, GFLOPs, hashes |
| `results.csv` / `results.png` | Curvas de las 50 épocas |
| `args.yaml` | Hiperparámetros exactos |
| `train.log` | Log completo del kernel (JSON de Kaggle) |
| `confusion_matrix*.png` | Matriz de confusión de la validación durante el entrenamiento |
| `{val,test}_*.png` | Curvas PR/F1/P/R y matrices de confusión de la evaluación final |
| `val_batch0_labels.jpg`, `val_batch0_pred.jpg`, `train_batch0.jpg` | Muestras cualitativas |
| `billetes_yolov8n_last.pt` | Checkpoint de la época 50 |

Ficha completa y limitaciones: [`../../docs/modelo/ficha-baseline.md`](../../docs/modelo/ficha-baseline.md).
