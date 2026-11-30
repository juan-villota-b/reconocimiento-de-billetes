# Artefactos de modelos

Esta carpeta conserva los modelos **originales y optimizados por separado**. No se sobrescriben: cada experimento nuevo debe crear un subdirectorio o un nombre versionado.

> **Entregable principal:** `baseline/billetes_yolov8n_best.pt` y `baseline/billetes_yolov8n.onnx` (6 clases de billetes, 50 épocas). El resto de artefactos son de la validación de la cadena con COCO o pruebas de humo de poda/INT8.

## Contenido

| Ruta | Origen | Tamaño | Propósito | SHA-256 |
|---|---|---:|---|---|
| `baseline/billetes_yolov8n_best.pt` | Kaggle, 50 épocas | 6.53 MB | **Modelo de billetes (entregable)** | `ef2fa9d6…` |
| `baseline/billetes_yolov8n.onnx` | export del anterior | 12.78 MB | **ONNX de billetes (opset 17)** | `f9030641…` |
| `baseline/yolov8n.onnx` | `yolo export` (COCO) | 12.85 MB | Baseline COCO de la validación de toolchain | `67548ba4…` |
| `pretrained/yolov8n.pt` | Ultralytics (COCO) | 6.3 MB | Pesos preentrenados para transferencia | `f59b3d83…` |
| `pruned/yolov8n_pruned10.pt` | `scripts/test_pruning.py` (COCO) | 10.0 MB | Modelo podado 10 % (estructura) | `5b5434c1…` |
| `pruned/yolov8n_pruned10.onnx` | `torch.onnx.export` | 9.9 MB | ONNX del podado 10 % | `f77c7261…` |
| `quantized/yolov8n_int8.onnx` | `scripts/quantize_onnx.py` | 3.5 MB | INT8 QDQ del baseline COCO | `1b80c96f…` |
| `quantized/yolov8n_pruned10_int8.onnx` | `scripts/quantize_onnx.py` | 2.9 MB | INT8 QDQ del podado COCO | `6e1c68c8…` |

Los checksums completos están en `checksums.sha256`. El `.pt` de billetes se re-guardó para corregir los nombres de clase (4=2.000, 5=20.000); los pesos no cambiaron y el hash actual es `ef2fa9d6…`. La ficha del modelo de billetes (métricas, hashes, uso y limitaciones) está en [`../docs/modelo/ficha-baseline.md`](../docs/modelo/ficha-baseline.md).

## Reproducir

```bash
# Modelo de billetes: entrenamiento en Kaggle (ver kaggle/train_billetes)
kaggle kernels push -p kaggle/train_billetes

# Poda de humo sobre el modelo de billetes (10 %)
.venv/bin/python scripts/test_pruning.py \
  --model models/baseline/billetes_yolov8n_best.pt --ratio 0.1 \
  --out results/toolchain/billetes_yolov8n_pruned10.pt \
  --json results/toolchain/billetes_pruning_test.json

# INT8 de humo sobre el ONNX de billetes (calibrar con train, nunca con val/test)
.venv/bin/python scripts/quantize_onnx.py \
  --model models/baseline/billetes_yolov8n.onnx \
  --out results/quant/billetes_yolov8n_int8.onnx --calib 100
```

## Reglas

1. No sobrescribir un modelo con otro distinto; usar nombre versionado.
2. Mantener el `.pt` y el `.onnx` del mismo experimento juntos.
3. No mezclar el modelo COCO con el de billetes en la misma tabla de resultados.
4. Guardar el JSON de métricas junto al modelo (`results/`).
5. No calibrar INT8 con val/test.
