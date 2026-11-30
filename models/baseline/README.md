# models/baseline

**Entregable principal:** detector YOLOv8n de 6 denominaciones de billetes colombianos.

| Archivo | Qué es |
|---|---|
| `billetes_yolov8n_best.pt` | Mejor checkpoint (época 49), 6.51 MB, Ultralytics 8.4.220 |
| `billetes_yolov8n.onnx` | Export ONNX opset 17, entrada `[1,3,640,640]`, salida `[1,10,8400]`, 12.78 MB |
| `yolov8n.onnx` | Baseline COCO usado solo para validar la cadena de despliegue (no es el entregable) |

- Test: **mAP50-95 0.9341**, mAP50 0.9949, precisión 0.9925, recall 0.9906.
- Ficha completa, hashes y limitaciones: [`../../docs/modelo/ficha-baseline.md`](../../docs/modelo/ficha-baseline.md).
- Paquete comprimido: [`../../dist/billetes_yolov8n_baseline.zip`](../../dist/billetes_yolov8n_baseline.zip).
