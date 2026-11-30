# Modelo optimizado — YOLOv8n billetes INT8 384

**Archivo:** `billetes_yolov8n_int8_384.onnx`
**SHA-256:** `18aab131f0a50a3025226fbf44b81d9d212639659db4888da5e7afc37673800f`
**Tamaño:** 3.48 MB
**Entrada:** `images [1, 3, 384, 384]` float32, RGB, letterbox, `/255`
**Salida:** `output0 [1, 10, 3024]` (`4` caja + `6` clases, 3024 anchors)
**Clases:** `0=100000`, `1=5000`, `2=50000`, `3=10000`, `4=2000`, `5=20000`

## Métricas

| Split | mAP50-95 | mAP50 | Precisión | Recall |
|---|---:|---:|---:|---:|
| val (2.198) | 0.9271 | 0.987 | 0.983 | 0.979 |
| **test (2.231)** | **0.9313** | **0.9920** | 0.9895 | 0.9795 |

Test por clase:

| Clase | mAP50-95 | AP50 |
|---|---:|---:|
| 100.000 | 0.8832 | 0.9744 |
| 5.000 | 0.9231 | 0.9916 |
| 50.000 | 0.9819 | 0.9987 |
| 10.000 | 0.9556 | 1.0000 |
| 2.000 | 0.8953 | 0.9994 |
| 20.000 | 0.9484 | 0.9876 |

Referencia FP32 640 test: 0.9341 mAP50-95. Caída: **−0.0028**. La clase 100.000 cae 0.0215; el resto queda dentro de ±0.01.

## Orange Pi 4A

| Métrica | Valor |
|---|---:|
| Latencia mediana (8 hilos) | **100–112 ms** |
| p95 (contenedor web activo) | variable, 135–153 ms |
| RSS pico (modelo solo) | **94.1 MB** |
| Tamaño | 3.48 MB |
| Demo end-to-end | **127 ms / 5.93 FPS** |
| RSS demo (OpenCV/PIL/video) | 150.9 MB |

Comparación: FP32 640 = 376.3 ms / 12.78 MB / 127.8 MB; INT8 640 = 220.4 ms / 3.58 MB / 133.8 MB.

## Uso

```bash
~/onnx-bench/venv/bin/python predict_pi.py \
  --model billetes_yolov8n_int8_384.onnx \
  --image foto.jpg --imgsz 384 --conf 0.5 --out pred.jpg
```

Demo de video:

```bash
~/onnx-bench/venv/bin/python b2_demo_pi.py \
  --model billetes_yolov8n_int8_384.onnx \
  --source video.mp4 --imgsz 384 --out demo.mp4 --conf 0.5
```

## Procedencia

- Baseline: `models/baseline/billetes_yolov8n_best.pt`, SHA-256 `ef2fa9d6…`.
- Export: Ultralytics ONNX, `imgsz=384`, opset 17, estático, simplificado.
- Cuantización: PTQ QDQ, 300 imágenes de **train**, per-channel, activaciones asimétricas, pesos simétricos.
- **No se reentrenó.** Los pesos son los del baseline; solo cambió el formato numérico y la resolución de export.

## Limitaciones

- La clase 100.000 es la más afectada en test (−0.0215).
- El demo a 384 usa `conf=0.5`; para escenas amplias sigue aplicando la limitación de escala del baseline.
- La Pi no tiene ventilador; la temperatura y la carga del contenedor `billetes-lab` afectan la cola de latencia.
