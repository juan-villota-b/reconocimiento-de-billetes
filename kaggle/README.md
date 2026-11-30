# Kaggle

Recursos de Kaggle para el proyecto. Cuenta: `juandavid03`.

| Carpeta | Recurso | Estado |
|---|---|---|
| `gpu_probe/` | Kernel `juandavid03/gpu-probe-opencode` (2×T4, 33.66 GB RAM) | COMPLETE |
| `dataset/` | Dataset `juandavid03/billetes-det-v1` (árbol extraído: `data.yaml`, `images/`, `labels/`) | READY |
| `dataset-payload/` | Dataset `juandavid03/billetes-det-v1-payload` (un único `billetes_det_v1.zip.bin`) | READY — usado por el kernel |
| `train_billetes/` | Kernel `juandavid03/billetes-yolov8n-train` (script de entrenamiento) | **COMPLETE v2** (50 épocas, 58.2 min) |

## Por qué el payload

Kaggle descomprime automáticamente los `.zip` subidos al nivel raíz de un dataset, y el mount FUSE resultante es lento para 28k archivos pequeños (copiar 541 MB tardó 23 min en el kernel v1). El payload sube el mismo zip con extensión `.bin`; el kernel lo extrae secuencialmente a `/kaggle/working` en segundos y borra la copia al terminar.

> El `data.yaml` dentro del payload es informativo: el kernel escribe su propio YAML con ruta absoluta a la copia de trabajo. El `data.yaml` local (sin `path`) es el que se usa para validar/predecir desde el proyecto.

## Comandos

```bash
# Dataset payload (primera vez / nueva versión)
kaggle datasets create  -p kaggle/dataset-payload -r skip
kaggle datasets version -p kaggle/dataset-payload -r skip -m "..."

# Entrenamiento
kaggle kernels push   -p kaggle/train_billetes
kaggle kernels status juandavid03/billetes-yolov8n-train
kaggle kernels output juandavid03/billetes-yolov8n-train -p /tmp/kaggle-out

# Cuota de GPU
kaggle quota
```

## Configuración del kernel

- Tipo: *script* (`kernel_type: script`), privado, `enable_gpu: true`, `enable_internet: true`.
- Dataset adjunto: `juandavid03/billetes-det-v1-payload`.
- 50 épocas, 640 px, batch 32, 1× T4, seed 42, `patience=50` (sin early stopping), `cos_lr`, `close_mosaic=10`.
- Salida: `/kaggle/working/output` (pesos, ONNX, métricas, figuras); el dataset copiado y `runs/` se eliminan antes de cerrar.

## Registro de incidentes

- **v1 (ERROR).** El script tomó `/kaggle/input/datasets` como raíz del dataset y copió 541 MB en 23 min; el árbol real estaba en `/kaggle/input/datasets/juandavid03/billetes-det-v1`, por lo que `train` quedó con 0 imágenes. Corregido en v2 con el payload.
- **v2 (COMPLETE).** 50 épocas, 58.2 min. Val mAP50-95 0.9240; test mAP50-95 **0.9341**, mAP50 0.9949. Salida descargada a `models/baseline/` y `experiments/baseline/`.
