# Experimentos

Cada experimento debe tener un nombre único y no sobrescribir otro. Ultralytics escribe por defecto en `runs/detect/<project>/<name>`; en este proyecto se usa `project=experiments` o `project=...` y se documenta la ruta real.

## Convención

```text
experiments/
├── pilot/                 # viabilidad, no línea base
├── baseline/              # YOLOv8n con dataset de billetes
├── pruning/               # candidatos podados
├── finetune/              # fine-tuning del finalista
├── int8/                  # calibración y modelos INT8
└── demo/                  # video y conteo
```

Nombre: `<modelo>_<dataset>_<imgsz>_<epochs>_<fecha>`; por ejemplo `yolov8n_billetes_640_e100_20261205`.

## Estado actual

- `pilot/smoke`: 1 época, 320 px, 600 imágenes (`runs/detect/experiments/pilot/smoke`).
- `pilot/yolov8n_640_e2`: 2 épocas, 640 px, 600/150 (`runs/detect/experiments/pilot/yolov8n_640_e2`).
- **`baseline/billetes_yolov8n_e50`**: 50 épocas, 640 px, 9.832 imágenes de train, 1×T4, seed 42. Artefactos en `experiments/baseline/` y pesos en `models/baseline/`. Métricas: val mAP50-95 0.9240 / test 0.9341. Ficha: `docs/modelo/ficha-baseline.md`.
- En `experiments/pilot/*/` se copiaron `results.csv` y `args.yaml` (pequeños) para consulta rápida; los pesos, curvas y artefactos completos siguen en `runs/`.
- El baseline no vive en `runs/` porque se entrenó en Kaggle; se descargó a `experiments/baseline/` (`metrics.json`, `results.csv`, `args.yaml`, curvas, log) y `models/baseline/` (pesos/ONNX).

Los pilotos están en `runs/detect/experiments/pilot/` porque Ultralytics antepone `runs/detect/` al `project`. No se mueven para no romper las rutas internas de Ultralytics; se referencian desde la documentación.

## Reglas

1. No reutilizar el nombre de un experimento anterior.
2. Guardar `results.csv`, `args.yaml`, curvas y pesos.
3. Anotar la versión de Ultralytics, el dataset, el `imgsz`, el batch, el seed y el dispositivo.
4. No mezclar el piloto con la línea base ni el modelo COCO con el de billetes.
5. No usar `test` para seleccionar; solo para la evaluación final.
6. No borrar experimentos; si se descartan, dejar una nota.
