# Entorno de desarrollo y dependencias

**Fecha:** 2026-11-28.
**Objetivo:** dejar reproducible el entorno del PC, de la Orange Pi 4A y de Kaggle, con versiones fijadas y pruebas de funcionamiento.
**Evidencia:** `docs/entorno/requirements-freeze.txt`, `results/toolchain/`, `results/pi_bench/`, `evidence/hardware/`.

---

## 1. PC de desarrollo

| Componente | Valor |
|---|---|
| CPU | Intel Core i5-13420H, 8 núcleos (4 P + 4 E), 12 hilos, hasta 4.6 GHz |
| RAM | 16 GB (14 GiB visibles) |
| GPU | Intel UHD Graphics (Raptor Lake-P), sin CUDA |
| Disco | NVMe, 367 GB, ~109 GB libres |
| SO | Ubuntu 26.04 (Linux) |
| Python del sistema | **3.14.4** (demasiado nuevo para PyTorch/Ultralytics estables) |
| Python del proyecto | **3.12.15** en `.venv` (creado con `uv`) |
| `uv` | Instalado en `~/.local/bin/uv` |
| Docker | No se usa en el PC para este proyecto |

**Decisión:** no se instala nada en el Python del sistema. Todo va en `.venv` con Python 3.12. El Python 3.14 del sistema se usa solo para scripts de auditoría que dependen de PIL/numpy (análisis del dataset), no para entrenamiento.

---

## 2. Entorno del proyecto (`.venv`)

### 2.1 Creación

```bash
cd "/home/juan-david/Documentos/Semestre_VIII/Optimización/Proyecto Optimizacion"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python \
  ultralytics torch-pruning onnx onnxruntime onnxsim \
  opencv-python-headless matplotlib pandas scikit-learn pyyaml psutil tqdm ml_dtypes
```

### 2.2 Versiones instaladas

| Paquete | Versión |
|---|---|
| torch | **2.15.0+cpu** |
| torchvision | 0.29.2+cpu |
| ultralytics | **8.4.220** |
| torch-pruning | **1.6.0** (PyPI reporta 1.6.1; el módulo expone 1.6.0) |
| onnx | **1.23.2** |
| onnxruntime | **1.32.0** |
| onnxsim | 0.8.1 (`onnxslim` 0.1.99) |
| opencv-python-headless | 5.1.0 |
| numpy | 2.5.4 |
| matplotlib | 3.11.2 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| PyYAML | 6.0.4 |
| psutil | 7.2.2 |
| ml_dtypes | 0.7.0 |

El listado completo está en `docs/entorno/requirements-freeze.txt` (58 paquetes).

### 2.3 Verificación

```bash
.venv/bin/python -c "import torch, ultralytics, onnxruntime; \
  print(torch.__version__, ultralytics.__version__, onnxruntime.__version__)"
# 2.15.0+cpu 8.4.220 1.32.0

.venv/bin/yolo checks
```

- `torch` CPU: 8 hilos por defecto (`torch.get_num_threads()`).
- `onnxruntime` providers en el PC: `AzureExecutionProvider`, `CPUExecutionProvider`.
- `ultralytics` descarga `yolov8n.pt` (6.55 MB) desde GitHub la primera vez; queda en el directorio del proyecto.

---

## 3. Repositorios externos

```text
repos/
└── Torch-Pruning/     # clon shallow, commit c3be490 (2026-11-13), licencia MIT
```

- **Torch-Pruning** se clonó para leer el ejemplo oficial de YOLOv8 y adaptar `C2f_v2`. La instalación de trabajo es la de PyPI (`torch-pruning`), no el clon; el clon es referencia y permite fijar el commit.
- **Ultralytics** no se clonó: se usa el paquete de PyPI. El código fuente se puede inspeccionar en `.venv/lib/python3.12/site-packages/ultralytics/`.
- **ONNX Runtime** no se clonó: se usa el wheel oficial.
- No se mezclan repos de terceros con el código propio; `scripts/` contiene solo código del proyecto.

Comando:

```bash
git clone --depth 1 https://github.com/VainF/Torch-Pruning.git repos/Torch-Pruning
git -C repos/Torch-Pruning rev-parse HEAD
# c3be4903186ddbf284c109dcb2147a380f26265e
```

---

## 4. Entorno de la Orange Pi 4A

### 4.1 Sistema

- Debian 12 bookworm, kernel 5.15.147-sun55iw3, aarch64.
- Python 3.11.2 (sistema), sin numpy/onnxruntime/torch.
- Se creó un venv **solo para inferencia** en `/home/david/onnx-bench/venv`:

```bash
ssh david@orange-server
mkdir -p ~/onnx-bench
python3 -m venv ~/onnx-bench/venv
~/onnx-bench/venv/bin/pip install --no-cache-dir --upgrade pip
~/onnx-bench/venv/bin/pip install --no-cache-dir \
  onnxruntime==1.32.0 numpy psutil
```

### 4.2 Versiones en la placa

| Paquete | Versión |
|---|---|
| Python | 3.11.2 |
| onnxruntime | **1.32.0** (wheel `manylinux_2_28_aarch64`) |
| numpy | 2.4.6 |
| psutil | última compatible |

- `onnxruntime` providers: `AzureExecutionProvider`, `CPUExecutionProvider`.
- **No se instaló Torch ni Ultralytics en la placa**: no hacen falta para inferencia y consumirían RAM/espacio.
- No se instalaron paquetes globales (`apt`, `pip --user`); todo está en el venv de usuario.
- No se modificó el sistema, las redes, los contenedores ni los datos.

### 4.3 Modelos y scripts copiados

```bash
# Cadena COCO de validación
scp models/baseline/yolov8n.onnx models/pruned/yolov8n_pruned10.onnx \
    results/quant/yolov8n_int8.onnx results/quant/yolov8n_pruned10_int8.onnx \
    scripts/bench_pi.py david@orange-server:~/onnx-bench/

# Modelo de billetes (carpeta de entrega, 2026-11-28)
ssh david@orange-server 'mkdir -p ~/billetes-model'
scp -r dist/billetes_yolov8n_baseline/. david@orange-server:~/billetes-model/
scp results/quant/billetes_yolov8n_int8.onnx scripts/predict_pi.py \
    david@orange-server:~/billetes-model/
```

Los resultados se guardaron en `~/onnx-bench/*.json` y se copiaron a `results/pi_bench/`.

**`~/billetes-model/`** contiene el entregable en la placa: `billetes_yolov8n_best.pt` (checkpoint canónico, 6.53 MB), `billetes_yolov8n.onnx` (runtime, 12.78 MB), `billetes_yolov8n_int8.onnx` (PTQ de humo, 3.58 MB), `predict_pi.py`, la ficha, las métricas y `pi_results.json`. La placa **no tiene torch/Ultralytics**; para inferir se usa el ONNX con el venv de `~/onnx-bench/venv`:

```bash
ssh david@orange-server 'cd ~/billetes-model && \
  ~/onnx-bench/venv/bin/python predict_pi.py \
    --model billetes_yolov8n.onnx --image foto.jpg --out pred.jpg --conf 0.5'
```

Hashes verificados en la placa: `ef2fa9d6…` (best.pt) y `f9030641…` (ONNX), iguales a `models/checksums.sha256`.

---

## 5. Validación de la cadena de herramientas (PC)

### 5.1 Export ONNX

```bash
.venv/bin/python scripts/validate_toolchain.py
```

Resultado:

| Métrica | Valor |
|---|---|
| Modelo | `yolov8n.pt` (COCO) |
| ONNX | 12.85 MB, opset 17, `dynamic=False`, `simplify=True`, `nms=False` |
| Entrada | `images` `[1,3,640,640]` float32 |
| Salida | `output0` `[1,84,8400]` |
| ONNX checker | OK, 233 nodos |
| ORT PC (8 hilos) | mediana 30.1 ms, p95 52.0 ms |

**Hecho [H]:** la exportación y la inferencia ORT funcionan en el PC. La salida `(1,84,8400)` es la esperada para 80 clases + 4 coordenadas.

### 5.2 Poda estructurada

```bash
.venv/bin/python scripts/test_pruning.py
```

Resultado:

| Métrica | Antes | Después (10 % canales) | Ratio |
|---|---:|---:|---:|
| Parámetros | 3.157.200 | 2.537.216 | 0.804 |
| MACs | 4.402.208.000 | 3.530.118.400 | 0.802 |
| ONNX | 12.85 MB | 10.35 MB | 0.805 |
| ORT PC | 30.1 ms | 26.1 ms | 0.87 |
| Forward | OK | OK | — |

- El parche `C2f_v2` es numéricamente equivalente (`max|Δ| = 4.8e-7`).
- Sin el parche, `GroupNormPruner` no reducía nada (45 grupos, 0 cambio). **El parche es obligatorio.**
- La poda funciona con Ultralytics 8.4.220 + Torch-Pruning 1.6.0, aunque el ejemplo oficial esté marcado como roto.

### 5.3 Cuantización INT8

```bash
.venv/bin/python scripts/quantize_onnx.py --model models/baseline/yolov8n.onnx \
  --out results/quant/yolov8n_int8.onnx --calib 200
```

Resultado:

| Modelo | Tamaño | Nodos | QDQ |
|---|---:|---:|---|
| YOLOv8n FP32 | 12.85 MB | 233 | — |
| YOLOv8n INT8 | **3.60 MB** | 606 | 123 QuantizeLinear, 250 DequantizeLinear |
| Podado 10 % FP32 | 10.35 MB | — | — |
| Podado 10 % INT8 | **2.97 MB** | 657 | 131 QuantizeLinear, 274 DequantizeLinear |

- Calibración: 200 imágenes de `dataset/billetes_det_v1/images/train`, letterbox 640, RGB, 0–1.
- `quant_pre_process` OK; QDQ S8S8, per-channel, solo Conv/Gemm/MatMul; resto en FP32.
- **Nota:** el modelo es COCO; la calibración con billetes no mide precisión, solo valida el pipeline y el tamaño/latencia.

### 5.4 Benchmark en la placa

```bash
ssh david@orange-server
cd ~/onnx-bench
./venv/bin/python bench_pi.py --model yolov8n.onnx --threads 8 --cpus 0-7 \
  --runs 100 --warmup 20
```

Resultados completos en `results/pi_bench/all_runs.csv` y `hardware.md` §12:

| Modelo | 8 hilos | 4 hilos (4–7) | Tamaño |
|---|---:|---:|---:|
| FP32 | 396.5 ms | 521.9 ms | 12.85 MB |
| Podado 10 % | 330.2 ms | 440.6 ms | 10.35 MB |
| INT8 | 229.0 ms | 272.6 ms | 3.60 MB |
| Podado+INT8 | 210.0 ms | 246.9 ms | 2.97 MB |

**Hecho [H]:** la cadena completa (entrenamiento → poda → ONNX → INT8 → ORT ARM64) está validada de punta a punta, con la salvedad de que el modelo es COCO y no el modelo de billetes.

---

## 6. Piloto de entrenamiento (validación del dataset/pipeline)

No es el entrenamiento principal; sirve para comprobar que el dataset derivado y Ultralytics funcionan y para medir el costo en CPU.

> Los archivos `pilot.yaml`, `pilot_train.txt` y `pilot_val.txt` eran un subconjunto temporal de 600/150 imágenes. Se retiraron del dataset en la limpieza previa al entrenamiento final; el piloto queda documentado en `runs/detect/experiments/pilot/` y `experiments/pilot/`. Para reproducirlo, generar de nuevo un subconjunto con el mismo criterio.

### 6.1 Smoke test

```bash
.venv/bin/yolo detect train model=models/pretrained/yolov8n.pt \
  data=dataset/billetes_det_v1/pilot.yaml imgsz=320 epochs=1 batch=8 \
  device=cpu workers=2 project=experiments/pilot name=smoke
```

- 600 train / 150 val, 1 época, 320 px: **30 s** de entrenamiento, 0 errores de labels, mAP50-95 0.116.
- `0 backgrounds, 0 corrupt` en train y val.

### 6.2 Piloto 640

```bash
.venv/bin/yolo detect train model=models/pretrained/yolov8n.pt \
  data=dataset/billetes_det_v1/pilot.yaml imgsz=640 epochs=2 batch=8 \
  device=cpu workers=2 project=experiments/pilot name=yolov8n_640_e2
```

| Métrica | Valor |
|---|---|
| Imágenes | 600 train / 150 val |
| Época | **2:06** (75 iteraciones, 1.7 s/it) |
| 2 épocas | 0.077 h ≈ 4.6 min (incluye validación) |
| mAP50-95 | 0.167 (época 1) → **0.283** (época 2) |
| mAP50 | 0.36 (época 2) |
| Inferencia en PC | 55.3 ms/imagen (Ultralytics completo) |

**Extrapolación [I]:** 9.833 imágenes de train a 640, batch 8, ~1.7 s/it → ~1.229 iteraciones/época → **~35 min/época**. 100 épocas ≈ 58 h en el PC. Esto confirma que el entrenamiento completo en CPU es caro y que hay que limitar épocas, usar un subconjunto o usar Kaggle GPU.

**Artefactos:** `runs/detect/experiments/pilot/smoke/`, `runs/detect/experiments/pilot/yolov8n_640_e2/` (pesos, curvas, resultados); copia de `results.csv`/`args.yaml` en `experiments/pilot/`. No se mezclan con la línea base.

---

## 7. Kaggle

### 7.1 Acceso

- Cuenta autenticada vía API: `juandavid03`, con `~/.kaggle/kaggle.json` (modo 600).
- La extensión de Brave (**browse MCP**) está conectada (`browse.status` → `connected`, perfil `brave-vivobook`); se usa para verificar el dataset y monitorear el kernel. La API oficial de Kaggle se usa para subir/descargar artefactos. La sesión es la misma cuenta.
- `kaggle config view` confirma `username: juandavid03`, `auth_method: ACCESS_TOKEN`.
- CLI: `kaggle` 2.2.5.

### 7.2 Prueba de recursos

Se publicó un notebook privado `juandavid03/gpu-probe-opencode` (`kaggle/gpu_probe/`) que solo imprime el entorno. Estado: **COMPLETE**. Resultado:

| Recurso | Valor |
|---|---|
| GPU | **2× Tesla T4**, 15.36 GB cada una, driver 580.178.04, CUDA 13.0 |
| CPU | 4 vCPU |
| RAM | 33.66 GB |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130, CUDA disponible |
| CUDA device | Tesla T4, sm_75, 15.64 GB |
| Paquetes | `onnx` 1.23.2, `cv2` 4.14.0, `numpy` 2.1.3, `pandas` 2.3.3, `psutil` 5.9.5 |
| Ultralytics | **no instalado** (se puede instalar con `pip install ultralytics`) |
| ONNX Runtime | no instalado |

**Uso previsto:** si el entrenamiento principal en CPU es inviable, se puede ejecutar en Kaggle con GPU T4. Hay que subir el dataset derivado como dataset privado (o montarlo desde el notebook) y fijar las mismas semillas/hiperparámetros. En esta prueba de recursos no se entrenó nada; el baseline se entrenó después (ver §7.4).

**Limitaciones:** cuota semanal de GPU, 12 h por sesión, 20 GB de disco, necesidad de instalar Ultralytics en el notebook. La GPU T4 no es comparable con la CPU ARM para latencia; solo se usa para entrenar.

### 7.3 Reproducir la prueba

```bash
export KAGGLE_CONFIG_DIR=~/.kaggle
kaggle kernels push -p kaggle/gpu_probe
kaggle kernels status juandavid03/gpu-probe-opencode
kaggle kernels output juandavid03/gpu-probe-opencode -p /tmp/kaggle-probe
```

### 7.4 Entrenamiento baseline (billetes)

**Dataset privado (payload):** `juandavid03/billetes-det-v1-payload` — un solo archivo `billetes_det_v1.zip.bin` (542.736.632 bytes) que contiene `data.yaml`, `images/` y `labels/`. La extensión `.bin` evita que Kaggle lo descomprima al montarlo; el kernel lo extrae secuencialmente a `/kaggle/working` (rápido). Existe además `juandavid03/billetes-det-v1`, con el árbol ya extraído, como referencia.

**Kernel privado:** `juandavid03/billetes-yolov8n-train`, tipo *script*, 1× Tesla T4, internet habilitado, payload adjunto.

```bash
# 1. Regenerar el zip del dataset (si se necesita una nueva versión)
cd dataset/billetes_det_v1
zip -q -r -1 ../../kaggle/dataset-payload/billetes_det_v1.zip.bin data.yaml images labels
cd ../..

# 2. Subir/actualizar el dataset
kaggle datasets create -p kaggle/dataset-payload -r skip          # primera vez
kaggle datasets version -p kaggle/dataset-payload -r skip -m "..."  # versiones siguientes

# 3. Lanzar el entrenamiento
kaggle kernels push -p kaggle/train_billetes
kaggle kernels status juandavid03/billetes-yolov8n-train

# 4. Descargar los artefactos
kaggle kernels output juandavid03/billetes-yolov8n-train -p /tmp/kaggle-out
```

El script `kaggle/train_billetes/train_billetes.py` instala Ultralytics 8.4.220, extrae el payload, entrena 50 épocas a 640 px, valida val/test, exporta ONNX (opset 17), copia pesos/métricas/figuras a `/kaggle/working/output` y borra la copia del dataset para que la salida del kernel sea pequeña.

**Incidente v1 (documentado).** El primer kernel copió `/kaggle/input/datasets` (541 MB, 23 min por 28k archivos pequeños en el mount FUSE) y terminó con `train: 0 images`; el dataset real estaba anidado en `/kaggle/input/datasets/juandavid03/billetes-det-v1`. La v2 usa el payload de un solo archivo y extracción secuencial.

**Resultado (kernel v2, COMPLETE):** 50 épocas, 58.2 min, 1× Tesla T4; mejor época 49. Val mAP50-95 **0.9240** / mAP50 0.9884; test mAP50-95 **0.9341** / mAP50 0.9949. Pesos y ONNX descargados a `models/baseline/`; métricas y curvas en `experiments/baseline/`. Ver `docs/modelo/ficha-baseline.md`.

---

## 8. Estructura del proyecto

```text
Proyecto Optimizacion/
├── resumen.md                     # contexto original (no se modifica)
├── plan.md                        # documento maestro
├── hardware.md                    # auditoría de la Orange Pi 4A
├── dataset/
│   └── billetes_det_v1/           # dataset derivado (imágenes, labels, yaml, manifest)
├── docs/
│   ├── 00-hallazgos.md            # correcciones al resumen
│   ├── dataset/auditoria-dataset.md
│   ├── modelo/seleccion-modelo.md
│   ├── modelo/ficha-baseline.md
│   ├── optimizacion/formulacion.md
│   ├── entorno/entorno.md
│   ├── entorno/requirements-freeze.txt
│   └── estado-tareas.md
├── scripts/                       # código propio
├── repos/Torch-Pruning/           # repo externo (commit fijado)
├── models/
│   ├── baseline/                  # billetes_yolov8n_best.pt + .onnx (entregable)
│   ├── pretrained/ pruned/ quantized/
├── experiments/
│   └── baseline/                  # métricas, curvas, log del modelo de billetes
├── results/
│   ├── dataset_audit/
│   ├── toolchain/
│   └── pi_bench/
├── evidence/
│   ├── hardware/                  # salidas crudas
│   └── figures/                   # figuras PNG
├── kaggle/
│   ├── gpu_probe/                 # notebook de verificación
│   ├── dataset-payload/           # payload de un archivo (dataset)
│   └── train_billetes/            # kernel de entrenamiento
├── dist/                          # paquete comprimido de entrega
├── runs/                          # salidas de Ultralytics (piloto)
└── odd/tasks/                     # logbook de ODD
```

---

## 9. Scripts del proyecto

| Script | Función |
|---|---|
| `scripts/analyze_dataset.py` | Auditoría del dataset original (integridad, duplicados, clases, áreas) |
| `scripts/build_dataset.py` | Construye el dataset de detección derivado con splits agrupados |
| `scripts/verify_dataset.py` | Verificación independiente del derivado (1:1, rangos, fugas) |
| `scripts/deep_check_dataset.py` | Chequeo estricto: decodifica cada imagen, cajas dentro de imagen, MD5 |
| `scripts/verify_baseline.py` | Valida el `.pt` en val/test, compara ONNX vs PyTorch y mide ORT CPU |
| `scripts/make_contact_sheets.py` | Hojas de contactos con cajas por clase |
| `scripts/make_figures.py` | Figuras de evidencia (latencia, clases, áreas, temperatura) |
| `scripts/validate_toolchain.py` | Export ONNX + ORT + poda básica (primera validación) |
| `scripts/test_pruning.py` | Poda estructurada con `C2f_v2` (cualquier `.pt`), forward, ONNX, ORT |
| `scripts/quantize_onnx.py` | PTQ INT8 QDQ con calibración del dataset |
| `scripts/bench_pi.py` | Benchmark en la Pi (latencia, RSS, temperatura, frecuencia) |
| `scripts/render_evidence_png.py` | Renders de terminal para evidencia (estructura, tabla, verificación) |

---

## 10. Reproducción desde cero

```bash
# 1. Entorno
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python \
  ultralytics torch-pruning onnx onnxruntime onnxsim \
  opencv-python-headless matplotlib pandas scikit-learn pyyaml psutil tqdm ml_dtypes

# 2. Dataset
python3 scripts/analyze_dataset.py
.venv/bin/python scripts/build_dataset.py
.venv/bin/python scripts/verify_dataset.py

# 3. Toolchain
.venv/bin/python scripts/validate_toolchain.py
.venv/bin/python scripts/test_pruning.py
.venv/bin/python scripts/quantize_onnx.py --model models/baseline/yolov8n.onnx \
  --out results/quant/yolov8n_int8.onnx --calib 200

# 4. Placa
scp models/baseline/yolov8n.onnx models/quantized/yolov8n_int8.onnx david@orange-server:~/onnx-bench/
ssh david@orange-server
cd ~/onnx-bench
./venv/bin/python bench_pi.py --model yolov8n.onnx --threads 8 --cpus 0-7 --runs 100
```

---

## 11. Limitaciones del entorno

1. **El PC no tiene GPU CUDA.** El entrenamiento es CPU-only; el piloto confirma ~35 min/época para 9.833 imágenes a 640. Kaggle T4 es la válvula de escape.
2. **Python 3.14 del sistema no es compatible** con el stack; hay que usar `.venv` 3.12. No se debe instalar Ultralytics globalmente.
3. **La Orange Pi no tiene Torch/Ultralytics**; solo ONNX Runtime. Cualquier conversión se hace en el PC.
4. **La microSD de la Pi es lenta**; los modelos se copian una vez y se mantienen en page cache. No usar `/tmp` (tmpfs) para benchmarks.
5. **La Pi alcanza 80–83 °C** sin ventilación; el benchmark sostenido no es reproducible sin control térmico.
6. **La extensión de Brave no estaba disponible**; Kaggle se usó por API. La sesión es la misma cuenta, pero no se verificó el estado visual del navegador.
7. **No se instaló el SDK de la NPU**; la NPU no forma parte del entorno de esta fase.
8. **El enlace Ethernet de la Pi es 100 Mb/s**; las copias grandes tardan más de lo esperado.

---

## 12. Evidencia

- `docs/entorno/requirements-freeze.txt`: freeze completo.
- `results/toolchain/pc_toolchain.json`: export ONNX + ORT.
- `results/toolchain/pruning_test.json`: poda 10 % + ONNX.
- `results/quant/*.json`: tamaño y nodos INT8.
- `results/pi_bench/all_runs.csv`: benchmark completo.
- `runs/detect/experiments/pilot/*`: piloto.
- `kaggle/gpu_probe/`: notebook y metadata.
- `evidence/hardware/*`: auditoría de la placa.
- `models/baseline/billetes_yolov8n_best.pt` + `.onnx`: modelo de billetes entrenado (50 épocas).
- `experiments/baseline/metrics.json`: mAP/P/R val/test del baseline.
- `experiments/baseline/local_verification.json`: verificación local + ONNX vs PyTorch + ORT.
- `experiments/baseline/train.log`: log completo del kernel de Kaggle.
- `results/dataset_audit/deep_check.json`: chequeo estricto del dataset (0 errores).
- `dist/billetes_yolov8n_baseline.zip`: paquete comprimido de entrega.
- `evidence/figures/kaggle_baseline_complete.png`: captura del kernel COMPLETE.
