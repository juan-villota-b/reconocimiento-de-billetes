# Reconocimiento de billetes colombianos

Detección, clasificación y conteo de **seis denominaciones de billetes colombianos** (100.000, 50.000, 20.000, 10.000, 5.000 y 2.000 COP) para personas con baja visión, desplegado en la **CPU ARM de una Orange Pi 4A**.

El trabajo no es una app comercial: es el estudio del **costo real de inferencia** y de cómo reducirlo sin salir de un presupuesto de precisión.

- **Repositorio:** <https://github.com/juan-villota-b/reconocimiento-de-billetes>
- **Demo web:** <http://orange-server.local/billetes/> (LAN) · <http://100.72.209.43/billetes/> (Tailscale)
- **Demo HTTPS (funnel):** `https://orange-server.tail3e4997.ts.net:8443/billetes/` — ruta `/billetes` del Tailscale Funnel; ver [`docs/entorno/entorno.md`](docs/entorno/entorno.md)
- **Diapositivas:** [`slides/billetes-optimizacion/slides.pdf`](slides/billetes-optimizacion/slides.pdf)
- **Documentación:** [`docs/README.md`](docs/README.md)

---

## Resultado principal

**YOLOv8n → 384×384 → INT8 QDQ**, sin poda y sin reentrenamiento.

| Métrica | Baseline FP32 640 | INT8 640 | **INT8 384** |
|---|---:|---:|---:|
| mAP test 50–95 | 0.9341 | — | **0.9313** |
| Latencia Pi 8 hilos | 376.3 ms | 220.4 ms | **100–112 ms** |
| Tamaño | 12.78 MB | 3.58 MB | **3.48 MB** |
| RSS modelo | 127.8 MB | 133.8 MB | **94.1 MB** |
| Demo end-to-end | — | — | **127 ms / 5.93 FPS** |

- **−73 % de latencia**, **−72.8 % de tamaño**, **−26.4 % de RAM** y **−0.0028 de mAP test** frente al baseline.
- La resolución explica la mayor parte de la latencia; INT8 explica el tamaño.
- No es el óptimo global: es un camino medido y reproducible. Ver [`docs/optimizacion/b2-cuantizacion-mixta.md`](docs/optimizacion/b2-cuantizacion-mixta.md).

---

## Estructura del repositorio

```text
.
├── README.md                 # este documento
├── .gitignore                # datos, entornos, pesos intermedios y archivos de agentes
├── docs/                     # documentación e índices
├── scripts/                  # dataset, baseline, poda, B2, evaluación y despliegue
├── models/
│   ├── baseline/             # YOLOv8n de billetes (.pt y .onnx)
│   └── optimized/            # modelo final INT8 384
├── results/                  # benchmarks, métricas y evidencias crudas
├── experiments/              # entrenamiento, poda y B2 (JSON/CSV; pesos ignorados)
├── dist/                     # paquetes de entrega
├── evidence/                 # figuras y capturas
├── hardware.md               # auditoría de la Orange Pi 4A
├── plan.md                   # plan de trabajo
├── resumen.md                # resumen del proyecto
├── pagina-web/               # laboratorio web (Starlette + Caddy + Docker)
└── slides/                   # deck Slidev y PDF
```

El detalle está en [`docs/README.md`](docs/README.md) y [`scripts/README.md`](scripts/README.md).

---

## Inicio rápido

```bash
# Entorno local
python3 -m venv .venv
source .venv/bin/activate
pip install -r docs/entorno/requirements-freeze.txt

# Dataset: el original debe estar en la raíz
python scripts/analyze_dataset.py
python scripts/build_dataset.py
python scripts/verify_dataset.py
```

El dataset completo **no se versiona**: las imágenes y los labels se reconstruyen desde el export original de Roboflow. La configuración, las estadísticas y las reglas están en [`docs/dataset/README.md`](docs/dataset/README.md).

### Modelos

```bash
# Baseline
models/baseline/billetes_yolov8n_best.pt
models/baseline/billetes_yolov8n.onnx

# Modelo final
models/optimized/billetes_yolov8n_int8_384.onnx
```

### Evaluación y benchmarks

```bash
python scripts/b2_eval_map.py --model models/optimized/billetes_yolov8n_int8_384.onnx \
  --imgsz 384 --split test --out results/b2/int8_384_test.json

python scripts/b2_bench_pc.py --model models/optimized/billetes_yolov8n_int8_384.onnx \
  --out results/b2/bench_pc/int8_384.json --threads 8 --runs 100

# En la Orange Pi
python scripts/b2_bench_pi.py --model models/optimized/billetes_yolov8n_int8_384.onnx \
  --out results/b2/bench_pi/int8_384.json --threads 8 --runs 100
```

### Demo

```bash
python scripts/predict_pi.py --model models/optimized/billetes_yolov8n_int8_384.onnx \
  --image foto.jpg --imgsz 384 --conf 0.5 --out pred.jpg

python scripts/b2_demo_pi.py --model models/optimized/billetes_yolov8n_int8_384.onnx \
  --source video.mp4 --imgsz 384 --conf 0.5 --out demo.mp4
```

### Web

```bash
cd pagina-web
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8012
```

En la Orange Pi se despliega con Docker y Caddy; ver [`pagina-web/README.md`](pagina-web/README.md) y [`pagina-web/docs/despliegue.md`](pagina-web/docs/despliegue.md).

### Diapositivas

```bash
export PATH="$HOME/.local/share/pnpm/bin:$HOME/.local/share/node26/bin:$PATH"
cd slides/billetes-optimizacion
pnpm install
pnpm dev      # http://localhost:3030
pnpm export   # slides.pdf
```

---

## Método en una frase

**Medir el baseline → perfilar → formular el compromiso → buscar con proxy → materializar → medir mAP/latencia/tamaño/RAM → decidir con una regla lexicográfica.**

- **Búsqueda:** 9 bits de precisión por bloque × 5 resoluciones; 512 políticas; NSGA-II y enumeración exhaustiva sobre un proxy; 10 políticas medidas con mAP; 5 en la Pi; 1 test final.
- **Cuantización:** PTQ QDQ, 300 imágenes de train, per-channel, pesos simétricos y activaciones asimétricas; 63/64 convoluciones en INT8; DFL en FP32.
- **Poda:** se intentó con Torch-Pruning/DepGraph y se descartó porque el harness no fue confiable (control 0.9240 vs 0.0024/0.6411).
- **Descartados:** INT4/INT2 (sin Conv general en ORT CPU), FP16 (no acelera en CPU), QAT/destilación/NAS (entrenamiento), NPU (sin toolchain).

---

## Limitaciones

- La clase 100.000 es la más afectada: −0.0215 de mAP.
- El dataset es mayoritariamente un billete por imagen; falta validación con varios billetes y cámara.
- La demo es un video sintético desde una imagen; la cámara V4L2 queda pendiente.
- La Pi no tiene ventilador; el p95 es ruidoso.
- Δ = 0.01 es un criterio de ingeniería; falta bootstrap formal.
- No es el óptimo global: poda + fine-tuning, QAT, INT4/INT2 con kernels propios, destilación, NAS, NPU y otras arquitecturas quedaron fuera.

---

## Documentación y evidencia

- [`docs/README.md`](docs/README.md) — índice completo.
- [`docs/modelo/ficha-baseline.md`](docs/modelo/ficha-baseline.md) — ficha del modelo base.
- [`docs/optimizacion/b2-cuantizacion-mixta.md`](docs/optimizacion/b2-cuantizacion-mixta.md) — método y resultados B2.
- [`docs/dataset/README.md`](docs/dataset/README.md) — dataset y splits.
- [`hardware.md`](hardware.md) — Orange Pi 4A, CPU, RAM, térmica y benchmarks.
- [`results/`](results) — benchmarks y métricas.
- [`slides/billetes-optimizacion/`](slides/billetes-optimizacion) — deck y guion.

## Licencia y uso

El dataset original pertenece a sus autores y se distribuye bajo la licencia indicada en el export de Roboflow. El código de este repositorio se comparte para reproducibilidad académica. Ultralytics/YOLOv8 tiene licencia AGPL-3.0; revisar antes de un uso comercial.
