# Billetes · laboratorio de modelos

Página web que sirve el detector YOLOv8n de seis denominaciones de billetes
colombianos y muestra, paso a paso, todo lo que ocurre entre la foto y las cajas:
decodificación, letterbox, tensor, sesión de ONNX Runtime, inferencia, candidatos,
NMS, proyección, resultado y consumo de la placa.

El estilo visual es el de **TAM Labs** (papel cálido, tinta, IBM Plex, un solo
acento), pero el servidor es propio y el modelo corre en la CPU de la Orange Pi.
No hay un segundo clasificador, no se reentrena nada y no se escribe la imagen a
disco.

![Workbench en el PC](evidence/workbench-pc.jpg)

> **Estado:** desplegada en la **Orange Pi 4A**:
> `https://orange-server.tail3e4997.ts.net:8443/billetes/` (HTTPS, Tailscale Funnel),
> `http://orange-server.local/billetes/` (LAN) o
> `http://100.72.209.43/billetes/` (Tailscale HTTP). Solo `billetes-lab` está
> corriendo; los contenedores TAM quedaron detenidos y Caddy sigue siendo un
> servicio del host.

## Qué muestra

- **12 etapas instrumentadas** con lo que entra, lo que sale y el tiempo de cada una.
- **Tres modelos**: FP32 640 (referencia), INT8 640 (comparación) e **INT8 384**
  (el desplegado; test mAP50-95 **0.9313**, −0.0028). El pipeline entero se adapta
  a la resolución del modelo elegido.
- **Tensor exacto**: `[1, 3, 640, 640]` o `[1, 3, 384, 384]` float32, RGB, `/255.0`,
  NCHW, 4.915.200 B o 1.769.472 B.
- **Salida exacta**: `[1, 10, 8.400]` o `[1, 10, 3.024]`; 4 coordenadas
  `cx, cy, w, h` en píxeles del lienzo y 6 sigmoides independientes. El ONNX ya
  incluye DFL y `dist2bbox`.
- **Matrices de color**: tira de calor 10×anclas, tres grillas (80/40/20 a 640,
  48/24/12 a 384), matriz de IoU de NMS, histograma de confianza y canales R/G/B.
- **Sistema**: CPU del proceso, RSS y pico, `memory.current`/`memory.max` del
  contenedor, hilos, cuota, temperatura y frecuencia. Cada medición declara el
  dispositivo que la produjo.
- **Anatomía** (`/anatomia`): 16 filtros 3×3×3, matriz de pesos 16×27, cabeza de
  clases 6×80, FP32 vs INT8 y mapas de activación de una muestra.
- **Sonda de activaciones** en el pipeline (opcional, casilla): 4 etapas de las
  primeras capas para la imagen subida, con su propio tiempo.
- **Página `/modelo`**: tres variantes con mAP val/test medidos, arquitectura,
  benchmark real de la placa (4 y 8 hilos), cuantización QDQ, límites y hashes.
- **NDJSON en vivo**: las etapas aparecen a medida que el servidor las completa; el
  resumen separa el costo del modelo del costo de renderizar las imágenes.

![Pipeline con el INT8 384 en el PC](evidence/pc-pipeline-384.jpg)
![Ficha con las tres variantes](evidence/pc-modelo-384.jpg)

## Inicio rápido en el PC

```bash
cd pagina-web
make install          # uv venv (Python 3.12) + dependencias
make run              # http://127.0.0.1:8012
```

En otra terminal:

```bash
cd pagina-web
make test             # 35 pruebas, incluida la paridad con scripts/predict_pi.py
make parity           # 20 imágenes FP32 + INT8 + INT8 384 contra el CLI
```

> En el PC de desarrollo, ROS registra plugins de pytest incompatibles. El
> `Makefile` usa `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`; si se ejecuta pytest a mano,
> exportar esa variable.

## Contenedor

```bash
cd pagina-web
docker compose up -d --build
docker compose ps
curl -s http://127.0.0.1:8012/health | jq
```

El contenedor es único: `python:3.12-slim-bookworm`, usuario `65532`, rootfs de
solo lectura, sin capabilities, `no-new-privileges`, 384 MB de RAM, 8 CPU, 128
pids, puerto `127.0.0.1:8012`, healthcheck cada 30 s. La imagen pesa ~470 MB en x86_64 (la base de Python y ONNX Runtime dominan;
16 MB son modelos). En arm64 puede variar.

## API

| Método | Ruta | Qué hace |
|---|---|---|
| `GET` | `/` | Página del pipeline |
| `GET` | `/anatomia` | Filtros, matrices de pesos, INT8 y activaciones |
| `GET` | `/modelo` | Ficha, métricas y benchmarks |
| `GET` | `/health` | Estado, dispositivo, modelos cargados |
| `GET` | `/api/meta` | Registro del modelo, clases, muestras, límites |
| `GET` | `/api/system` | Telemetría instantánea |
| `POST` | `/api/analyze` | Cuerpo crudo de la imagen; respuesta NDJSON |
| `GET` | `/api/samples/{archivo}` | Muestra del split test |
| `GET` | `/api/run/{id}/{artefacto}` | PNG/JPEG de una corrida (caché en memoria) |

Parámetros de `/api/analyze`: `model=fp32|int8|int8_384`, `threads=1..cuota`,
`conf=0.01..0.99`, `iou=0.05..0.95`, `features=1|0`, `sample=<id>` (si se usa una muestra, el
cuerpo puede ir vacío). El cuerpo se limita a 8 MB y 16 MP; no hay multipart ni
archivos temporales.

Cada línea del stream es un objeto JSON:

```json
{"event":"hello","data":{"run_id":"...","model":"int8","threads":4,...}}
{"event":"stage","id":"inference","ms":93.9,"render_ms":3.9,"data":{...}}
{"event":"stage","id":"result","ms":0.01,"render_ms":4.1,"data":{...}}
{"event":"done","data":{"total_ms":221.5,"model_ms":...,"render_ms":32.5,...}}
```

Un error de decodificación llega como `{"event":"error","stage":"decode","status":415,...}`
con HTTP 200, porque el stream ya empezó. Los errores de tamaño o de parámetros
sí devuelven 4xx antes de abrir el stream.

## Estructura

```text
pagina-web/
├── app/
│   ├── main.py          rutas, NDJSON, caché de corridas, seguridad
│   ├── static/anatomia/ filtros, matrices, INT8, activaciones y JSON
│   ├── pipeline.py      decode → letterbox → ORT → NMS → proyección
│   ├── models.py        registro de sesiones ORT, hashes, LRU
│   ├── artifacts.py     JPEG para fotos, PNG paleta para matrices
│   ├── system.py        /proc + cgroup v2 + thermal + cpufreq
│   ├── config.py        variables de entorno
│   └── static/          HTML, CSS, JS vanilla, fuentes Plex
├── assets/
│   ├── models/          FP32 (12.78 MB), INT8 (3.58 MB) y probe (1.4 MB)
│   ├── samples/         6 denominaciones + escena doble + foto real
│   ├── fonts/           IBM Plex Mono para las etiquetas dibujadas
│   └── model_card.json  fuente única de métricas, hashes y benchmarks
├── tests/               núcleo, artefactos, API, tarjeta, paridad
├── tools/               muestras, tarjeta, paridad, corrida por CLI
├── docs/                arquitectura, pipeline, validación, despliegue, decisiones
├── evidence/            capturas del PC y de la Orange Pi
├── Dockerfile · compose.yaml · compose.pi.yaml · Makefile
└── README.md
```

## Decisiones que importan

- **Python 3.12 + Starlette + ONNX Runtime**, no Go/Rust: los 220–266 ms están
  dentro de los kernels C++ de ORT; la capa web aporta <15 ms. Python trae ORT ya
  validado en la placa y NumPy/Pillow para las matrices. No hay torch ni
  ultralytics en runtime.
- **Un solo contenedor** y **un solo worker de inferencia**: el modelo y la web
  comparten memoria; las peticiones se serializan para no arrastrar a la placa.
- **NDJSON con cola**: aunque el navegador corte la conexión, el trabajo termina
  y libera el turno; no queda un semáforo tomado.
- **JPEG para fotos y mapas de activación; PNG de paleta para matrices
  pequeñas**: medido en la placa, un PNG RGB de 640×640 cuesta 157 ms y el JPEG
  11 ms; WebP es inviable (308–526 ms). Las activaciones se pasaron a JPEG para
  bajar el render de ~98 a ~73 ms.
- **4 hilos por defecto, cuota de 8 CPU**: a 384 el modelo tarda ~115–118 ms a
  4 hilos; 8 hilos da 104–199 ms, inestable, así que el selector ofrece 1/2/4/8
  pero el valor por defecto es 4.
- **La sonda de activaciones es aparte de la detección**: repite las primeras
  capas para mostrar los mapas; no dibuja cajas ni cambia el resultado. Es
  opcional con una casilla y su tiempo se muestra separado. A 384 la sonda sigue
  corriendo a 640 y lo declara.
- **La resolución es la palanca, no la precisión mixta**: 640 → 384 reduce el
  tensor de 4,9 a 1,77 MB y la latencia de 511 a 117 ms a 4 hilos. Cuesta
  −0.0028 de mAP test; el frente NSGA-II de latencia/tamaño colapsa a all-INT8
  porque cualquier bloque FP32 cuesta más.
- **INT8 con mAP medido**: val 0.9271, test 0.9313. La clase 100.000 cae 0.0215;
  el resto queda dentro de ±0.01. El INT8 640 (val 0.918) se conserva solo como
  comparación y no se evaluó en test.
- **Pre/post sin copias**: `draft()` de JPEG para decodificar a 1/2, 1/4 o 1/8;
  EXIF y `convert` solo cuando hacen falta; tensor NCHW escrito en un buffer con
  `np.divide(..., out=view)`; `io_binding` con salida reutilizada; cajas, NMS y
  proyección solo sobre las anclas que pasan el umbral.

## Límites conocidos

- Un billete que ocupa ~6 % del área (foto de 1600×1200) puede confundirse: el
  20.000 se predijo como 5.000 (0.78). Un recorte de 630×320 sube a 20.000 (0.92).
  El modelo está entrenado con close-ups; la solución es acercar/recortar, no
  reentrenar.
- No verifica autenticidad, no lee números de serie y no cuenta billetes
  superpuestos más allá de lo que el NMS separa.
- La cámara en vivo por HTTP no es contexto seguro: el navegador bloquea
  `getUserMedia` fuera de `localhost` o HTTPS. La página usa archivos y
  portapapeles.
- El tiempo en el PC no se extrapola a la placa. La tabla de referencia es la de
  la Orange Pi 4A (`/modelo#placa`).
- En la placa, el camino del modelo es 330–417 ms a 4 hilos, pero la página
  completa con la sonda y el render queda en 703–844 ms. La casilla de
  activaciones se puede apagar; el render de las matrices sigue existiendo.

## Despliegue

Desplegada en la **Orange Pi 4A**. El procedimiento completo está en
[`docs/despliegue.md`](docs/despliegue.md): rsync, build arm64 nativo,
`compose.pi.yaml`, ruta Caddy `/billetes/*` y validación. Caddy tiene
`admin off`, así que se aplica con `systemctl restart caddy` (no `reload`).

| Medida en la placa (INT8 384, 4 hilos) | Valor |
|---|---:|
| Inferencia | 114–118 ms |
| Preproceso (decode + letterbox + tensor) | 22 ms |
| Postproceso (candidatos + NMS + proyección) | 4–5 ms |
| Camino del modelo | 141–145 ms |
| Sonda de activaciones (4 etapas, a 640) | 184 ms |
| Render de artefactos | 78–79 ms |
| Página completa sin sonda | 236–245 ms |
| Página completa con sonda | 539 ms |
| RSS / cgroup | 250 MB / 224 de 403 MB |
| Temperatura | 55 °C |
| CPU del proceso | ~348 % (4 hilos) |

Para comparar, el FP32 640 en la misma corrida: 16,7 ms de preproceso,
508–513 ms de inferencia, 529–533 ms de camino del modelo y 688–689 ms de
página. El INT8 384 baja el camino del modelo **3,7×** y la página **2,9×**.

![Pipeline con el INT8 384 en la Orange Pi](evidence/pi-384-page.jpg)

Solo `billetes-lab` está corriendo; `tam-db`, `tam-rag` y `tam-labs` quedaron
detenidos. El puerto 80 sigue siendo Caddy, un servicio del host, no un
contenedor.

![Resumen medido en la Orange Pi](evidence/pi-summary.jpg)

## Créditos

- Base visual adaptada de **TAM Labs** (`tam-labs`), del mismo autor.
- IBM Plex Sans/Mono, SIL Open Font License.
- Modelo: YOLOv8n (Ultralytics) entrenado en Kaggle; ficha en
  `../docs/modelo/ficha-baseline.md`.
