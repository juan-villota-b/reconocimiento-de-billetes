# Validación

Todo lo de abajo se ejecutó en el PC de desarrollo (x86_64, 12 núcleos) con el
contenedor `billetes-lab:1.2.0`. La tabla de la placa es la de
`assets/model_card.json` y la corrida final del 2026-11-29.

## Pruebas automáticas

```bash
cd pagina-web
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
# 35 passed
```

| Archivo | Qué cubre |
|---|---|
| `tests/test_core.py` | Letterbox ancho/alto/cuadrado, EXIF, límites de decodificación, NMS, anclas |
| `tests/test_artifacts.py` | PNG/JPEG, dimensiones, histograma, matriz IoU, rejilla del tensor, feature grid |
| `tests/test_model_card.py` | Hashes congelados, shapes, orden de clases, filas del benchmark |
| `tests/test_api.py` | `/health`, `/api/meta`, NDJSON completo, artefacto, errores, páginas |
| `tests/test_parity.py` | Una imagen × FP32/INT8 contra `predict_pi.py` |

La prueba de API recorre las 12 etapas en orden, exige 2 detecciones y
`total_cop = 105000` en la muestra `dos-billetes`, y descarga `annotated.jpg`
desde la caché de la corrida.

## Paridad con el CLI

```bash
.venv/bin/python tools/parity_check.py --model fp32 --limit 20 --threads 4
.venv/bin/python tools/parity_check.py --model int8 --limit 20 --threads 4
```

Resultado: **20/20 en FP32 y 20/20 en INT8**. Criterio: misma cantidad de
detecciones, clase exacta, caja ±1 px y confianza ±1e-3. Se comparan clases
distintas por separado porque el NMS es por clase.

La paridad incluye el orden `clip → NMS` del CLI, el redondeo del letterbox y el
`artifacts.anchor_of` de las 8.400 anclas (o 3.024 a 384).

## Contenedor

| Comprobación | Resultado |
|---|---|
| Estado | `healthy` |
| Usuario | `uid=65532 gid=65532` |
| Rootfs | `Readonly=true`; `touch /app/nope` falla |
| Capabilities | todas eliminadas |
| `no-new-privileges` | activo |
| Memoria | `mem_limit=384m`, `memory.max=402653184` |
| CPU | `cpu.max=800000 100000` (8 CPU), `NanoCpus=8000000000` |
| Pids | 128 |
| Puerto | `127.0.0.1:8012 → 8012/tcp` |
| Cuerpo | 8 MB, 16 MP |
| Sesiones | FP32 + INT8 precargadas a 4 hilos (default; selector 1/2/4/8) |

Una corrida INT8 de `dos-billetes` dentro del contenedor:

| Métrica | Valor |
|---|---:|
| Inferencia | 93.9 ms |
| Total | 221.5 ms |
| Render | 32.5 ms |
| Detecciones | 2 |
| Total | 105.000 COP |
| CPU del proceso | 249.6 % (4 hilos) |
| RSS | 207.5 MB |
| cgroup | 174.3 / 402.7 MB |
| Cuota | 8 CPU, 8 visibles; default 4 hilos |

La inferencia INT8 es más lenta que FP32 **en este x86** (75 ms FP32 vs 94 ms
INT8). Es el comportamiento esperado y la página lo dice: en la A55 con
`asimddp`, INT8 gana 41 %. No se extrapola.

Otra corrida FP32 en el contenedor: 75.2 ms de inferencia, 209 ms totales,
236 % de CPU. Las cifras varían con la carga del PC; sirven para comprobar que
el pipeline y la telemetría funcionan, no como benchmark.

## Orange Pi 4A (despliegue real)

- Build arm64 nativo en la placa; contenedor `billetes-lab` **healthy**, único
  contenedor en ejecución. `tam-db`, `tam-rag` y `tam-labs` quedaron detenidos.
- Caddy (host, no contenedor) sirve `/billetes/` en
  `https://orange-server.tail3e4997.ts.net:8443/billetes/` (HTTPS),
  `http://orange-server.local/billetes/`, `http://192.168.0.240/billetes/` y
  `http://100.72.209.43/billetes/`.
- La ruta se aplicó con `caddy validate` + `systemctl restart caddy`: el
  Caddyfile tiene `admin off`, así que `systemctl reload` falla.
- Healthcheck: `200`; `/api/meta` con `default_model=int8_384`, `threads=4`,
  `cpu_limit=4`, `anatomy.available=true`.

**Corrida directa en la placa (2026-11-29), 4 hilos, muestra `dos-billetes`,
`features=0`:**

| Medida | FP32 640 | INT8 384 | INT8 640 |
|---|---:|---:|---:|
| Preproceso | 16,6 ms | 22,4 ms | 16,6 ms |
| Inferencia | 508–513 ms | 114–118 ms | 256–263 ms |
| Postproceso | 4,3 ms | 4,0–5,3 ms | 4,5–6,3 ms |
| **Camino del modelo** | **529–533 ms** | **141–145 ms** | **280–286 ms** |
| **Página completa** | **688–689 ms** | **236–245 ms** | **441–445 ms** |

La primera corrida de cada modelo paga la decodificación y la creación de la
sesión (hasta 1,2 s). Con `features=1` el INT8 384 tarda **539 ms** de página:
184 ms de sonda a 640 y 155 ms de render. El contrato de paridad se mantiene en
los tres modelos (20 imágenes, ±1 px, ±1e-3).

| Sistema en la placa | Valor |
|---|---:|
| CPU del proceso | 348 % (4 hilos, 1 núcleo = 100 %) |
| RSS / cgroup | 250 MB / 224 de 402.7 MB |
| Temperatura | 55.2 °C |
| Cuota | 8 CPU; default 4 hilos |
| Detecciones | 2; 105.000 COP |

El **camino del modelo** del 384 es 141–145 ms, dentro del objetivo de ≤450 ms
incluso con la sonda (325 ms). El render de las matrices es el costo de las
visuales y se puede apagar; la página sigue mostrando el resultado.

La página `/anatomia` cargó las 13 imágenes sin errores de consola. La captura
del resumen, las activaciones y el sistema están en `evidence/pi-*.jpg`.

## Navegador

- Página del pipeline a 1189 px: workbench de dos columnas, resumen, cascada,
  rail de 12 etapas y sistema. Sin errores de consola.
- A 969 px: el workbench se apila en una columna; las muestras siguen legibles
  con etiquetas cortas (`100.000`, `Dos billetes`, `Foto real`).
- **Anatomía** (`/anatomia`): 16 filtros, matriz 16×27, cabeza 6×80, FP32/INT8/error,
  histogramas, escalas y 4 grids de activación. Sin errores de consola.
- Capturas en `evidence/`: `workbench-pc.jpg`, `stage-tensor.jpg`,
  `stage-inference.jpg`, `stage-nms.jpg`, `stage-system.jpg`,
  `modelo-top.jpg`, `modelo-bench.jpg`, `modelo-int8.jpg`.
- La CSP no bloquea nada: no hay scripts ni estilos inline; las fuentes son
  locales; las imágenes son del mismo origen o `blob:` para la vista previa.

**No probado visualmente a 390 px.** El CSS define el corte de 980 px (una
columna) y el de 720 px (controles en una columna, medidores en dos, grillas en
una). Queda para la revisión en el celular al migrar.

## Pendiente

- Revisar la vista de 390 px en un teléfono real; el CSS tiene cortes en 980 y
  720 px, pero no se capturó a ese ancho.
- Cámara en vivo: fuera de alcance por `getUserMedia` sobre HTTP.
- Evaluar mAP del INT8 y de los candidatos podados; no es parte de esta página.

## Reproducir

```bash
# PC, código fuente
cd pagina-web
make install
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
make parity

# PC, contenedor
docker compose up -d --build
curl -s http://127.0.0.1:8012/health | jq
curl -s -X POST 'http://127.0.0.1:8012/api/analyze?sample=dos-billetes&model=int8&threads=4' \
  | jq -s 'map(select(.event=="done"))[0].data'
```
