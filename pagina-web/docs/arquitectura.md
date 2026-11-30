# Arquitectura

## Vista de una petición

```
navegador (PC o celular)
   │  POST /billetes/api/analyze?model=int8&threads=4
   │  cuerpo crudo: bytes de la imagen (sin multipart)
   ▼
Caddy :80 (host de la Orange Pi)
   │  handle_path /billetes/*  →  quita el prefijo
   ▼
127.0.0.1:8012  →  contenedor billetes-lab
   │
   ├─ Starlette: valida parámetros y lee el cuerpo con tope de 8 MB
   ├─ RunCache: crea un id y reserva la entrada de artefactos
   ├─ ThreadPoolExecutor(max_workers=1): ejecuta el pipeline completo
   │     decode → letterbox → ORNXRuntime → umbral/argmax → NMS → proyección
   │     → annotated.jpg, raw.png, grids.png, iou.png, channels.jpg
   │     (opcional: probe FP32 truncado → features-*.jpg)
   ├─ queue.Queue: el hilo de trabajo publica eventos; el hilo HTTP los lee
   └─ StreamingResponse application/x-ndjson: una línea por evento
   ▼
navegador: pinta cada etapa y descarga los artefactos en paralelo
```

En el PC no hay Caddy: el navegador habla directo con `127.0.0.1:8012`.

## Componentes

| Archivo | Responsabilidad |
|---|---|
| `app/main.py` | Rutas, NDJSON, caché de corridas, cabeceras de seguridad, límites |
| `app/pipeline.py` | Decodificación, letterbox, inferencia, umbral, NMS y proyección |
| `app/models.py` | Registro de modelos, verificación de hashes, sesiones ORT y LRU |
| `app/artifacts.py` | Render de JPEG/PNG de paleta y matrices |
| `app/system.py` | CPU, RSS, cgroup v2, temperatura, frecuencia y carga |
| `app/config.py` | Configuración por variables de entorno |
| `app/static/` | Páginas, CSS, JS vanilla, fuentes Plex y anatomía estática |

## Por qué un solo contenedor

El modelo y la web comparten el mismo proceso y la misma memoria: no hay un salto
HTTP entre “frontend” e “inferencia”. El contenedor tiene el modelo, el runtime y
los assets; no necesita red saliente, ni base de datos, ni volumen de escritura.
Es el mismo patrón operativo de `tam-labs` (no-root, rootfs read-only, límites,
healthcheck), adaptado a un runtime de ML.

## Sesiones ONNX Runtime

- Tres modelos congelados: `fp32` (12.78 MB, 640), `int8` (3.58 MB, 640) e
  `int8_384` (3.48 MB, 384, el desplegado).
- Al arrancar se verifican los SHA-256 de los tres; si no coinciden, el proceso no
  levanta. También se valida que la entrada sea cuadrada `[1,3,S,S]` y que la
  salida tenga `84·(S/64)²` anclas: `[1,10,8400]` a 640 y `[1,10,3024]` a 384.
- Se precargan las dos que caben en 384 MB: `fp32` e `int8_384`. En la placa
  cuestan 107 ms y 497 ms de creación, más 525 y 118 ms de calentamiento. El
  `int8` 640 se crea al pedirlo y desaloja la sesión menos usada.
- La caché es un LRU de 2 sesiones: si se pide otro número de hilos, se crea una
  nueva y se desaloja la menos usada. La página lo muestra como etapa `session`.
- Cada sesión usa `io_binding` con un buffer de salida reutilizado: el tensor de
  entrada se envuelve sin copia y ORT escribe la salida en el mismo array.
- **Sonda de activaciones:** un ONNX truncado (FP32, 1.4 MB) con cuatro salidas
  de las primeras capas (`model.0`, `model.2`, `model.4`, `model.6`). Tiene su
  propia sesión, fuera del LRU, y solo se ejecuta si `features=1`. No participa
  en la detección; su tiempo se reporta aparte (`probe_ms`). Corre siempre a 640:
  si el modelo elegido es el 384, la sonda hace su propio letterbox y lo declara.
- `intra_op_num_threads` se limita a la cuota del contenedor
  (`/sys/fs/cgroup/cpu.max`), no al número de CPUs visibles. En la placa la cuota
  es 4; por eso la UI ofrece 1, 2 y 4.

## Por qué una cola y un worker

La primera versión usaba un semáforo dentro del generador HTTP. Si el navegador
cortaba la conexión a mitad del stream, el generador se abandonaba y el semáforo
quedaba tomado. La versión actual separa el trabajo del transporte:

1. El endpoint adquiere un turno no bloqueante; si está ocupado devuelve 429.
2. Encola el trabajo en un `ThreadPoolExecutor(max_workers=1)`.
3. El hilo de trabajo recorre el pipeline y publica eventos en una `queue.Queue`
   sin límite.
4. El generador HTTP lee la cola. Si el cliente se va, el hilo de trabajo termina,
   publica `None`, libera el turno y deja los artefactos en la caché.

Así una desconexión no bloquea la siguiente petición y los artefactos siguen
disponibles para una recarga.

## Caché de corridas

- IDs de `secrets.token_urlsafe(9)`, validados con `^[A-Za-z0-9_-]{8,32}$`.
- Artefactos permitidos: `^[a-z0-9_-]{1,40}\.(png|jpg)$`.
- Máximo 6 corridas y TTL de 300 s; se poda al crear una nueva.
- Todo vive en memoria; no hay escrituras a disco. El contenedor puede tener el
  rootfs de solo lectura.

## Integración con TAM en la placa

Caddy es el único proceso que escucha en la LAN. La ruta nueva se agrega al
bloque existente:

```caddyfile
redir /billetes /billetes/ 308
handle_path /billetes/* {
    reverse_proxy 127.0.0.1:8012
}
```

`handle_path` quita `/billetes`; la app ve `/`, `/api/...` y `/static/...`. Todas
las URLs de la página son relativas (`static/app.css`, `api/meta`), así que
funcionan igual en `http://127.0.0.1:8012/` y en
`http://orange-server/billetes/`. Las páginas son `/`, `/anatomia` y `/modelo`. No se abre ningún puerto nuevo en `ufw`: el
contenedor publica solo en `127.0.0.1:8012`.

## Medición

Cada evento `stage` trae dos tiempos:

- `ms`: costo de cómputo de la etapa (sin render).
- `render_ms`: costo de codificar su artefacto (JPEG/PNG).

El evento `done` agrega:

- `preprocess_ms = decode + letterbox + tensor`
- `inference_ms = session.run`
- `postprocess_ms = candidates + nms + project + result`
- `model_ms = preprocess + inference + postprocess`
- `render_ms = suma de todos los render`
- `total_ms = pared completa`
- `overhead_ms = total - etapas - render`

La CPU sale de `/proc/self/stat` (utime + stime) y se expresa con
“1 núcleo = 100 %”; en la placa, 4 hilos pueden dar ~300–400 %. La memoria sale
de `/proc/self/status` y de `memory.current`/`memory.max` del cgroup v2. La
temperatura y la frecuencia se leen de dos montajes read-only de sysfs; si no
están, la app muestra `—` y sigue funcionando.

## Seguridad

- Usuario `65532:65532`, sin capabilities, `no-new-privileges`, 128 pids.
- Rootfs read-only; `/tmp` es un tmpfs.
- Límites: 384 MB, 8 CPU, cuerpo de 8 MB, 16 MP, timeout de cola de 10 s;
  4 hilos de inferencia por defecto (selector 1/2/4/8).
- Sin multipart, sin archivos temporales y sin llamadas salientes.
- CSP `default-src 'self'`, sin scripts ni estilos inline; `img-src` permite
  `data:` y `blob:` para la vista previa local.
- Solo se sirven muestras conocidas y artefactos de la caché; los IDs y nombres
  se validan con expresiones regulares.

## Archivos que no son parte del runtime

`tests/`, `tools/` y `docs/` quedan fuera de la imagen por `.dockerignore`. El
`model_card.json` sí entra: la página no hardcodea métricas ni hashes.
