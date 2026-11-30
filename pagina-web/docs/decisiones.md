# Decisiones de arquitectura

## ADR-01 · Python + Starlette + ONNX Runtime, no Go ni Rust

**Contexto.** La página debía correr en la Orange Pi y medir el modelo real, no
una simulación. El cuello de botella son los kernels de ORT: 266 ms INT8 y 511 ms
FP32 a 4 hilos en la placa.

**Decisión.** Python 3.12, Starlette, Uvicorn con un worker, ONNX Runtime 1.32,
NumPy y Pillow. Sin torch, sin ultralytics, sin Node.

**Por qué.** La capa web aporta <15 ms sobre 266 ms (<6 %). Go o Rust ahorrarían
una fracción de eso y costarían cgo/FFI, cross-compile y escribir a mano el
letterbox y las matrices. Python ya tenía ORT 1.32 validado en la placa y
NumPy/Pillow resuelven las visualizaciones en pocas líneas.

**Consecuencia.** Imagen de ~470 MB en x86_64 en vez de los 10 MB de
`tam-labs`, pero sin el runtime de ML no hay modelo. El contenedor sigue el mismo patrón operativo:
no-root, read-only, límites y healthcheck.

## ADR-02 · Un solo contenedor

**Contexto.** Se podía separar “web” e “inferencia” en dos contenedores.

**Decisión.** Un proceso: Starlette y ORT comparten memoria.

**Por qué.** Un salto HTTP extra agrega latencia y complejidad sin aislar nada
útil; el modelo y la web tienen el mismo ciclo de vida. Una sola unidad para
`docker compose`, healthcheck y rollback.

## ADR-03 · Cuerpo crudo, sin multipart

**Contexto.** El navegador puede subir con `multipart/form-data`.

**Decisión.** `POST` con los bytes de la imagen como cuerpo y parámetros en la
query.

**Por qué.** Elimina `python-multipart`, el parser y los archivos temporales; el
tope de 8 MB se aplica leyendo el stream. El contenedor puede tener el rootfs
read-only y no necesita `/tmp` para la subida.

## ADR-04 · JPEG para fotos, PNG de paleta para matrices

**Contexto.** Medido en la Orange Pi:

| Formato | 640×640 | 800×240 | 10×8.400 |
|---|---:|---:|---:|
| PNG RGB | 157 ms | 74 ms | 31 ms |
| JPEG q85 | 11.5 ms | — | — |
| PNG paleta | 38 ms | 16.7 ms | 7.1 ms |
| WebP q90 | 308 ms | — | — |
| WebP lossless | 526 ms | — | — |

**Decisión.** JPEG q88–92 para la imagen anotada, el letterbox y los canales;
PNG de 8 bits con paleta para las matrices; nunca PNG RGB grande ni WebP.

**Por qué.** El render es parte del tiempo percibido. Un PNG RGB de la foto
duplicaría la latencia del modelo en la placa.

**Consecuencia.** Los textos de las matrices se dibujan en HTML, no dentro del
PNG: sale más rápido, se ve nítido y es accesible.

## ADR-05 · NDJSON con cola y un worker

**Contexto.** La primera versión usaba un semáforo dentro del generador HTTP. Un
corte del navegador dejaba el turno tomado y la siguiente petición recibía 429.

**Decisión.** El endpoint encola el trabajo en un `ThreadPoolExecutor(1)`; el
hilo publica eventos en una `queue.Queue`; el generador HTTP solo transporta.

**Por qué.** El trabajo termina aunque el cliente se vaya, libera el turno y deja
los artefactos en la caché. Una desconexión no bloquea la placa.

**Consecuencia.** Una petición a la vez. Es deliberado: dos inferencias
concurrentes en 4 núcleos empeoran la latencia y la temperatura.

## ADR-06 · 4 hilos por defecto y cuota de 8 CPU

**Contexto.** En la placa, INT8 a 8 hilos: 220 ms de mediana, p99 455 ms, 75 °C.
A 4 hilos: 266 ms, p99 271 ms, 66 °C. En B2 384: 4 hilos ~115–118 ms;
8 hilos 104–199 ms, con alta varianza.

**Decisión.** Cuota de 8 CPU, `ORT_THREADS=4` por defecto, selector 1/2/4/8.

**Por qué.** La cuota de 8 permite experimentar, pero 4 hilos es más estable;
8 hilos no mejora de forma consistente la inferencia y sube la temperatura.

**Consecuencia.** La tabla de 8 hilos queda como referencia en `/modelo`; no se
ofrece en la UI porque la cuota no lo permite.

## ADR-07 · Sin cámara en vivo

**Contexto.** `getUserMedia` requiere un contexto seguro (HTTPS o `localhost`).
La página se sirve por HTTP en la LAN.

**Decisión.** Drag & drop, selector de archivo y portapapeles. Nada de cámara.

**Por qué.** Prometer video que el navegador va a bloquear es peor que no
tenerlo. La explicación de “cajas en tiempo real” queda en la ficha y en el
presupuesto de tiempos (220–266 ms por inferencia → 3.8–4.5 FPS de modelo).

**Consecuencia.** Una fase opcional podría añadir cámara solo en `localhost` o
detrás de HTTPS, o capturar en el servidor desde `/dev/video0` con permisos.

## ADR-08 · INT8 384 desplegado, con mAP medido

**Contexto.** El INT8 640 se calibró con 100 imágenes y no se evaluó en test. El
proyecto de optimización B2 produjo un INT8 384 con calibración de 300 imágenes,
validación y test.

**Decisión.** La página sirve el **FP32 640** (referencia) y el **INT8 384**
(desplegado); el **INT8 640** queda como tercera opción. Publica val 0.9271 y test
0.9313 para el 384, y val 0.918 para el 640. El 640 no se evalúa en test porque
no es el modelo final.

**Por qué.** Un número medido no se extrapola: se mide. El 100.000 cae 0.0215 en
test; el resto queda dentro de ±0.01. La página declara ese límite.

## ADR-09 · Carpeta `pagina-web`, no `pagina web`

**Contexto.** El pedido decía “una carpeta aparte llamada pagina web”.

**Decisión.** `pagina-web/`.

**Por qué.** El espacio rompe `make`, `docker build`, `rsync` y las rutas en
scripts. El título visible sigue siendo “Billetes · laboratorio de modelos”.

## ADR-10 · `model_card.json` como fuente única

**Contexto.** Métricas, hashes, tamaños y benchmarks aparecen en varias páginas.

**Decisión.** Un JSON generado por `tools/build_model_card.py` desde
`metrics_corrected.json`, `billetes_summary.json` y los ONNX. La app lo lee al
arrancar y verifica los SHA-256.

**Por qué.** Evita que la web y la ficha del modelo se desincronicen. Si un
modelo cambia sin actualizar la tarjeta, el servidor no levanta.

**Consecuencia.** Cambiar un modelo exige regenerar la tarjeta y reconstruir la
imagen; es el precio de que los números sean auditables.

## ADR-11 · Copy de UI en español neutro

**Contexto.** La página de TAM usa voseo (“Escribí un dígito”).

**Decisión.** Español neutro/profesional en la interfaz; identificadores y
comentarios de código en inglés.

**Por qué.** El proyecto es académico y colombiano; el voseo es un rasgo de la
persona del asistente, no del artefacto. La UI no debe sonar a chat.

## ADR-12 · Sonda de activaciones separada de la detección

**Contexto.** La página tenía que explicar los pesos, los filtros y lo que ve la
red, no solo las cajas. La tentación era meter las activaciones en la misma
pasada del detector.

**Decisión.** Dos piezas separadas:

1. **Anatomía estática** (`/anatomia`): galería de los 16 filtros 3×3×3, matriz
   16×27, cabeza de clases 6×80, INT8 vs FP32, error, histogramas y escalas. Se
   genera offline con `tools/build_anatomy.py`; el runtime no importa `onnx`.
2. **Sonda opcional** en el pipeline: un ONNX truncado (FP32, 1.4 MB) con las
   salidas de `model.0`, `model.2`, `model.4` y `model.6`. Se ejecuta solo si
   `features=1`; su tiempo va en `probe_ms`, fuera de `model_ms`. Los mapas se
   codifican en JPEG q88.

**Por qué.** En la placa la sonda cuesta 163–167 ms y el render de los cuatro
mapas ~73 ms. Si se mezclaran con la inferencia, el camino del modelo (330–417
ms) parecería más lento de lo que es. La casilla permite apagar la sonda y ver
la latencia de detección. La sonda no decide nada: no tiene cabeza, NMS ni cajas.

**Consecuencia.** La página completa con visuales tarda 703–844 ms en la placa;
el camino del modelo queda en 330–417 ms. El INT8 de la sonda no se usó porque
el subgrafo QDQ extraído resultó ~9× más lento que el FP32 en el PC (99 ms vs
11 ms): la fusión de ORT del modelo completo no se reproduce en un truncado.
