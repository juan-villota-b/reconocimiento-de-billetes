# Pipeline, fórmulas y contrato de datos

El camino numérico es el mismo de `scripts/predict_pi.py`. Cualquier cambio debe
mantener la prueba de paridad: clases exactas, cajas ±1 px y confianza ±1e-3.

## 1. Recepción

- Cuerpo HTTP crudo, sin multipart. Tope: 8 MB.
- Tipo detectado por magic bytes: JPEG, PNG, WebP, GIF, BMP, TIFF.
- Se calcula SHA-256 para trazabilidad.
- No se escribe nada en disco.

## 2. Decodificación

- Pillow abre el archivo y aplica la orientación EXIF solo si no es 1: no se
  copia la imagen cuando no hace falta.
- Para JPEG se llama `Image.draft()` con el lado del modelo antes de cargar
  píxeles. libjpeg decodifica a 1/2, 1/4 o 1/8 cuando el resultado sigue
  cubriendo el lado pedido. Medido en la placa con `foto-real.jpg` (1600×1200,
  el 1/2 es el único válido): 50,8 → 41,1 ms. Para una foto de 12 MP el salto es
  1/4.
- Si hay alfa, se compone sobre blanco.
- Se convierte a RGB solo si el modo no es RGB.
- Límite: 16 MP; imágenes menores de 16×16 se rechazan.
- El resultado es un mapa `W × H × 3` de 8 bits.

## 3. Letterbox

Con \(W,H\) originales y lado \(S\) del modelo (640 o 384):

$$
s = \min\left(\frac{S}{W}, \frac{S}{H}\right),\qquad
W' = \operatorname{round}(W s),\qquad
H' = \operatorname{round}(H s)
$$

$$
p_x = \left\lfloor \frac{S-W'}{2} \right\rfloor,\qquad
p_y = \left\lfloor \frac{S-H'}{2} \right\rfloor
$$

- Redimensionado bilineal a \(W' \times H'\), el mismo filtro que el CLI.
- Tensor \(3 \times S \times S\) relleno con `114/255`; los píxeles se dividen en
  su lugar y se copian a la vista `[py:py+H', px:px+W']`. Sin lienzo PIL, sin
  copia transpuesta intermedia.
- Medido en la placa, fuente 640×640: 12,5 ms (antes 16,2 ms); fuente
  1600×1200 a 640: 57,2 ms (antes 61,7 ms).
- El billete nunca se deforma: solo se agrega margen.
- `predict_pi.py` usa exactamente el mismo redondeo, el mismo `//` para el
  padding y el mismo bilineal: la paridad sigue en ±1 px.

Ejemplo de la foto real (1600×1200): \(s=0.4\), contenido 640×480, padding
\(p_x=0\), \(p_y=80\).

## 4. Tensor de entrada

- \(x = \text{lienzo} / 255.0\), sin resta de media ni desviación.
- Orden RGB → NCHW: `[1, 3, 640, 640]`.
- `float32`, contiguo en memoria.
- Bytes: \(1 \cdot 3 \cdot 640 \cdot 640 \cdot 4 = 4\,915\,200\) (4.7 MB).
- La UI muestra una rejilla 12×12 de valores reales centrada en el contenido, con
  selector R/G/B, además de mínimo, máximo, media y σ por canal.

## 4b. Sonda de activaciones (opcional)

Antes de la detección, si `features=1` (casilla de la UI), se ejecuta un ONNX
truncado de las primeras capas, extraído del FP32 con `onnx.utils.extract_model`.
No es una segunda detección: no tiene cabeza, NMS ni cajas.

- Entrada: el mismo tensor `[1,3,640,640]`.
- Salidas: `16×320×320`, `32×160×160`, `64×80×80`, `128×40×40`.
- Se muestran 8 canales por etapa, cada mapa estirado a su propio rango
  (viridis). El PNG/JPEG resultante es solo para mirar; no entra en la decisión.
- Coste medido en la placa: **163–167 ms**; el render de los cuatro mapas,
  ~73 ms. El total se reporta como `probe_ms` y no se suma a `model_ms`.
- `features=0` desactiva la sonda; la detección y el resto de las etapas no
  cambian.

La página `/anatomia` muestra la versión estática: filtros, matriz de pesos,
cabeza de clases, INT8 vs FP32 y los mapas de una muestra.

## 5. Sesión ONNX Runtime

- Modelo `fp32` o `int8`, con `intra_op_num_threads` limitado por la cuota.
- `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, `CPUExecutionProvider`.
- Si la sesión no estaba en la caché, se crea y se calienta con un tensor gris.
- La etapa informa creación, calentamiento, corridas previas y mediana histórica.

## 6. Inferencia

Entrada `[1,3,640,640]`; salida `[1,10,8400]`:

- Filas 0–3: `cx, cy, w, h` en **píxeles del lienzo 640**.
- Filas 4–9: una sigmoide independiente por denominación.
- Bytes de salida: \(1 \cdot 10 \cdot 8400 \cdot 4 = 336\,000\) (328.1 kB).

**El grafo ya hizo la decodificación de la cabeza**: DFL, `dist2bbox` y
multiplicación por el stride están dentro del ONNX exportado. En Python no se
replican anchors ni distancias; sería un error afirmar lo contrario. La etapa
`candidates` solo hace umbral, `argmax` y conversión a esquinas.

Las anclas se reparten en tres bloques cuyo total es \(84g^2\), con \(g\) el
lado de la grilla de stride 32: 8.400 a 640 y 3.024 a 384.

| Bloque | 640 (índices) | 384 (índices) | Grilla 640 / 384 | Stride |
|---|---|---|---|---|
| Fino | 0–6.399 | 0–2.303 | 80×80 / 48×48 | 8 |
| Medio | 6.400–7.999 | 2.304–2.879 | 40×40 / 24×24 | 16 |
| Grueso | 8.000–8.399 | 2.880–3.023 | 20×20 / 12×12 | 32 |

El centro de la celda \((i,j)\) es \(((j+0.5)s, (i+0.5)s)\). El ancla no es el
centro de la caja: es el punto de referencia de la celda que produjo la
predicción.

## 7. Candidatos y clase

Para cada ancla \(i\):

$$
k_i = \arg\max_{k=0..5} y_{4+k,i},\qquad
p_i = \max_{k=0..5} y_{4+k,i}
$$

Se conserva si \(p_i \ge \tau\) (confianza). No hay softmax: las seis sigmoides
son independientes y no suman 1. Tampoco hay un segundo clasificador; la clase es
el argmax de la misma fila.

Si hay más de 3.000 candidatos (umbral muy bajo), se conservan los 3.000 de mayor
confianza y se marca `truncated`.

## 8. NMS

Por clase, greedy y descendente:

$$
\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

Se conserva una caja si su IoU con todas las ya conservadas de la misma clase es
\(\le\) umbral. Clases distintas no compiten. El orden y el recorte son
exactamente los de `predict_pi.py`:

1. Convertir `cx,cy,w,h` a `x1,y1,x2,y2`.
2. Proyectar al tamaño original.
3. Recortar a \([0,W]\) y \([0,H]\).
4. NMS por clase sobre las cajas ya proyectadas.
5. Ordenar por confianza descendente.

El paso 3 antes del 4 importa: recortar cambia áreas e IoU en cajas que se salen
de la imagen.

## 9. Proyección

$$
x' = \frac{x - p_x}{s},\qquad y' = \frac{y - p_y}{s}
$$

y recorte a \([0,W]\), \([0,H]\). La UI muestra la fórmula, la escala, el padding
y hasta tres ejemplos “caja en 640 → caja en la imagen”.

## 10. Resultado

- Imagen anotada a un lado máximo de 1280 px (JPEG q88).
- Cajas con el color de la clase, etiqueta y confianza.
- Conteo por denominación y suma en COP con el mapa `value_cop` de la tarjeta.
- Si no hay detecciones, se explica el caso y se sugiere bajar el umbral o
  recortar; no se inventa un resultado.
- Confianza < 0.50 se marca como lectura frágil.

## 11. Sistema

- CPU del proceso: `/proc/self/stat` (utime + stime) en ticks, delta sobre el
  tiempo de pared. “1 núcleo = 100 %”; 4 hilos pueden superar 100 %.
- RSS y pico: `/proc/self/status` (`VmRSS`, `VmHWM`).
- Contenedor: `/sys/fs/cgroup/memory.current`, `memory.max`, `cpu.max`,
  `cpu.stat`.
- Temperatura y frecuencia: montajes read-only de sysfs en la placa; si faltan,
  `—`.
- Carga y uptime: `/proc/loadavg`, `/proc/uptime`.

## Artefactos

| Nombre | Formato | Tamaño típico | Para qué |
|---|---|---|---|
| `letterbox.jpg` | JPEG q92 | 50–65 kB | Ver el relleno y la escala |
| `channels.jpg` | JPEG q90 | 25 kB | Canales R/G/B del tensor |
| `features-*.jpg` | JPEG q88 | 20–40 kB | 4 etapas de activaciones (sonda) |
| `raw.png` | PNG paleta | 2 kB | Tira 10×anclas de la salida (8.400 o 3.024) |
| `grids.png` | PNG paleta | 2–3 kB | Grillas 80/40/20 o 48/24/12 con detecciones |
| `iou.png` | PNG paleta | 2–5 kB | Matriz de IoU del NMS |
| `annotated.jpg` | JPEG q88 | 60–140 kB | Resultado final |

Medido en la placa: PNG RGB 640×640 = 157 ms, JPEG = 11 ms, WebP = 308–526 ms.
Por eso las matrices son PNG de 8 bits con paleta y las fotos son JPEG.

## Tiempos

| Medida | Qué incluye |
|---|---|
| `preprocess_ms` | decode + letterbox + tensor |
| `inference_ms` | solo la pasada de ORT (`run_with_iobinding`) |
| `postprocess_ms` | candidatos + NMS + proyección + conteo |
| `model_ms` | pre + inferencia + post |
| `render_ms` | codificación de los artefactos |
| `total_ms` | pared completa desde la recepción |
| `probe_ms` | sonda de activaciones (no es detección) |
| `overhead_ms` | total − etapas − render |

En la placa con el INT8 384 a 4 hilos: pre 22 ms, inferencia 114–118 ms, post
4–5 ms; el camino del modelo queda en 141–145 ms y la página sin sonda en
236–245 ms. En el FP32 640: pre 16,6 ms, inferencia 508–513 ms, post 4,3 ms.

`fps_model = 1000 / model_ms` y `fps_total = 1000 / total_ms`. El resumen muestra
ambos; no se mezcla el render con la latencia del modelo.
