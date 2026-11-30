# B2 — Cuantización mixta y resolución con NSGA-II

**Fecha:** 2026-11-29
**Ruta elegida:** B2 (sin poda, sin reentrenamiento)
**Objetivo:** bajar latencia y RAM en la Orange Pi 4A manteniendo el mAP dentro de Δ ≈ 0.01.
**Entregable:** `models/optimized/billetes_yolov8n_int8_384.onnx` (3.48 MB, SHA-256 `18aab131…`); paquete `dist/billetes_yolov8n_int8_384.zip`.

## 1. Qué se optimizó

Dos ejes, ambos PTQ (los pesos no se tocan):

1. **Precisión por bloque:** cada bloque del backbone/neck/head se queda en INT8 (1) o FP32 (0).
2. **Resolución de entrada:** 320, 384, 416, 512 y 640.

El espacio de precisión es de 9 bits (512 políticas). El de resolución añade 5 valores. La búsqueda multiobjetivo se hace sobre un proxy barato; las políticas finales se materializan y se miden con mAP real en validación.

## 2. Por qué no tiene que ver con la poda

La poda **quita canales** y cambia la arquitectura; la cuantización **conserva todos los pesos** y cambia el formato numérico. B2 usa el ONNX del baseline directamente, sin `C2f_v2`, sin DepGraph y sin channel slicing. Por eso el fallo del harness de poda no afecta a B2.

## 3. Bloques

| Bloque | Contenido | Conv | Params | MACs | Fracción MACs |
|---|---|---:|---:|---:|---:|
| B1_stem | model.0–1 | 2 | 0.005 M | 0.162 G | 3.8 % |
| B2_p2 | model.2–4 | 11 | 0.075 M | 0.616 G | 14.3 % |
| B3_p3 | model.5–8 | 12 | 1.026 M | 0.734 G | 17.0 % |
| B4_sppf | model.9 | 2 | 0.164 M | 0.066 G | 1.5 % |
| B5_neck_td | model.10–15 | 8 | 0.185 M | 0.472 G | 10.9 % |
| B6_neck_p4 | model.16–18 | 5 | 0.160 M | 0.256 G | 5.9 % |
| B7_neck_p5 | model.19–21 | 5 | 0.640 M | 0.256 G | 5.9 % |
| B8_box | model.22.cv2 | 9 | 0.382 M | 0.757 G | 17.5 % |
| B9_cls | model.22.cv3 | 9 | 0.497 M | 1.004 G | 23.2 % |
| B10_dfl | model.22.dfl | 1 | ~0 | 0.001 G | 0.0 % |

`B10_dfl` se deja siempre en FP32 por ser numéricamente sensible.

## 4. NSGA-II

- **Variables:** 9 bits (B1–B9), 1 = INT8, 0 = FP32.
- **Objetivos:** latencia y tamaño.
- **Restricción:** mAP ≥ baseline − Δ, evaluada después con validación real.
- **Proxy:** latencia lineal por MACs de bloque; tamaño lineal por parámetros.
- **Validación:** se enumeran las 512 políticas en el proxy y se corre NSGA-II (población 40, 30 generaciones, seed 42) para comparar el frente.

**Resultado del proxy:** el frente colapsa a **all-INT8**. Cualquier bloque en FP32 aumenta latencia y tamaño, y el proxy no incluye precisión. Es un resultado esperado y se reporta como tal: NSGA-II sirve para generar y ordenar políticas, pero la decisión final necesita mAP medida.

Para que el frente tenga sentido, se midieron 7 políticas representativas en validación (all-INT8, all-FP32, head FP32, class FP32, box FP32, B3 FP32, B7 FP32). Con esos puntos se construye el frente 3D real (latencia, tamaño, mAP).

## 5. Resultados en PC (8 hilos, 100 runs, batch 1)

| Política | Res | val mAP50-95 | 5.000 | 2.000 | PC mediana | PC p95 | RSS pico | Tamaño |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| int8_320 | 320 | 0.915 | 0.894 | 0.916 | 24.76 ms | 25.51 ms | 88.3 MB | 3.46 MB |
| **int8_384** | 384 | **0.927** | 0.916 | 0.936 | 30.14 ms | 34.19 ms | 96.3 MB | 3.48 MB |
| **int8_416** | 416 | **0.929** | 0.917 | 0.944 | 28.89 ms | 40.60 ms | 100.5 MB | 3.49 MB |
| int8_512 | 512 | 0.929 | 0.917 | 0.962 | 39.81 ms | 50.58 ms | 114.8 MB | 3.53 MB |
| fp32_384 | 384 | 0.929 | 0.9245 | 0.940 | 13.65 ms | 14.15 ms | 104.8 MB | 12.67 MB |
| **head_fp32** | 384 | **0.9309** | 0.9217 | 0.9407 | 20.31 ms | — | 99.5 MB | 6.06 MB |
| cls_fp32 | 384 | 0.9283 | 0.9185 | 0.9394 | 22.66 ms | — | 99.4 MB | 4.95 MB |
| box_fp32 | 384 | 0.9282 | 0.9179 | 0.9368 | 22.99 ms | — | 98.5 MB | 4.60 MB |
| b3_fp32 | 384 | 0.9273 | 0.9155 | 0.9397 | 21.80 ms | — | 100.1 MB | 6.51 MB |
| b7_fp32 | 384 | 0.9268 | 0.9165 | 0.9357 | 23.04 ms | — | 100.7 MB | 5.38 MB |

**Lectura importante:** en el PC, el INT8 es **más lento** que el FP32 (Q/DQ overhead en x86). En la Pi pasa lo contrario: hay `sdot`/`udot`. Por eso el ranking de PC **no** se usa para elegir el modelo de la Pi; se usa para medir y para el frente de B2.

## 6. Resultados en la Orange Pi (8 hilos)

La Pi se reinició a las 01:04 (posible despliegue del agente de la web); después de verificar que `billetes-lab` estaba healthy y sin archivos nuevos, se repitieron las 5 políticas principales en dos rondas con 45 s de enfriamiento, sin detener el contenedor.

| Modelo | Ronda 1 | Ronda 2 | p95 medio | RSS | Tamaño | mAP val |
|---|---:|---:|---:|---:|---:|---:|
| int8_320 | 87.68 ms | 76.54 ms | 87.24 ms | 85.7 MB | 3.46 MB | 0.915 |
| **int8_384** | **100.32 ms** | **112.03 ms** | 152.86 ms | **94.1 MB** | **3.48 MB** | **0.927** |
| int8_416 | 188.81 ms | 116.25 ms | 186.88 ms | 97.9 MB | 3.49 MB | 0.929 |
| qoperator_416 | 105.20 ms | 116.50 ms | 212.14 ms | 98.8 MB | 3.39 MB | 0.9279 |
| head_fp32_384 | 127.80 ms | 127.69 ms | 133.20 ms | 99.4 MB | 6.06 MB | 0.9309 |

La mediana de `int8_384` queda en **100–112 ms**; `head_fp32_384` es el más estable (127.7 ms), pero 27 % más lento. Las p95 de los INT8 son ruidosas porque el contenedor de la web sigue atendiendo peticiones; la mediana es la métrica robusta.

### Test final de `int8_384` (una sola vez)

| Clase | FP32 640 test | int8_384 test | Δ |
|---|---:|---:|---:|
| **global** | **0.9341** | **0.9313** | **−0.0028** |
| 100.000 | 0.9047 | 0.8832 | −0.0215 |
| 5.000 | 0.9272 | 0.9231 | −0.0041 |
| 50.000 | 0.9785 | 0.9819 | +0.0034 |
| 10.000 | 0.9476 | 0.9556 | +0.0080 |
| 2.000 | 0.8936 | 0.8953 | +0.0017 |
| 20.000 | 0.9528 | 0.9484 | −0.0044 |

El Δ global se cumple con margen. La única clase que se aleja es 100.000 (−0.0215), todavía dentro de la restricción por clase de −0.05.

### Demo en tiempo real

Video de 8 s generado desde una imagen de validación de 50.000, procesado frame a frame en la Pi:

- **120 frames**, 20.24 s, **5.93 FPS end-to-end**.
- Preprocesamiento 21.84 ms, **inferencia 103.66 ms**, postproceso 1.61 ms, **end-to-end 127.05 ms**.
- RSS pico 150.9 MB (incluye OpenCV/PIL/video).
- 106 detecciones en 120 frames; caja 50.000 con 0.869 de confianza.
- Evidencia: `results/pi_bench/b2_demo/demo_output.mp4`, `results/pi_bench/b2_demo/demo_metrics.json`, `evidence/figures/b2_demo_frame_0040.jpg`.

### Integración en la página web (2026-11-29)

`pagina-web/` 1.2.0 sirve **dos modelos** en el mismo contenedor: el FP32 640 sin optimizar y el `int8_384`; el INT8 640 queda como tercera opción de comparación. El selector cambia la resolución de todo el pipeline: letterbox, tensor `[1,3,384,384]`, anclas 8.400 → 3.024 y grillas 80/40/20 → 48/24/12. En la placa el modelo por defecto es el 384.

Optimizaciones del camino caliente medidas en la placa (4 hilos, `dos-billetes`):

| Etapa | Antes | Después |
|---|---:|---:|
| Preproceso FP32 640 | 27,6–28,0 ms | 16,6 ms |
| Preproceso INT8 384 | 25,6 ms | 22,4 ms |
| Postproceso | 5,1–7,8 ms | 4,0–5,3 ms |
| Inferencia INT8 384 | — | 114–118 ms |
| Camino del modelo 384 | — | 141–145 ms |
| Página completa 384 | — | 236–245 ms |

El preproceso usa `Image.draft()` en JPEG (decodifica a 1/2, 1/4 o 1/8), evita las copias de EXIF y `convert` cuando no hacen falta, arma el tensor NCHW en un solo buffer con la división en su lugar y construye el lienzo de las visuales solo al renderizar. La inferencia usa `io_binding` con el buffer de salida reutilizado; el postproceso decodifica cajas y proyecta solo las anclas que pasan el umbral. La paridad con `predict_pi.py` se mantiene en los tres modelos (±1 px, ±1e-3).

Con una foto real de 1600×1200 el preproceso del 384 es 56–59 ms (decode 39–41 con draft 1/2, letterbox 17) frente a 105–109 ms del FP32 640. Los tres modelos quedan congelados por SHA-256 en la tarjeta y el servidor no arranca si cambian.

## 7. Decisión final

**Modelo elegido: `billetes_yolov8n_int8_384.onnx`.**

| Métrica | Baseline FP32 640 | INT8 640 | **INT8 384** |
|---|---:|---:|---:|
| mAP test 50-95 | 0.9341 | — | **0.9313** |
| Latencia Pi (8 hilos) | 376.3 ms | 220.4 ms | **~100–112 ms** |
| Tamaño | 12.78 MB | 3.58 MB | **3.48 MB** |
| RSS modelo | 127.8 MB | 133.8 MB | **94.1 MB** |
| Demo end-to-end | — | — | **127 ms / 5.9 FPS** |

Ganancias: **−73 % de latencia** frente al FP32 640, **−2.2×** frente al INT8 640, **−73 % de tamaño** y **−26 % de RAM** frente al FP32. La caída de mAP test es **−0.0028**.

Alternativas descartadas por prioridad de latencia/RAM:

- **int8_320:** 77–88 ms, 85.7 MB, pero mAP 0.915 y 5.000 = 0.894.
- **qoperator_416:** 105–116 ms, 3.39 MB, mAP 0.9279, pero 5.000 = 0.911.
- **head_fp32_384:** mAP 0.9309, 127.7 ms, 6.06 MB; mejor precisión, pero 27 % más lento y 74 % más grande.
- **fp32_384:** 143 ms, 12.67 MB; dominado por `head_fp32`.

**No se reentrenó.** Todo es PTQ: los pesos del baseline no cambiaron; solo se exportó a 384, se calibró con 300 imágenes de train y se cuantificó.

## 8. Reproducción

```bash
# Exportar a la resolución elegida
yolo export model=billetes_yolov8n_best.pt format=onnx imgsz=384 opset=17 simplify=True dynamic=False

# Cuantizar (QDQ, 300 imágenes de train)
python - <<'EOF'
import sys, glob
sys.path.insert(0, "scripts")
from b2_common import quantize_policy
files = sorted(glob.glob("dataset/billetes_det_v1/images/train/*.jpg"))
info = quantize_policy(
    "experiments/opt/b2/res384/billetes_yolov8n_best.onnx",
    "experiments/opt/b2/res384/billetes_yolov8n_int8_384.onnx",
    [1] * 9, files, calib_n=300, size=384,
)
print(info)
EOF

# Búsqueda NSGA-II + frente proxy
python scripts/b2_search.py

# Medir mAP
python scripts/b2_eval_map.py --model ... --imgsz 384 --out ...

# Medir PC
python scripts/b2_bench_pc.py --model ... --out ... --threads 8 --runs 100

# Medir Pi (sin detener servicios)
python b2_bench_pi.py --model ... --out ... --threads 8 --runs 100
```

## 9. Limitaciones

- PTQ no reentrena; si un candidato no cumple Δ, la salida sería QAT o aceptar FP32.
- La Pi no tiene ventilador; la temperatura y el throttling afectan p95.
- El contenedor `billetes-lab` de la página web sigue corriendo; las mediciones se hicieron con `nice` y sin detenerlo.
- El test se evalúa una sola vez con el modelo final.
