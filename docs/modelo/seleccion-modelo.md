# Selección del modelo YOLO

**Fecha:** 2026-11-28.
**Decisión:** **YOLOv8n** como línea base de entrenamiento, poda y despliegue; **YOLOv8s** solo como referencia de precisión en PC; **YOLO11n/YOLO26n** como alternativas si se necesita más precisión o menor latencia y se acepta soporte comunitario de poda.
**Evidencia propia:** `results/pi_bench/`, `results/toolchain/`, `hardware.md` §12.
**Fuentes:** documentación oficial de Ultralytics, Torch-Pruning, papers y repositorios citados al final.

> Este documento corrige la propuesta inicial del `resumen.md` (YOLOv8s como candidato principal). La corrección se basa en la medición real de la Orange Pi 4A, no en una preferencia. Ver §7.

---

## 1. Requisitos del problema

| Requisito | Valor |
|---|---|
| Tarea | Detección de 6 denominaciones de billetes colombianos + conteo |
| Entrada | 640×640, RGB, un billete por imagen (211 imágenes con 2–3) |
| Salida | Caja + clase; NMS externo; conteo por frame |
| Hardware objetivo | Orange Pi 4A, CPU ARM Cortex-A55, 3.76 GiB RAM, microSD, sin GPU utilizable |
| Runtime | ONNX Runtime 1.32.0, CPU EP, batch 1 |
| Restricción de entrenamiento | PC CPU-only (i5-13420H), **un entrenamiento principal + como máximo un fine-tuning** |
| Contribución | Poda estructurada de canales + PTQ INT8, medida en hardware real |
| Demo | Video a baja cadencia; no se exige 30 FPS |

**Criterio de selección:** maximizar el margen para la poda (arquitectura podable, toolchain estable) y mantener una latencia de demo aceptable (≥2 FPS de modelo), sin sacrificar una precisión razonable en un dataset de 6 clases y objetos grandes.

---

## 2. Candidatos y datos oficiales

Cifras de Ultralytics (COCO, 640×640) salvo que se indique. “GFLOPs” es la convención de Ultralytics; no se usa para predecir latencia.

| Modelo | Params (M) | GFLOPs | mAP50-95 COCO | Licencia | Export ONNX | Ejemplo oficial Torch-Pruning |
|---|---:|---:|---:|---|---|---|
| **YOLOv8n** | **3.2** | **8.7** | **37.3** | AGPL-3.0 | Sí | **Sí** (requiere adaptación) |
| YOLOv8s | 11.2 | 28.6 | 44.9 | AGPL-3.0 | Sí | Sí (requiere adaptación) |
| YOLO11n | 2.6 | 6.5 | 39.5 | AGPL-3.0 | Sí | No oficial |
| YOLO11s | 9.4 | 21.6 | 47.0 | AGPL-3.0 | Sí | No oficial |
| YOLO12n | 2.6 | 7.5 | 40.6 | AGPL-3.0 | Sí | No (MemoryError reportado) |
| YOLOv10n | 2.3 | 6.7 | 38.5 | AGPL-3.0 | Sí | No oficial |
| YOLOv9t | 2.0 | 7.7 | 38.3 | GPL-3.0 | Sí | No oficial |
| YOLO26n | 2.4 | 5.5 | 40.9 (40.1 e2e) | AGPL-3.0 | Sí | No oficial (fork) |
| NanoDet-Plus-m-416 | 1.17 | 1.52 | 30.4 | Apache-2.0 | Sí | No |
| PP-PicoDet-S-416 | 1.18 | 1.65 | 32.5 | Apache-2.0 | Sí (Paddle2ONNX) | No |
| YOLOX-Nano-416 | 0.91 | 1.08 | 25.8 | Apache-2.0 | Sí | No |

**Lectura:**

- YOLO11n domina a YOLOv8n en papel (−19 % params, −25 % GFLOPs, +2.2 mAP). YOLO26n es aún más eficiente (−37 % GFLOPs, +3.6 mAP).
- Pero **la poda es la contribución del proyecto**, y el único ejemplo oficial de Torch-Pruning es YOLOv8. YOLO11/YOLO26 dependen de forks comunitarios o de adaptaciones no validadas.
- YOLO12n tiene atención y no publica latencia CPU; no es apto para CPU-only.
- Las alternativas ligeras (NanoDet/PicoDet/YOLOX) tienen 6–11 mAP menos que YOLOv8n y no tienen soporte de poda; cambiar de ecosistema no se justifica.

---

## 3. Arquitectura de YOLOv8 y podabilidad

### 3.1 Bloques

- **Backbone:** `Conv` (Conv2d + BN + SiLU), bloques `C2f` (CSP con 2 convoluciones y `n` bottlenecks), `SPPF` (max-pool en cascada).
- **Neck:** PAN-FPN con `Upsample`, `Concat` y `C2f`.
- **Head:** `Detect` desacoplado, anchor-free. Para 6 clases y `reg_max=16`, la salida es `(1, 4·16+6, 8400) = (1, 70, 8400)`; no hay objectness. El DFL (Distribution Focal Loss) tiene una convolución 16→1 y un softmax sobre 16 bins.
- **Postprocesamiento:** decodificación de cajas + NMS. Se hace fuera del grafo para que la comparación entre runtimes sea justa.

### 3.2 Qué se puede podar y qué no

| Parte | Podable | Razón |
|---|---|---|
| Primer `Conv` (3→16) | **No** | 3 canales de entrada; muy sensible y pequeño |
| `C2f` del backbone | Sí, con cuidado | Canales acoplados por `chunk`/`split` y `Concat` |
| `SPPF` | Sí, con cuidado | MaxPool y concat |
| Neck (`C2f`, `Concat`) | Sí, conservador | La poda de una rama cambia la entrada de la siguiente |
| `Detect` (cv2/cv3, DFL) | **No en la fase 1** | Salida fija; DFL sensible |
| Última `C2f` antes de Detect | Conservar ≥50 % | Sensible a la localización |

### 3.3 El problema de `C2f` y la solución `C2f_v2`

`C2f.forward` usa `torch.chunk(2, 1)` sobre la salida de `cv1`. DepGraph no puede atribuir los canales de un `chunk` a una rama concreta, así que **rechaza los grupos que dependen de `C2f`** y la poda termina siendo un no-op. Es exactamente lo que ocurrió en la primera prueba: 45 grupos, 0 reducción.

La solución del ejemplo oficial es reemplazar `C2f` por `C2f_v2`, que separa `cv1` en dos convoluciones `cv0` y `cv1` y concatena sus salidas. Nosotros lo adaptamos a Ultralytics 8.4.220 y verificamos la equivalencia numérica:

```text
C2f original vs C2f_v2: max|Δ| = 4.8e-7  (error de punto flotante)
```

Después del reemplazo, la poda del 10 % de canales produjo:

| Métrica | Antes | Después | Ratio |
|---|---:|---:|---:|
| Parámetros | 3.157.200 | 2.537.216 | 0.804 |
| MACs | 4.402.208.000 | 3.530.118.400 | 0.802 |
| Tamaño ONNX | 12.85 MB | 10.35 MB | 0.805 |
| Latencia PC (8 hilos) | 30.1 ms | 26.1 ms | 0.87 |

**Conclusión:** la poda estructurada de YOLOv8n es viable en nuestro stack, pero requiere el parche `C2f_v2`. Está implementada en `scripts/test_pruning.py` y documentada en `docs/optimizacion/formulacion.md`.

---

## 4. Evidencia de latencia en ARM

### 4.1 Medición propia (la que manda)

Orange Pi 4A, ONNX Runtime 1.32.0, CPU EP, batch 1, 640×640, 20 warmup + 100 runs, contenedores detenidos, temperatura inicial ~50 °C:

| Modelo | 8 hilos (0–7) | 4 hilos (4–7) | Tamaño | RSS |
|---|---:|---:|---:|---:|
| YOLOv8n FP32 | **396.5 ms** (2.52 FPS) | 521.9 ms (1.92 FPS) | 12.85 MB | 128 MB |
| YOLOv8n podado 10 % FP32 | **330.2 ms** (3.03 FPS) | 440.6 ms (2.27 FPS) | 10.35 MB | 121 MB |
| YOLOv8n INT8 | **229.0 ms** (4.37 FPS) | 272.6 ms (3.67 FPS) | 3.60 MB | 134 MB |
| YOLOv8n podado+INT8 | **210.0 ms** (4.76 FPS) | 246.9 ms (4.05 FPS) | 2.97 MB | 128 MB |

**Lectura:** YOLOv8n es el único candidato medido. La latencia de FP32 es 396 ms, no los ~266 ms que estimaba un modelo lineal de GFLOPs; la estimación subestimó 48 %. INT8 sí acelera en A55 (dotprod), a diferencia de x86.

### 4.2 Evidencia externa (solo como orden de magnitud)

| Plataforma | CPU | Runtime | Modelo | Latencia | Nota |
|---|---|---|---:|---:|---|
| RDK X5 | 8×A55 @1.5 GHz | ONNX Runtime FP32 | YOLOv8n | ~286 ms | Fuente secundaria |
| RDK X5 | 8×A55 @1.5 GHz | Ultralytics completo | YOLOv8n | ~1250 ms | Incluye pre/post Python |
| Orange Pi 3B | 4×A55 @1.8 GHz | PyTorch FP32 | YOLO11n | 1543 ms | Paper |
| Raspberry Pi 5 | 4×A76 @2.4 GHz | ONNX Runtime FP32 | YOLO26n | 126 ms | A76, no A55 |
| Orange Pi 4A | NPU VIP9000 INT8 | NBG | YOLOv8n | ~31 ms red / 53 ms total | NPU, no CPU; no replicado |

No se encontró una medición pública de YOLO en la **CPU del T527**; la nuestra es la referencia para este proyecto.

### 4.3 Implicación para YOLOv8s

YOLOv8s tiene 28.6 GFLOPs vs 8.7 de v8n (3.3×). Con la misma eficiencia, la latencia esperada es ~1.3 s (0.8 FPS) en 8 hilos, y ~1.7 s en 4 hilos. Para una demo de video es incómodo; para un barrido de poda multiplica por 3.3 el costo de cada evaluación. **No es un objetivo de despliegue en esta CPU.**

---

## 5. Alternativas no-YOLO

| Modelo | Ventaja | Desventaja para este proyecto | Veredicto |
|---|---|---|---|
| NanoDet-Plus-m-416 | 1.52 GFLOPs, 30.4 mAP, Apache-2.0 | 6.9 mAP menos que v8n; sin poda; otro pipeline | Cota inferior, no base |
| PP-PicoDet-S-416 | 1.65 GFLOPs, 32.5 mAP | Paddle/Paddle2ONNX; sin poda | No |
| YOLOX-Nano-416 | 0.91 M, 1.08 GFLOPs | 25.8 mAP; sin poda | No |
| MobileNet-SSD / EfficientDet-Lite | Maduros en TFLite | Menor precisión; otro ecosistema | No |

**Conclusión:** cambiar de familia solo tendría sentido si la poda de YOLO fracasara o si se priorizara el mínimo absoluto de latencia sobre la precisión. No es el caso: la poda funciona y la latencia es aceptable.

---

## 6. Matriz de decisión

| Prioridad | Modelo | Por qué | Riesgo |
|---|---|---|---|
| **Contribución metodológica** | **YOLOv8n** | Único con ejemplo de Torch-Pruning; 8.7 GFLOPs; poda medible; 2.5–4.8 FPS en la placa | Ejemplo oficial roto → adaptación `C2f_v2` (ya resuelta) |
| Referencia de precisión | YOLOv8s | +7.6 mAP COCO; útil para comparar el techo | ~1.3 s en la placa; 3.3× costo de entrenamiento/poda |
| Mejor mAP/GFLOPs con poda comunitaria | YOLO11n | +2.2 mAP, −25 % GFLOPs vs v8n | Poda no oficial (issues #454/#522) |
| Mejor latencia absoluta | YOLO26n | 5.5 GFLOPs, 40.9 mAP | Modelo nuevo; poda solo fork; poca evidencia |
| Cota inferior | NanoDet-Plus | 1.52 GFLOPs, Apache-2.0 | −6.9 mAP; sin poda |

---

## 7. Decisión y justificación del cambio respecto al `resumen.md`

**Se elige YOLOv8n como línea base única.**

Razones:

1. **Latencia medida:** 396 ms FP32 / 210 ms podado+INT8 en la placa. YOLOv8s sería ~1.3 s, incompatible con una demo de video cómoda.
2. **Costo de entrenamiento:** el PC es CPU-only. YOLOv8s es 3.3× más caro por época; el presupuesto de “un entrenamiento principal” se vuelve mucho más riesgoso.
3. **Poda:** el único ejemplo oficial de Torch-Pruning es YOLOv8; ya lo adaptamos y validamos. Cambiar a YOLO11/YOLO26 añade una dependencia comunitaria no validada.
4. **Precisión:** el dataset es de 6 clases y objetos grandes; YOLOv8n con transferencia desde COCO debería ser suficiente. Si no lo es, la alternativa es entrenar YOLOv8s **como referencia**, no como modelo de despliegue.
5. **Margen de poda:** v8n tiene 3.2 M params y 8.7 GFLOPs; hay margen para podar 5–20 % y medir el efecto. v8s tiene más capacidad, pero también más costo y menos iteraciones.

**Condición de reversión:** si el mAP de test de YOLOv8n con transferencia queda por debajo de un umbral aceptable (por fijar, por ejemplo mAP50-95 < 0.60 en test), se evaluará YOLOv8s o YOLO11n como segundo entrenamiento, documentando el costo. No se entrenan ambos “por si acaso”.

**Resultado del baseline (2026-11-28):** YOLOv8n, 50 épocas en T4, mAP50-95 **0.9240** en val y **0.9341** en test; mAP50 0.9949. La condición de reversión no se activa. Ficha completa en [`ficha-baseline.md`](ficha-baseline.md).

**No se cambia a YOLO12n/YOLOv10n/YOLOv9t** porque no hay ventaja demostrada en ARM CPU y su soporte de poda es nulo o comunitario.

---

## 8. Plan de evaluación de modelos (fase experimental)

1. **Línea base YOLOv8n** entrenada con transferencia, 640×640, split derivado. Medir mAP50, mAP50-95, P/R por clase en val y test.
2. **Poda** de 5/10/15/20 % de canales en backbone/neck, sin tocar Detect. Evaluar mAP con pesos heredados; medir params/MACs/tamaño/latencia proxy.
3. **Candidatos diversos** (12–16) por macro-grupos; 3–5 finalistas a la placa.
4. **INT8** sobre el original y el mejor podado; calibrar con train, evaluar en val/test.
5. **Comparación final** en la placa: FP32, podado FP32, INT8, podado+INT8; 8 hilos y 4 hilos; mediana/p95/RSS/temperatura.
6. **Video** con varios billetes como prueba de generalización, reportada aparte.

**Criterio de éxito:** un modelo podado+INT8 con mAP50-95 ≥ mAP0 − Δ (Δ fijado antes de la búsqueda) y latencia ≤ 300 ms en 8 hilos, con RSS ≤ 512 MB y sin throttling severo. Si no se cumple, se reporta el resultado negativo y se ajusta Δ o el alcance, no se inventa.

---

## 9. Hechos verificados vs hipótesis

| Afirmación | Estado |
|---|---|
| YOLOv8n FP32 = 396 ms en la Orange Pi 4A, 8 hilos | **[H]** medido |
| YOLOv8n podado 10 % FP32 = 330 ms | **[H]** medido |
| YOLOv8n INT8 = 229 ms | **[H]** medido |
| YOLOv8n podado+INT8 = 210 ms | **[H]** medido |
| INT8 acelera en A55 y no en el x86 probado | **[H]** medido |
| YOLOv8s sería ~1.3 s | **[I]** extrapolación por GFLOPs, no medida |
| YOLO11n/YOLO26n serían más rápidos en ARM | **[N]** no medido; literatura limitada |
| La poda de YOLOv8 requiere `C2f_v2` | **[H]** verificado (sin parche, 0 reducción) |
| El ejemplo oficial de Torch-Pruning está roto con Ultralytics actual | **[H]** documentación del repo + adaptación propia |
| La NPU podría dar ~31 ms | **[N]** dato de terceros, no replicado; falta toolchain |
| YOLOv8n bastará para la precisión del dataset | **[N]** depende del entrenamiento; se medirá |

---

## 10. Referencias

- Ultralytics, YOLOv8: https://docs.ultralytics.com/models/yolov8/
- Ultralytics, YOLO11: https://docs.ultralytics.com/models/yolo11/
- Ultralytics, YOLO12: https://docs.ultralytics.com/models/yolo12/
- Ultralytics, YOLOv10: https://docs.ultralytics.com/models/yolov10/
- Ultralytics, YOLOv9: https://docs.ultralytics.com/models/yolov9/
- Ultralytics, YOLO26: https://docs.ultralytics.com/models/yolo26/
- Ultralytics, Export: https://docs.ultralytics.com/modes/export/
- Ultralytics, Raspberry Pi benchmarks: https://docs.ultralytics.com/guides/raspberry-pi/
- Torch-Pruning: https://github.com/VainF/Torch-Pruning
- Torch-Pruning, ejemplo YOLOv8: https://github.com/VainF/Torch-Pruning/tree/master/examples/yolov8
- Fang et al., DepGraph, CVPR 2023: https://arxiv.org/abs/2301.12900
- Li et al., Pruning Filters for Efficient ConvNets: https://arxiv.org/abs/1608.08710
- NanoDet-Plus: https://github.com/RangiLyu/nanodet
- PP-PicoDet: https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.7/configs/picodet/README.md
- YOLOX: https://github.com/Megvii-BaseDetection/YOLOX
- ONNX Runtime quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- Evidencia propia: `results/pi_bench/all_runs.csv`, `results/toolchain/pruning_test.json`, `results/toolchain/pc_toolchain.json`, `hardware.md` §12.
