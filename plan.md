# Plan maestro — Optimización de YOLO para reconocimiento de billetes colombianos en Orange Pi 4A

**Versión:** 1.0 (fase de preparación cerrada).
**Fecha:** 2026-11-28.
**Autor:** Juan David Villota (ingeniería electrónica, Universidad Nacional de Colombia).
**Documento de contexto original:** `resumen.md` (se conserva sin modificar).
**Documentos de detalle:** `hardware.md`, `docs/dataset/auditoria-dataset.md`, `docs/modelo/seleccion-modelo.md`, `docs/optimizacion/formulacion.md`, `docs/entorno/entorno.md`.

---

## 0. Resumen ejecutivo

El proyecto desarrolla un detector YOLO para **6 denominaciones de billetes colombianos** (100.000, 50.000, 20.000, 10.000, 5.000 y 2.000 COP), lo despliega en la **CPU ARM de una Orange Pi 4A** y mide el efecto de la **poda estructurada de canales** y la **cuantización PTQ INT8** sobre latencia, tamaño, RAM y precisión. La meta no es una app comercial, sino una contribución experimental reproducible sobre hardware embebido real.

La fase de preparación produjo tres correcciones importantes al plan original:

1. **El hardware real no tiene NVMe ni eMMC.** El rootfs está en una **microSD de 29.14 GiB** (SDR104, 4 bits, ~68 MB/s de lectura), con 20 GiB libres, 3.76 GiB de RAM y Ethernet a **100 Mb/s**. La NPU VIP9000 existe y el driver `vipcore` está activo, pero **no hay toolchain** instalado y el driver reporta solo **4 MB de página** para la NPU; se deja como extensión, no como plan base.
2. **El dataset no es un dataset de detección puro.** Es un export de **instance segmentation** de Roboflow: 14.269 imágenes de 640×640, 6 clases, con **7.692 polígonos y 7.770 cajas mezcladas**, 963 labels sin imagen y 11 grupos de duplicados que cruzan train/valid. Se construyó un dataset derivado de detección, con polígonos convertidos a cajas y splits agrupados 70/15/15 sin fuga: `dataset/billetes_det_v1/` (14.261 imágenes tras excluir 8 con billete visible sin anotar).
3. **YOLOv8s no es el modelo de despliegue.** La medición real en la placa da **396 ms (2.5 FPS) para YOLOv8n FP32**; YOLOv8s sería ~1.3 s (extrapolado por GFLOPs). Se elige **YOLOv8n** como línea base, con YOLOv8s solo como referencia de precisión. La poda del 10 % baja a 330 ms; INT8 a 229 ms; podado+INT8 a **210 ms (4.76 FPS)**, con 128 MB de RSS. La cadena completa (entrenamiento → poda → ONNX → INT8 → ORT ARM64) está validada de punta a punta con pesos COCO; falta el entrenamiento con el dataset de billetes.

**Estado:** preparación técnica completa y verificada. **Baseline de billetes entrenado** (YOLOv8n, 50 épocas en T4): test mAP50-95 **0.9341**, mAP50 **0.9949**, ONNX verificado. **Medido en la Orange Pi:** FP32 376.3 ms / INT8 220.4 ms a 8 hilos (−41.4 % con INT8). Siguiente fase: congelar Δ y poda/cuantización con el modelo de billetes. Ver `docs/estado-tareas.md` y `docs/modelo/ficha-baseline.md`.

---

## 1. Problema y contexto

### 1.1 Problema

Detectar, identificar y contar billetes colombianos en imágenes o video, en una placa embebida de bajo costo, con un modelo lo suficientemente pequeño y rápido para operar en CPU ARM sin GPU dedicada. El objeto de investigación es **reducir el costo de inferencia** de un detector YOLO y **comprobar el efecto en hardware real**, no construir un producto.

### 1.2 Contexto

- La Orange Pi 4A se administra por SSH/Tailscale y ejecuta 3 contenedores Docker de otro proyecto (`tam-db`, `tam-rag`, `tam-labs`), que deben preservarse.
- El PC de desarrollo no tiene GPU CUDA; el entrenamiento es CPU-only. Kaggle ofrece 2× Tesla T4 y se verificó como válvula de escape.
- El dataset disponible es de un billete por imagen (con 211 imágenes de 2–3 instancias). La generalización a escenas con varios billetes es una prueba adicional, no el objetivo principal.
- El proyecto se enmarca en un curso de Optimización; la formulación matemática y la medición experimental son el núcleo, no solo la implementación.

### 1.3 Alcance

**Dentro:**

- Detección y clasificación de las 6 denominaciones presentes.
- Conteo por frame y valor total derivado.
- Entrenamiento con transferencia de aprendizaje.
- Poda estructurada de canales en backbone/neck.
- PTQ INT8 estática; FP16 como comparación de tamaño.
- Medición de precisión, latencia, tamaño, RAM y temperatura en la Orange Pi.
- Comparación con el modelo original.

**Fuera:**

- Autenticación de billetes o detección de falsificaciones.
- App móvil, producto comercial o interfaz compleja.
- Tracking entre frames y conteo acumulado de objetos que entran/salen.
- Despliegue obligatorio en NPU.
- Cuantización INT4/INT2.
- Entrenamiento desde cero.
- Entrenar cada candidato de poda.

---

## 2. Objetivos

### 2.1 Objetivo general

Diseñar, implementar y evaluar una estrategia de compresión de un detector YOLO que reduzca su costo de inferencia en la CPU de una Orange Pi 4A, manteniendo una precisión aceptable para el reconocimiento de billetes colombianos, y medir experimentalmente el compromiso entre precisión, latencia, tamaño y RAM.

### 2.2 Objetivos específicos

1. Caracterizar el hardware real y el entorno de ejecución (CPU, RAM, almacenamiento, térmica, NPU/GPU, Docker).
2. Auditar y organizar el dataset; convertirlo a un formato de detección válido y construir splits sin fuga.
3. Seleccionar el modelo base con criterios técnicos y evidencia de latencia en ARM.
4. Entrenar una línea base con transferencia de aprendizaje y medirla en val/test.
5. Formular el problema de poda como un problema multiobjetivo con variables, restricciones y función objetivo.
6. Implementar la poda estructurada con DepGraph/Torch-Pruning y generar candidatos con presupuestos por macro-grupo.
7. Evaluar los candidatos con pesos heredados y seleccionar un conjunto Pareto.
8. Medir los finalistas en la Orange Pi (latencia, p95, RSS, temperatura, frecuencia).
9. Cuantizar a INT8 (QDQ) y comparar FP32, podado, INT8 y podado+INT8.
10. Documentar resultados, limitaciones y reproducibilidad; dejar el proyecto listo para extenderlo.

### 2.3 Preguntas de investigación

- **P1:** ¿Cuánto reduce la poda estructurada de canales la latencia real de YOLOv8n en la CPU A55, y cuánto se desvía de la reducción de MACs?
- **P2:** ¿La cuantización INT8 acelera en esta CPU (dotprod, sin i8mm) y cuánta precisión pierde?
- **P3:** ¿La combinación poda+INT8 ofrece un mejor compromiso que cada técnica por separado?
- **P4:** ¿Qué configuración de hilos (4 vs 8) y clúster (1.8 vs 1.416 GHz) conviene para latencia y estabilidad térmica?
- **P5:** ¿La precisión en el test de billetes individuales se mantiene al probar video con varios billetes?

---

## 3. Estado del arte

### 3.1 Detectores de una etapa

| Familia | Año | Ideas clave | Relevancia |
|---|---|---|---|
| YOLOv5/v8 | 2020/2023 | Anchor-free en v8, CSP, PAN-FPN, DFL, decoupled head | v8 es la base con más soporte de poda |
| YOLOv9 | 2024 | GELAN, PGI | GPL-3.0; sin ventaja ARM demostrada |
| YOLOv10 | 2024 | NMS-free, consistent dual assignment | Sin latencia CPU publicada; poda no oficial |
| YOLO11 | 2024 | C3k2, C2PSA, mejor mAP/GFLOPs | Buena alternativa; poda no oficial |
| YOLO12 | 2025 | Atención (area attention) | Más lento en CPU; no recomendado |
| YOLO26 | 2026 | NMS-free, DFL-free, más eficiente | Mejor latencia teórica; poda solo fork |
| NanoDet/PicoDet/YOLOX | 2020–2022 | Ligeros, anchor-free | Cotas inferiores; sin poda en TP |

### 3.2 Compresión

- **Poda no estructurada:** pone pesos a cero; no reduce dimensiones ni latencia en kernels densos.
- **Poda estructurada:** elimina canales/filtros completos; reduce dimensiones y trabajo. DepGraph (CVPR 2023) resuelve dependencias entre capas.
- **Cuantización:** PTQ (MinMax/Entropy/Percentile) o QAT. En CPU ARM, INT8 con dotprod es la vía práctica; FP16 no acelera en ORT CPU; INT16 no es un camino de convolución general.
- **Otras:** destilación de conocimiento, pruning + fine-tuning, arquitecturas eficientes (MobileNet, EfficientNet), búsqueda NAS. Se consideran fuera del plan base por costo/tiempo.

### 3.3 Despliegue embebido

- ONNX Runtime CPU es el runtime primario: wheels aarch64, MLAS con dotprod, cuantización integrada.
- NCNN/MNN son alternativas más rápidas en algunos benchmarks, pero añaden conversión y validación; se dejan como fallback.
- La NPU del T527 (VIP9000) requiere SDK vendor, NBG y validación; no es plug-and-play.

---

## 4. Justificación de la propuesta

### 4.1 Frente a YOLOv8s

| Criterio | YOLOv8n | YOLOv8s |
|---|---:|---:|
| Params | 3.2 M | 11.2 M |
| GFLOPs | 8.7 | 28.6 |
| mAP COCO | 37.3 | 44.9 |
| Latencia estimada en la placa | 396 ms (medido) | ~1.3 s (extrapolado) |
| Costo de entrenamiento CPU | 1× | ~3.3× |
| Soporte de poda | Ejemplo oficial | Ejemplo oficial |

La diferencia de 7.6 mAP COCO no se traduce necesariamente en 7.6 mAP en un dataset de 6 clases y objetos grandes. YOLOv8n permite más iteraciones de poda y una demo a ≥2 FPS. **Decisión:** v8n como base; v8s solo si v8n no alcanza la precisión mínima.

### 4.2 Frente a modelos más nuevos

YOLO11n/YOLO26n son más eficientes en papel, pero su poda no está validada en Torch-Pruning. Cambiar de modelo añade riesgo a la contribución principal. Se reevaluarán si la poda de v8n falla o si se necesita más precisión.

### 4.3 Frente a la NPU

La NPU existe, pero: (a) no hay toolchain instalado; (b) el driver reporta 4 MB de página; (c) el postprocesamiento (DFL/NMS) suele quedarse en CPU; (d) añade otra variable al experimento. Se deja como fase 2.

### 4.4 Frente a la nube

El proyecto es local-first: dataset y modelos no se suben. Kaggle se usa solo si el entrenamiento CPU es inviable, con la misma configuración y semillas. La inferencia siempre es local en la placa.

---

## 5. Arquitectura general

### 5.1 Pipeline de inferencia (demo)

```text
Cámara (MIPI/USB) → captura de frame
  → preprocesamiento (resize/letterbox 640, RGB, NCHW, float32)
  → ONNX Runtime (CPU, batch 1)
  → postprocesamiento (decode, NMS, umbral)
  → conteo por denominación + valor total
  → dibujo de cajas/etiquetas
  → visualización / registro
```

- Cola de frames de tamaño 1 (descartar frames viejos) para no acumular latencia.
- Medir por separado: preprocesamiento, inferencia, postprocesamiento, total.
- El NMS se hace fuera del grafo ONNX para comparar runtimes de forma justa.

### 5.2 Pipeline de entrenamiento y optimización

```text
Dataset original (Roboflow seg)
  → auditoría + conversión a detección + splits agrupados
  → entrenamiento YOLOv8n (transfer learning, CPU/Kaggle)
  → línea base (mAP, params, MACs, tamaño, latencia, RAM)
  → poda estructurada (DepGraph, macro-grupos, herencia de pesos)
  → evaluación de candidatos (mAP val, proxy)
  → selección Pareto
  → export ONNX
  → PTQ INT8 (calibración train)
  → benchmark en Orange Pi
  → test final + video
```

### 5.3 Componentes

| Componente | Tecnología | Estado |
|---|---|---|
| Detección | YOLOv8n (Ultralytics) | Seleccionado, cadena validada |
| Poda | Torch-Pruning + DepGraph + `C2f_v2` | Implementado y validado |
| Export | ONNX opset 17, `simplify`, `nms=False` | Validado |
| Runtime | ONNX Runtime 1.32.0 CPU EP | Validado en PC y Pi |
| Cuantización | `quantize_static` QDQ S8S8 | Validado (COCO) |
| Benchmark | `scripts/bench_pi.py` | Validado |
| Dataset | `billetes_det_v1` | Construido y verificado |
| Demo | Python + OpenCV + cámara | Pendiente |

---

## 6. Hardware y restricciones reales

Resumen; detalle en `hardware.md`.

| Recurso | Real | Implicación |
|---|---|---|
| SoC | Allwinner T527 (familia `sun55iw3`; DT `a523`) | 8×A55 + NPU VIP9000 |
| CPU | 4×A55 1.416 GHz + 4×A55 1.8 GHz | Dos clústeres; medir 4 vs 8 hilos |
| RAM | 3.76 GiB | Suficiente para batch 1; no para entrenar |
| Almacenamiento | microSD 29.14 GiB, ~68 MB/s, **sin NVMe/eMMC** | 20 GiB libres; modelos pequeños |
| Red | Ethernet 100 Mb/s + Tailscale | Copias grandes lentas |
| GPU | Mali-G57 panfrost, sin OpenCL | No usable para inferencia |
| NPU | VIP9000, `/dev/vipcore`, driver v1.13, 4 MB página | Fase 2; falta SDK |
| Térmica | 47 °C reposo, 80–83 °C en benchmark | Throttling; requiere refrigeración |
| Docker | 3 contenedores, ~700 MB, cuotas 4 CPU | Detener temporalmente para benchmarks |
| Runtime | ONNX Runtime 1.32.0 en venv | Validado |
| Benchmarks | 396/330/229/210 ms (FP32/podado/INT8/podado+INT8) | Base real del proyecto |

**Restricciones de diseño:**

- No eliminar contenedores/imágenes/volúmenes; no `docker prune`.
- No modificar redes, kernel, configuración de la placa sin justificación.
- No asumir NVMe, GPU o NPU.
- No entrenar en la placa.
- No usar `/tmp` (tmpfs) para modelos.
- Fijar versión de ORT y configuración de hilos en todas las comparaciones.

---

## 7. Dataset

Resumen; detalle en `docs/dataset/auditoria-dataset.md`.

| Hecho | Valor |
|---|---:|
| Imágenes originales | 14.269 (640×640) |
| Clases | 6 (100k, 50k, 20k, 10k, 5k, 2k) |
| Instancias | 15.462 (14.553 train + 909 valid) |
| Formato | Mixto: 7.770 cajas + 7.692 polígonos |
| Labels sin imagen | 963 |
| Duplicados exactos | 28 grupos / 56 imágenes |
| Duplicados perceptuales | 91 grupos / 189 imágenes |
| Fuga train/valid original | 11 grupos |
| Dataset derivado | `billetes_det_v1`: 14.261 imágenes, 14.499 instancias |
| Splits derivados | 9.832 / 2.198 / 2.231 (68.9/15.4/15.6) |
| Fugas derivadas | 0 (grupo/MD5); 1 falso positivo dHash |
| Test | Nuevo, reservado; no se usa para calibrar ni seleccionar |

**Decisiones:** polígonos→cajas; splits agrupados por fuente/minuto/near-duplicate; test reservado; no se eliminan imágenes originales.

---

## 8. Modelos de IA a evaluar y criterios

| Modelo | Params | GFLOPs | mAP COCO | Poda | Decisión |
|---|---:|---:|---:|---|---|
| **YOLOv8n** | 3.2 M | 8.7 | 37.3 | Oficial (adaptada) | **Base** |
| YOLOv8s | 11.2 M | 28.6 | 44.9 | Oficial | Referencia de precisión |
| YOLO11n | 2.6 M | 6.5 | 39.5 | Comunitaria | Alternativa |
| YOLO26n | 2.4 M | 5.5 | 40.9 | Comunitaria | Alternativa de latencia |
| YOLO12n | 2.6 M | 7.5 | 40.6 | No | Descartado CPU |
| YOLOv10n | 2.3 M | 6.7 | 38.5 | No oficial | Descartado |
| YOLOv9t | 2.0 M | 7.7 | 38.3 | No oficial | Descartado (GPL) |
| NanoDet-Plus | 1.17 M | 1.52 | 30.4 | No | Cota inferior |
| PP-PicoDet-S | 1.18 M | 1.65 | 32.5 | No | Descartado (Paddle) |
| YOLOX-Nano | 0.91 M | 1.08 | 25.8 | No | Descartado |

**Criterios de selección (peso):**

1. Latencia medida/estimada en la CPU ARM (30 %).
2. Precisión esperada en el dataset (25 %).
3. Soporte de poda estructurada (20 %).
4. Facilidad de exportación/despliegue (15 %).
5. Licencia y mantenimiento (10 %).

**Decisión:** YOLOv8n. **Condición de reversión:** si el mAP50-95 en test es < 0.60 (umbral provisional, se fija con la línea base), evaluar YOLOv8s o YOLO11n como segundo entrenamiento, documentando el costo. **Resultado del baseline:** mAP50-95 test = **0.9341** > 0.60 → se mantiene YOLOv8n; no se requiere un segundo entrenamiento.

---

## 9. Estrategias de optimización

Detalle matemático en `docs/optimizacion/formulacion.md`.

### 9.1 Formulación

$$
\min_{x}\;\big[T(x),\,S(x),\,M(x)\big]
$$

sujeto a

$$
\operatorname{mAP}_{50:95}(x)\ge \operatorname{mAP}_0-\Delta,\qquad M(x)\le M_{\lim},\qquad S(x)\le S_{\lim}.
$$

- $x=(\rho_{B12},\rho_{B3},\rho_{B4},\rho_{B5},\rho_N)$: fracción de canales conservados por macro-grupo.
- $T$: latencia medida en la placa (mediana); $S$: tamaño ONNX; $M$: RSS pico.
- $\Delta$: pérdida máxima de mAP, fijada antes de la búsqueda a partir del IC bootstrap del baseline.
- Restricciones estructurales: DepGraph, cabeza `Detect` fija, primera Conv fija, alineación a múltiplos de 8.

### 9.2 Poda estructurada

- Importancia L2 por grupo.
- Poda jerárquica por macro-grupo, global dentro de cada uno.
- Herencia de pesos por slicing; sin reentrenar en el screening.
- `C2f_v2` para que DepGraph pueda podar los bloques `C2f` (verificado: sin parche, 0 reducción).
- No podar `Detect`, DFL ni la primera Conv.
- Fine-tuning solo del finalista, si $\Delta$ no se cumple.

### 9.3 Cuantización

- PTQ estática INT8, QDQ S8S8, per-channel en pesos, calibración con 100–500 imágenes de train.
- Excluir de la cuantización los nodos que no sean Conv/Gemm/MatMul (cabeza, DFL, SiLU, concat).
- FP16 solo como comparación de tamaño; no se espera aceleración en CPU.
- INT16 no se usa como camino de cómputo: en ORT CPU es almacenamiento/dequantización, no convolución entera de 16 bits.
- Medir latencia y mAP; no asumir ganancia.

### 9.4 Algoritmo de búsqueda (multi-fidelidad)

**Los cuatro perfiles del §10 no son el algoritmo**: son puntos de reporte sobre el frente de Pareto. La búsqueda evalúa **miles de configuraciones** con un proxy barato y solo unas pocas con mAP y hardware.

**Espacio de búsqueda.** 5 macro-grupos con ratios discretizados de 0.40 a 1.00 en pasos de 0.05, con cotas $B12\ge0.80$, $B3\ge0.60$, $B4\ge0.50$, $B5\ge0.40$, $N\ge0.60$. El número de combinaciones factibles es **57.915**; con paso de 0.10, 3.150. No se evalúan todas con mAP/latencia: se evalúan con proxy.

**Fidelidades.**

| Nivel | Qué se evalúa | Costo | Cantidad |
|---|---|---|---|
| 0 | Proxy analítico/barato: params, MACs, tamaño, RAM proxy, latencia roofline | ms por configuración | hasta 58k, o 2.000–5.000 muestras LHS si construir el modelo es caro |
| 1 | **NSGA-II sobre el proxy**: población 40–60, 30–50 generaciones | segundos/minutos | 1.200–3.000 evaluaciones; frente proxy de ~100–200 puntos |
| 2 | Podar de verdad, evaluar mAP con pesos heredados, filtrar por $\Delta$ y recall por clase | ~1–2 min por candidato | 12–16 candidatos diversos (crowding distance/clustering) |
| 3 | Medición física completa en la placa | ~40 s + enfriamiento por candidato | 3–5 finalistas |
| 4 | Refinamiento local: perturbar ±1–2 pasos cada macro-grupo alrededor del mejor | variable | opcional, una ronda |

**Por qué no exhaustivo.** Una evaluación de mAP sobre 2.201 imágenes cuesta ~1–2 min; 58k candidatos serían ~40 días. Una medición física de 100 runs cuesta ~40 s + enfriamiento; 58k serían otros ~40 días. El proxy cuesta milisegundos. La optimización es multi-fidelidad por costo, no por comodidad.

**Qué es “la mejor”.** En multiobjetivo no hay un único mejor. Se reporta el **frente Pareto** y se elige con la regla lexicográfica: minimizar latencia sujeto a $\operatorname{mAP}\ge\operatorname{mAP}_0-\Delta$, $RAM\le M_{\lim}$ y $S\le S_{\lim}$; en empate, tamaño; luego RAM. Se puede repetir para $\Delta=0.01,0.02,0.03,0.05$ para mostrar el compromiso; el $\Delta$ final se congela antes de la búsqueda.

**Herramientas.** NSGA-II con `pymoo` u Optuna; LHS/random search como baseline; `torch-pruning` para materializar los candidatos. La ganancia de la asignación por grupos frente a la poda uniforme es la hipótesis del proyecto; **no hay un porcentaje garantizado hasta medir**.

---

## 10. Estrategia experimental

### 10.1 Fases

| Fase | Actividad | Salida | Criterio de terminado |
|---|---|---|---|
| 0 | Preparación (esta fase) | docs, dataset, entorno, baseline COCO | Documentación y cadena validadas |
| 1 | Entrenamiento base | YOLOv8n con dataset de billetes | **Completado:** test mAP50-95 0.9341; pesos y ONNX guardados |
| 2 | Línea base en placa | FP32 ONNX, latencia/RAM/temperatura | **Completado:** FP32 376.3 ms / INT8 220.4 ms a 8 hilos; 4 hilos 511.3/265.8 ms |
| 3 | Poda y screening (NSGA-II sobre proxy) | 12–16 candidatos, mAP heredado | Frente Pareto en PC |
| 4 | Medición física | 3–5 finalistas | Latencia/RAM/temperatura reales |
| 5 | Fine-tuning (0–1) | Mejor arquitectura | mAP recuperado o reporte de no viabilidad |
| 6 | INT8 | Original y podado | mAP y latencia INT8 |
| 7 | Test final + video | Tabla comparativa y limitaciones | Informe final |

### 10.2 Presupuesto de entrenamiento

- **Un entrenamiento principal** (YOLOv8n, transfer learning, 640).
- **Cero o un fine-tuning** de una única arquitectura finalista.
- **Cero entrenamientos** por candidato de poda.
- **Cero QAT** en el plan base; solo si PTQ INT8 pierde demasiada precisión y el tiempo lo permite.
- El piloto (600 imágenes, 2 épocas) es solo de viabilidad; no cuenta como línea base.

### 10.3 Hiperparámetros del entrenamiento baseline (decisión 2026-11-28)

| Parámetro | Valor | Nota |
|---|---|---|
| Modelo | `yolov8n.pt` | Transfer learning COCO |
| `imgsz` | 640 | Fijo en todas las comparaciones |
| `epochs` | **50 fijas** | Presupuesto del usuario; sin superar 70 |
| `patience` | 50 | Sin early stopping: se agotan las 50 épocas |
| `batch` | 32 | 1× Tesla T4 (15.36 GB) |
| `optimizer` | `auto` | Ultralytics elige SGD para >10k iteraciones |
| `cos_lr` | `True` | Decaimiento coseno |
| `close_mosaic` | 10 | Sin mosaico en las últimas 10 épocas |
| `cache` | `ram` | 33.66 GB de RAM en Kaggle |
| `workers` | 4 | 4 vCPU en Kaggle |
| `device` | `0` | 1× T4; la otra T4 no se usa |
| `seed` | 42 | Reproducibilidad |
| `deterministic` | `True` | Reproducibilidad |
| `augment` | Por defecto | No mezclar con la variable de poda |
| `val` | Split val | Test reservado hasta la evaluación final |

**Si el entrenamiento CPU es inviable:** usar Kaggle T4 con el mismo dataset y configuración; documentar la diferencia de hardware y no mezclar tiempos de entrenamiento con latencia. **Decisión:** el baseline se entrenó en Kaggle 1×T4 (ver `experiments/baseline/`).

### 10.4 Evaluación

- **Validación:** selección de candidatos y ajuste de $\Delta$; no test.
- **Test:** una sola evaluación final del/los finalistas.
- **Video:** prueba de generalización, reportada aparte.
- **Calibración INT8:** solo train.
- **Comparaciones pareadas:** mismo conjunto de imágenes, mismo orden, intercalado A/B para cancelar deriva térmica.

---

## 11. Métricas

### 11.1 Precisión

- mAP50, mAP50-95 (principal).
- Precisión, recall y AP por clase (6 denominaciones).
- Matriz de confusión y análisis de falsos positivos/negativos.
- Para conteo: error absoluto/relativo del conteo por frame y del valor total.

### 11.2 Rendimiento

- Latencia mediana, p95, p99 (ms), batch 1.
- FPS del modelo y FPS extremo a extremo.
- Tiempo de carga del modelo (cold/warm).
- Throughput agregado si se procesan varios streams (no es el caso base).

### 11.3 Recursos

- Parámetros y MACs (filtros).
- Tamaño del `.onnx` (MB) y bytes de inicializadores.
- RSS pico (MB) y delta contra baseline.
- Temperatura máxima y frecuencia mínima durante la corrida.
- Uso de CPU (opcional) y energía (no medida en esta fase).

### 11.4 Estadística

- 20–50 warmups; 100–500 mediciones.
- Mediana/p95/p99; IC bootstrap 95 %.
- Comparaciones pareadas; Holm/BH si hay muchas comparaciones.
- Reportar sesgo de selección (mejor de $K$).
- No reportar solo la media.

---

## 12. Herramientas y entorno

| Capa | Herramienta | Versión |
|---|---|---|
| Lenguaje | Python | 3.12.15 (PC), 3.11.2 (Pi) |
| DL | PyTorch CPU | 2.15.0+cpu |
| Detección | Ultralytics | 8.4.220 |
| Poda | Torch-Pruning | 1.6.0 |
| Export | ONNX / onnxslim | 1.23.2 / 0.1.99 |
| Runtime | ONNX Runtime | 1.32.0 |
| Visión | OpenCV headless | 5.1.0 |
| Datos | NumPy, pandas, scikit-learn | 2.5.4, 3.1.1, 1.9.1 |
| Figuras | Matplotlib | 3.11.2 |
| Contenedores | Docker (Pi) | 29.10.0 |
| Entrenamiento GPU | Kaggle 2×T4 | PyTorch 2.11+cu130 |
| Control de versiones | Git | — |
| Entorno | uv | — |

Detalle en `docs/entorno/entorno.md`; freeze en `docs/entorno/requirements-freeze.txt`.

---

## 13. Cronograma y dependencias

**Duración propuesta:** 12 semanas (ajustable). Las semanas son relativas; las fechas se fijan con el calendario académico.

| Semana | Actividad | Depende de | Entregable |
|---:|---|---|---|
| S1 | Cierre de preparación, revisión de docs | — | `plan.md`, `hardware.md`, dataset, entorno |
| S2 | Entrenamiento base YOLOv8n (piloto → completo) | S1 | Pesos, curvas, mAP val |
| S3 | Evaluación baseline en PC y placa | S2 | Tabla baseline FP32 |
| S4 | DepGraph, macro-grupos, generación de candidatos | S3 | 12–16 candidatos |
| S5 | Screening mAP heredado | S4 | Frente Pareto PC |
| S6 | Medición física de 3–5 finalistas | S5 | Latencia/RAM/temperatura |
| S7 | Fine-tuning del finalista (si aplica) | S6 | mAP recuperado |
| S8 | PTQ INT8 original y podado | S7 | Modelos INT8 |
| S9 | Benchmark INT8 en placa | S8 | Tabla comparativa |
| S10 | Test final + video con varios billetes | S9 | Métricas test/video |
| S11 | Análisis, figuras, redacción | S10 | Borrador de informe |
| S12 | Revisión, reproducibilidad, cierre | S11 | Informe final + artefactos |

**Hitos (gates):**

- **G1:** dataset derivado verificado (0 fugas, 0 errores) — **cumplido**.
- **G2:** cadena ONNX/poda/INT8 validada — **cumplido** (COCO).
- **G3:** baseline de billetes entrenado y medido en val/test — **cumplido** (test mAP50-95 0.9341).
- **G4:** al menos un candidato podado cumple $\Delta$ y latencia — pendiente.
- **G5:** INT8 medido y comparado — pendiente.
- **G6:** test final y video documentados — pendiente.

---

## 14. Riesgos y mitigaciones

| Riesgo | Prob. | Impacto | Mitigación |
|---|---|---|---|
| Entrenamiento CPU demasiado lento | Alta | Alto | Piloto, subconjunto, early stopping, Kaggle T4 |
| Pérdida de precisión por poda | Media | Alto | Empezar 5–10 %, Δ antes de buscar, fine-tuning de un finalista |
| `C2f` bloquea la poda | Alta (resuelto) | Alto | `C2f_v2` implementado y validado |
| INT8 no acelera | Media | Medio | Medir; si no, FP32 podado; no asumir |
| Throttling térmico | Alta | Alto | Ventilador/disipador, enfriar, registrar frecuencia/temperatura |
| Fuga dataset | Media (mitigada) | Alto | Splits agrupados, test reservado, verificación |
| Dataset de un billete no generaliza a varios | Alta | Medio | Reportar video aparte; no usar como sustituto del test |
| MicroSD lenta | Media | Bajo | Modelo pequeño, page cache, no `/tmp` |
| Contenedores interrumpidos | Baja | Alto | Detener/restaurar con `sudo docker compose`, verificar salud |
| NPU no usable | Alta | Bajo | Fuera del plan base; fase 2 |
| Cambio de versión de ORT | Media | Medio | Fijar versión, repetir baseline |
| Sobreajuste a validación | Media | Medio | Pre-registrar, test único, bootstrap |

---

## 15. Criterios de aceptación

Un resultado se considera aceptable si:

1. $\operatorname{mAP}_{50:95}\ge\operatorname{mAP}_0-\Delta$ en validación, y se reporta en test.
2. $\operatorname{recall}_c\ge0.95\,\operatorname{recall}_c^0$ para las 6 clases (o se justifica la excepción).
3. Latencia mediana ≤ 300 ms en 8 hilos (objetivo de demo; ajustable).
4. p95 ≤ 1.2× mediana.
5. RSS pico ≤ 512 MB.
6. Sin throttling severo (frecuencia ≥90 % de la máxima; temperatura <85 °C).
7. El ONNX carga y ejecuta en ORT ARM64 con la misma configuración.
8. El experimento es reproducible (scripts, semillas, versiones, comandos).

Si no se cumple, se reporta el resultado negativo y se analiza; no se inventa ni se oculta.

---

## 16. Entregables y estado

| Entregable | Archivo | Estado |
|---|---|---|
| Contexto original | `resumen.md` | Conservado |
| Plan maestro | `plan.md` | **Completo** |
| Auditoría de hardware | `hardware.md` | **Completo** |
| Dataset derivado | `dataset/billetes_det_v1/` | **Completo y verificado** |
| Auditoría del dataset | `docs/dataset/auditoria-dataset.md` | **Completo** |
| Selección de modelo | `docs/modelo/seleccion-modelo.md` | **Completo** |
| Formulación de optimización | `docs/optimizacion/formulacion.md` | **Completo** |
| Entorno y dependencias | `docs/entorno/entorno.md` | **Completo** |
| Repositorios externos | `repos/Torch-Pruning/` | **Clonado, commit fijado** |
| Evidencias | `evidence/`, `results/` | **Generadas** |
| Pruebas y resultados | `results/toolchain/`, `results/pi_bench/` | COCO validado + baseline de billetes medido |
| Medición del baseline en la placa | `results/pi_bench/billetes_summary.json` | **Completada:** FP32 376.3 ms / INT8 220.4 ms (8 hilos) |
| Kaggle | `kaggle/gpu_probe/` | **Verificado (2×T4)** |
| Estado de tareas | `docs/estado-tareas.md` | **Completo** |
| Correcciones al resumen | `docs/00-hallazgos.md` | **Completo** |
| Entrenamiento de billetes | `models/baseline/billetes_yolov8n_best.pt` + `.onnx` | **Completado (fase 1)** |
| Ficha del baseline | `docs/modelo/ficha-baseline.md` | **Completa** |
| Métricas y curvas | `experiments/baseline/` | **Completas** |
| Poda de billetes | — | **Pendiente (fase 3)** |
| INT8 de billetes | — | **Pendiente (fase 6)** |
| Demo de video | — | **Pendiente (fase 10)** |

---

## 17. Referencias

- Ultralytics: https://docs.ultralytics.com/
- YOLOv8: https://docs.ultralytics.com/models/yolov8/
- YOLO11: https://docs.ultralytics.com/models/yolo11/
- YOLO26: https://docs.ultralytics.com/models/yolo26/
- Torch-Pruning: https://github.com/VainF/Torch-Pruning
- DepGraph: https://arxiv.org/abs/2301.12900
- ONNX Runtime: https://onnxruntime.ai/docs/
- ORT quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- ORT threading: https://onnxruntime.ai/docs/performance/tune-performance/threading.html
- NCNN: https://github.com/Tencent/ncnn
- MNN: https://github.com/alibaba/MNN
- NanoDet: https://github.com/RangiLyu/nanodet
- PP-PicoDet: https://github.com/PaddlePaddle/PaddleDetection
- YOLOX: https://github.com/Megvii-BaseDetection/YOLOX
- NSGA-II: https://doi.org/10.1109/4235.996017
- Roofline: https://doi.org/10.1145/1498765.1498785
- Hardware: `hardware.md`; dataset: `docs/dataset/auditoria-dataset.md`; modelo: `docs/modelo/seleccion-modelo.md`; optimización: `docs/optimizacion/formulacion.md`; entorno: `docs/entorno/entorno.md`.
