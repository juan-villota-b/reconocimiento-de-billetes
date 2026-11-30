# Hallazgos que corrigen o precisan el `resumen.md`

**Fecha:** 2026-11-28.
**Regla:** el `resumen.md` se conserva sin modificar. Este documento registra únicamente los puntos en los que la verificación directa contradice o precisa el texto original, con la evidencia que lo respalda.

---

## 1. Tabla de correcciones

| # | Afirmación del `resumen.md` | Realidad verificada | Evidencia | Acción |
|---:|---|---|---|---|
| 1 | “Almacenamiento NVMe” (hardware objetivo) | **No hay NVMe ni eMMC.** El rootfs está en una **microSD de 29.14 GiB** (`SD32G`, SDR104, 4 bits, 150 MHz), con 20 GiB libres y ~68 MB/s de lectura. | `hardware.md` §5; `evidence/hardware/raw_audit_*.txt`; `lsblk`, `/sys/block/mmcblk1/device/*` | Corregir el plan; no asumir NVMe. |
| 2 | “RAM disponible: 4 GB” | **3.76 GiB** (`MemTotal 3.940.856 kB`); ~2.2 GiB disponibles con contenedores, ~2.9 GiB sin ellos. | `hardware.md` §4; `free -h`, `/proc/meminfo` | Usar 3.76 GiB en el diseño. |
| 3 | “SoC Allwinner T527” + device tree | El DT reporta `allwinner,a523` / `arm,sun55iw3p1`; la topología (4×1.416 + 4×1.8 GHz) y la NPU VIP9000 corresponden al **T527**. `a523` es el DTSI de familia. | `hardware.md` §2–3; `/proc/device-tree/*`, `lscpu`, `dmesg` | Mantener T527 como modelo comercial, aclarar la nomenclatura. |
| 4 | “NPU integrada, que no será obligatoria” | La NPU **existe y el driver `vipcore` está activo**: `/dev/vipcore` (major 199), IRQ 109, VIP9000 VF3 a 696 MHz. **No hay toolchain** AWNN/ACUITY y el driver reporta **solo 4 MB de página**. | `hardware.md` §8.2; `dmesg`, `ls -l /dev/vipcore`, `modinfo vipcore` | Dejarla fuera del plan base; documentarla como fase 2. |
| 5 | “El dataset contiene imágenes individuales: un billete por imagen” | 14.127 imágenes tienen 1 instancia, pero **177 tienen 2 y 24 tienen 3** (201 imágenes multi-instancia). Además hay **963 labels sin imagen**. | `docs/dataset/auditoria-dataset.md` §5; `results/dataset_audit/summary.json` | Reportar la limitación; no afirmar que es estrictamente 1:1. |
| 6 | “Comprobar que las etiquetas sean de detección (clase y coordenadas)” | **No lo son puras:** 7.770 instancias son cajas de 4 coordenadas y **7.692 son polígonos** de segmentación. El export es `v3i` (instance segmentation). | `docs/dataset/auditoria-dataset.md` §4; `results/dataset_audit/summary.json` | Convertir polígonos a cajas en el derivado. |
| 7 | “Partición inicial 70/15/15” | El original no tiene `test`; el train/valid es 93.7/6.3. El derivado se reconstruyó 68.9/15.4/15.7 por grupos. | `dataset/billetes_det_v1/stats.json`; `docs/dataset/auditoria-dataset.md` §6 | Usar el derivado; no el split original. |
| 8 | “YOLOv8s como candidato inicial, YOLOv8n como fallback” | **YOLOv8n medido: 396 ms FP32 (2.5 FPS)**; YOLOv8s sería ~1.3 s (3.3× GFLOPs). La poda+INT8 de v8n baja a 210 ms (4.76 FPS). | `hardware.md` §12; `docs/modelo/seleccion-modelo.md` §4, §7 | **YOLOv8n como base**; v8s solo referencia. |
| 9 | “El entrenamiento en CPU es viable, pero puede ser lento” | Piloto: **2:06 por época** para 600 imágenes a 640, batch 8. Extrapolado a 9.833 imágenes: **~35 min/época**; 100 épocas ≈ 58 h. | `docs/entorno/entorno.md` §6; `runs/detect/experiments/pilot/` | Limitar épocas, usar subconjunto o Kaggle T4. |
| 10 | “La NPU se deja como posible extensión” | Cierto, pero con más matices: hay driver, no SDK; 4 MB de página; el postprocesamiento DFL/NMS suele quedarse en CPU. | `hardware.md` §8.2 | Fase 2 condicionada a SDK y validación. |
| 11 | “Red local por SSH/SCP” | El enlace Ethernet negocia **100 Mb/s**, no 1 Gb/s. Tailscale funciona. | `hardware.md` §7; `/sys/class/net/eth0/speed` | Tener en cuenta para copias grandes. |
| 12 | “Temperatura y condiciones de benchmark” | La placa alcanza **80–83 °C** en 100 inferencias y el p99 se dispara; no hay ventilador. | `hardware.md` §10, §12; `evidence/figures/temperatura_benchmark.png` | Añadir refrigeración y fijar protocolo térmico. |
| 13 | “INT8 puede reducir el almacenamiento pero no garantiza latencia” | En la placa **sí acelera**: 396→229 ms (FP32→INT8) y 330→210 ms (podado→podado+INT8). En el PC x86, en cambio, INT8 fue más lento. | `hardware.md` §12; `results/pi_bench/all_runs.csv` | Medir siempre en la placa; no extrapolar desde x86. |
| 14 | “La poda estructurada debe reconstruir capas dependientes” | Cierto, y en YOLOv8 requiere el parche `C2f_v2`; sin él, DepGraph no poda nada (0 reducción). | `docs/modelo/seleccion-modelo.md` §3.3; `results/toolchain/pruning_test.json` | Mantener el parche en el pipeline. |
| 15 | “FP16 podrá evaluarse como comparación de tamaño” | Cierto; en ORT CPU **no acelera** y puede añadir casts. | `docs/optimizacion/formulacion.md` §5.5 | Mantenerlo solo como comparación de tamaño. |
| 16 | “INT16” no estaba en el plan base; el usuario pidió evaluarlo | En ORT CPU **no es un camino de convolución general**: `QLinearConv` solo admite 8 bits; int16 es almacenamiento/dequantización. | `docs/optimizacion/formulacion.md` §5.5 | No usarlo como estrategia principal; documentarlo. |
| 17 | Clases 4=20.000 y 5=2.000 (lectura visual inicial) | **Invertidas.** La clase 4 es el billete azul de **2.000** (Débora Arango); la clase 5 es el naranja de **20.000** (Alfonso López). La foto real de un 20.000 se predijo como clase 5 y el recorte lo confirmó (0.92). | `docs/dataset/auditoria-dataset.md` §3; `docs/modelo/ficha-baseline.md` §1; Banco de la República | Corregir `data.yaml`, checkpoint y docs; **sin reentrenar**. |
| 18 | El modelo generaliza a escenas reales | En una foto de escritorio el 20.000 (≈6 % del área) se confundió con 5.000; al recortarlo se reconoció como 20.000 (0.92). Una servilleta se detectó como 5.000 (0.34). | `docs/modelo/ficha-baseline.md` §7 | Acercar/recortar en la demo; reentrenar con escenas/multi-billete queda para después. |

---

## 2. Lo que el `resumen.md` acierta y se mantiene

- El objeto de investigación es reducir el costo de inferencia y medirlo en hardware real, no construir un producto.
- La poda estructurada de canales es la técnica principal; la no estructurada no reduce latencia en kernels densos.
- La cuantización PTQ INT8 es el experimento principal; QAT queda fuera del plan base.
- El dataset es de un billete por imagen en su mayoría; la generalización a varios billetes es una prueba aparte.
- El test debe reservarse y no usarse para seleccionar candidatos.
- El entrenamiento es CPU-only en el PC; la nube no es obligatoria.
- La NPU no es obligatoria en la primera versión.
- El protocolo de medición (warmup, 100 runs, mediana/p95, RAM, temperatura) es correcto.
- La tabla de resultados comparativos (original, podado, INT8, podado+INT8, FP16) es la adecuada.

---

## 3. Implicaciones para el plan

1. **Hardware:** el plan se diseña para 3.76 GiB de RAM, microSD y CPU; no para NVMe.
2. **Modelo:** YOLOv8n, no YOLOv8s, salvo que la precisión no alcance.
3. **Dataset:** usar `billetes_det_v1` (detección, splits agrupados), no el export original tal cual.
4. **Entrenamiento:** presupuesto de tiempo realista; Kaggle T4 como válvula de escape.
5. **Benchmark:** refrigeración y protocolo térmico obligatorios; no comparar corridas a distintas temperaturas.
6. **NPU:** fase 2, no plan base; no prometer resultados.
7. **INT8:** medir; la ganancia existe en esta placa, pero no se puede extrapolar desde el PC.

---

## 4. Archivos afectados

- `plan.md`: incorpora las correcciones.
- `hardware.md`: auditoría completa.
- `docs/dataset/auditoria-dataset.md`: auditoría del dataset.
- `docs/modelo/seleccion-modelo.md`: decisión YOLOv8n.
- `docs/optimizacion/formulacion.md`: INT8/INT16/FP16.
- `docs/entorno/entorno.md`: entrenamiento CPU/Kaggle.
- `docs/estado-tareas.md`: estado y pendientes.
