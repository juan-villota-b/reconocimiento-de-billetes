# Auditoría de hardware — Orange Pi 4A (`orange-server`)

**Fecha de auditoría:** 2026-11-28, 02:10–02:46 (UTC−05:00).
**Acceso:** SSH como `david@orange-server` (Tailscale `100.72.209.43`), con `sudo` para lectura privilegiada.
**Alcance:** inspección de solo lectura del hardware, el sistema operativo, los servicios y los contenedores. Las únicas acciones con estado fueron las pruebas de benchmark y la detención temporal de los contenedores, documentadas en la §14.
**Evidencia cruda:** `evidence/hardware/raw_audit_20261128_0212.txt`, `evidence/hardware/sudo_readonly_audit.txt`, `evidence/hardware/extra_facts.txt`, `evidence/hardware/npu_docker_detail.txt`, `results/pi_bench/`.

> Convención: **[H]** hecho verificado directamente en el equipo; **[I]** interpretación técnica derivada de los hechos; **[N]** no verificable con los medios disponibles.

---

## 1. Resumen ejecutivo

1. **La placa es una Orange Pi 4A real**, board `orangepi4a`, familia `sun55iw3`, imagen Orange Pi Debian 12 (bookworm) versión 1.0.4, kernel vendor `5.15.147-sun55iw3` aarch64 [H].
2. **El SoC reporta `allwinner,a523` / `arm,sun55iw3p1`** en el device tree, pero la topología real (4×A55 a 1.416 GHz + 4×A55 a 1.8 GHz) y la NPU VIP9000 corresponden al **Allwinner T527**; `a523` es el nombre del DTSI de familia, no el modelo comercial [H/I]. Ver §3.
3. **RAM real: 3.76 GiB** (`MemTotal 3.940.856 kB`), no 4 GiB exactos. Con los contenedores activos quedaban ~2.2 GiB disponibles; con ellos detenidos, ~2.9 GiB [H].
4. **Almacenamiento: una microSD de 29.14 GiB** (`SD32G`, SDR104, 4 bits, 150 MHz), con 28.8 GiB en ext4 y ~20 GiB libres. **No hay NVMe ni eMMC**: `mmcblk0` está apagado y solo existe `mmcblk1` (SD). Esto contradice el `resumen.md`, que asumía NVMe [H].
5. **CPU:** 8× Cortex-A55 r2p0 en dos clústeres: `policy0` (CPU 0–3) hasta 1.416 GHz y `policy4` (CPU 4–7) hasta 1.800 GHz; governor `ondemand`; flags `asimddp`, `asimdhp`, `fphp`; **sin `i8mm`** [H].
6. **GPU:** Mali-G57 (Valhall) con `panfrost`, `renderD128`, 150–696 MHz; **sin OpenCL** (no hay `clinfo` instalado, ni ICD en `/etc/OpenCL/vendors`) [H].
7. **NPU:** está presente y el driver está enlazado: `7122000.npu`, driver `vipcore` de VeriSilicon v1.13.0.0, `/dev/vipcore` (major 199), IRQ 109, VIP9000 VF3 a 696 MHz. El driver reporta **solo 4 MB de memoria de página** para la NPU, una limitación importante. No hay toolchain AWNN/ACUITY instalado [H].
8. **Red:** Ethernet `eth0` a **100 Mb/s** (no 1 Gb/s), IP `192.168.0.240/24`; Tailscale `100.72.209.43`; WiFi `wlan0` desconectado. Puertos: 22, 80 (Caddy), 8443 (Tailscale Funnel), 8002/8003 en loopback [H].
9. **Docker:** 29.10.0, 3 contenedores sanos (`tam-db`, `tam-rag`, `tam-labs`), 19 imágenes (1.84 GB), 2.6 GB de build cache, sin volúmenes nombrados; límites de CPU/RAM por contenedor [H].
10. **Benchmark real de YOLOv8n 640×640, batch 1, ONNX Runtime 1.32.0:** FP32 396 ms (2.52 FPS), podado 10 % 330 ms (3.03 FPS), INT8 229 ms (4.37 FPS), podado+INT8 210 ms (4.76 FPS), con 8 hilos. RSS pico 121–128 MB. La placa alcanza **80–83 °C** y muestra throttling; sin ventilación, el p95 se degrada [H]. Ver §13.

**Conclusión para el proyecto [I]:** la CPU ARM es viable para una demo de video a baja cadencia (≈2–5 FPS de modelo, menos con pre/post). La poda y la cuantización INT8 sí reducen la latencia en esta placa. La NPU es una extensión real pero no está lista para el plan base: falta toolchain, memoria y validación. El almacenamiento es una microSD lenta y la refrigeración es un riesgo de reproducibilidad.

---

## 2. Ficha de identificación

| Campo | Valor observado | Comando / fuente |
|---|---|---|
| Hostname | `orange-server` | `hostnamectl` |
| Board | `orangepi4a` / `OPI 4A` | `/etc/orangepi-release` |
| Familia | `sun55iw3` | `/etc/orangepi-release` |
| Imagen | Orange Pi Debian 12, `VERSION=1.0.4`, `IMAGE_TYPE=user-built`, commit `b1993c9-dirty` | `/etc/orangepi-release` |
| SoC (device tree) | `sun55iw3`; compatible `allwinner,a523`, `arm,sun55iw3p1` | `/proc/device-tree/model`, `/proc/device-tree/compatible` |
| SoC comercial | Allwinner T527 (8×A55 + NPU VIP9000) | topología + NPU + fuente del fabricante |
| Arquitectura | `aarch64`, little endian | `uname -a`, `lscpu` |
| Kernel | `5.15.147-sun55iw3 #1.0.4 SMP PREEMPT Tue Apr 8 22:49:48 CST 2025` | `uname -a` |
| Distribución | Debian GNU/Linux 12 (bookworm) | `/etc/os-release` |
| Uptime | 2 días 7 h en la auditoría | `uptime` |
| Zona horaria | UTC−05:00 | `date -Is` |

**Sobre `a523` vs `T527` [H/I].** El device tree declara `allwinner,a523` porque el DTSI de familia se llama `sun55i-a523.dtsi`; la placa concreta es una Orange Pi 4A con T527. La evidencia local que apoya T527 es: (a) los dos clústeres a 1.416/1.800 GHz, que coinciden con el T527 y no con el A523 de 2.0 GHz; (b) la NPU VIP9000 de 2 TOPS, que el A523 no integra; (c) la release de Orange Pi declara `BOARD=orangepi4a`. **[N]** No se pudo verificar el SKU exacto (T527M02 con NPU vs T527M00 sin NPU) ni el eFuse; el nodo NPU existe y el driver se enlaza, lo que es evidencia fuerte de que el bloque está presente.

---

## 3. CPU

### 3.1 Topología y frecuencias

```text
Architecture:        aarch64
CPU(s):              8
On-line CPU(s):      0-7
Vendor ID:           ARM
Model name:          Cortex-A55
Model:               0
Thread(s) per core:  1
Core(s) per cluster: 4
Cluster(s):          2
Stepping:            r2p0
CPU max MHz:         1800.0000
CPU min MHz:         408.0000
Flags:               fp asimd aes pmull sha1 sha2 crc32 atomics fphp asimdhp
                     cpuid asimdrdm lrcpc dcpop asimddp
```

| Clúster | CPUs | Driver | Governor | Mín | Máx | Observado en carga |
|---|---|---|---:|---:|---:|---:|
| `policy0` | 0–3 | `cpufreq-dt` | `ondemand` | 408 MHz | 1.416 GHz | 1.416 GHz |
| `policy4` | 4–7 | `cpufreq-dt` | `ondemand` | 408 MHz | 1.800 GHz | 1.800 GHz (baja a 1.68 GHz con calor) |

- **Hecho [H]:** los dos clústeres no son simétricos en frecuencia. El clúster 4–7 es ~27 % más rápido en pico.
- **Hecho [H]:** `asimddp` está presente (dot product INT8); `i8mm` **no**. ONNX Runtime usará kernels INT8 basados en `sdot`/`udot`, no en `smmla`/`ummla`.
- **Hecho [H]:** `asimdhp`/`fphp` están presentes (aritmética FP16), pero el CPU EP de ONNX Runtime no acelera operadores FP16 generales; el hardware no implica que el runtime lo use.
- **Hecho [H]:** el kernel no expone tamaños de caché en `/sys/devices/system/cpu/cpu0/cache/` (`lscpu -C` no los reporta). **No se pudieron verificar las cachés L1/L2/L3** por esta vía; se documenta como limitación.
- **Interpretación [I]:** para latencia de un solo proceso conviene medir 4 hilos en el clúster 4–7 y 8 hilos en 0–7; para throughput agregado, 8 hilos. La medición de §13 confirma que 8 hilos da menor latencia mediana, pero calienta más y tiene peor p95.

### 3.2 Capacidades relevantes

| Capacidad | Estado | Implicación |
|---|---|---|
| NEON / ASIMD | Sí | Base de todos los kernels |
| Dot product (`asimddp`) | Sí | INT8 UDOT/SDOT disponible |
| I8MM | No | Sin `smmla`; el pico INT8 es menor |
| FP16 aritmético (`asimdhp`, `fphp`) | Sí | El hardware puede, el runtime CPU no lo explota |
| AES/SHA/CRC | Sí | No relevante para inferencia |
| Virtualización | No comprobada | No se usa |

---

## 4. Memoria

```text
               total        used        free      shared  buff/cache   available
Mem:           3.8Gi       1.6Gi        81Mi       212Mi       2.3Gi       2.2Gi
Swap:          1.9Gi        68Mi       1.8Gi
```

| Métrica | Valor | Fuente |
|---|---:|---|
| `MemTotal` | 3.940.856 kB ≈ 3.76 GiB | `/proc/meminfo` |
| `MemAvailable` (con contenedores) | ~2.28 GiB | `/proc/meminfo` |
| `MemAvailable` (contenedores detenidos) | ~2.89 GiB | medición propia |
| Swap | zram0, 1.970.424 kB ≈ 1.88 GiB, prioridad 5 | `/proc/swaps` |
| `/var/log` | zram1, 50 MiB | `lsblk` |
| `/tmp` | tmpfs, 1.9 GiB (consume RAM) | `df -h` |
| `vm.swappiness` | 100 | `/proc/sys/vm/swappiness` |
| `overcommit_memory` | 0 | `/proc/sys/vm/overcommit_memory` |
| Docker `MemTotal` | 4.035.436.544 B ≈ 3.76 GiB | `docker info` |

- **Hecho [H]:** el swap es zram (compresión en RAM), no disco. Esto evita desgaste de la microSD, pero compite por CPU y RAM.
- **Hecho [H]:** `/tmp` es tmpfs de 1.9 GiB. **No se deben copiar modelos o datasets a `/tmp`** durante benchmarks: infla el RSS y compite con el modelo.
- **Hecho [H]:** con los 3 contenedores activos, el uso base era ~1.6 GiB y quedaban ~2.2 GiB disponibles. Al detenerlos, el uso bajó a ~0.95 GiB y quedaron ~2.9 GiB.
- **Interpretación [I]:** 3.76 GiB son suficientes para YOLOv8n/s a batch 1 (RSS medido 121–128 MB) y para el pipeline de cámara. No hay margen para entrenar en la placa ni para varios modelos cargados a la vez.

---

## 5. Almacenamiento

### 5.1 Unidad real

```text
NAME         SIZE TYPE FSTYPE MOUNTPOINTS
mtdblock0     16M disk
mmcblk1     29.1G disk
`-mmcblk1p1 28.8G part ext4   /
zram0        1.9G disk [SWAP]
zram1         50M disk /var/log
```

| Campo | Valor | Fuente |
|---|---|---|
| Dispositivo raíz | `/dev/mmcblk1p1` | `findmnt /` |
| Tipo | `SD` (microSD), no eMMC | `/sys/block/mmcblk1/device/type` |
| Nombre CID | `SD32G` | `/sys/block/mmcblk1/device/name` |
| Fabricante OEM | `manfid=0x00009f`, `oemid=0x5449` | sysfs |
| Fecha | `04/2023` | sysfs |
| Capacidad | 61.120.512 sectores = 29.14 GiB | `fdisk -l` |
| Partición | 1 sola, ext4, 28.8 GiB | `fdisk -l`, `lsblk` |
| Uso | 8.4 GiB usados, 20 GiB libres (30 %) | `df -hT` |
| Bus | SD UHS SDR104, 4 bits, 150 MHz, 1.8 V | `/sys/kernel/debug/mmc1/ios` |
| Lectura directa | **67.9 MB/s** (256 MiB, `iflag=direct`) | `dd` |
| eMMC | **No hay** (`mmcblk0` apagado) | `lsblk`, `/sys/kernel/debug/mmc0/ios` |
| NVMe | **No hay** (`lsblk` no muestra `nvme*`) | `lsblk` |
| SPI flash | 16 MiB (`mtdblock0`) | `lsblk` |

- **Hecho [H]:** el `resumen.md` dice “almacenamiento NVMe”; la unidad real **no tiene NVMe**. Es una microSD de 32 GB.
- **Hecho [H]:** la lectura secuencial es 67.9 MB/s; la latencia de acceso aleatorio de una microSD es muy superior a la de un SSD. La carga en frío del modelo puede tardar cientos de ms; en régimen estable el modelo está en page cache.
- **Hecho [H]:** `/var/log` está en zram y el swap es zram, lo que reduce escrituras en la SD. Aun así, evitar checkpoints y logs grandes en la SD.
- **Interpretación [I]:** 20 GB libres son suficientes para el dataset derivado (~565 MB), modelos (decenas de MB), resultados y evidencia. No se debe alojar el dataset completo de entrenamiento en la placa; el entrenamiento va en el PC.

### 5.2 Implicaciones para benchmarks

- Mantener los `.onnx` en ext4, no en `/tmp`.
- Medir la carga del modelo por separado de la inferencia.
- No usar `drop_caches` salvo que se quiera medir cache fría explícitamente.
- La microSD no es un cuello de botella en régimen estable si el modelo cabe en page cache (13 MB), pero sí en el arranque y en la primera inferencia.

---

## 6. Sistema operativo y software base

| Componente | Versión / estado |
|---|---|
| Distribución | Debian GNU/Linux 12 (bookworm) |
| Kernel | 5.15.147-sun55iw3, build #1.0.4, SMP PREEMPT, aarch64 |
| Orange Pi release | 1.0.4, `BOARD=orangepi4a`, `LINUXFAMILY=sun55iw3`, `IMAGE_TYPE=user-built` |
| Python | 3.11.2 |
| pip | 23.x del sistema (no se instaló nada global) |
| gcc | 12.2.0 |
| cmake | No instalado |
| Docker | 29.10.0 |
| containerd | Activo |
| Tailscale | 1.104.7 (nodo `orange-server`) |
| Caddy | Activo, puerto 80 |
| systemd | Sin unidades fallidas |

**Paquetes Python del sistema [H]:** no hay `numpy`, `cv2`, `onnx`, `onnxruntime`, `torch`, `ultralytics`, `PIL` ni `psutil`. Durante esta preparación se creó un entorno aislado en `/home/david/onnx-bench/venv` con `onnxruntime==1.32.0`, `numpy` y `psutil`; **no** se instaló Torch ni Ultralytics en la placa. Ver `docs/entorno/entorno.md`.

---

## 7. Red

### 7.1 Interfaces

| Interfaz | Estado | Dirección | Notas |
|---|---|---|---|
| `eth0` | UP | `192.168.0.240/24` | Ethernet, **100 Mb/s full duplex**, MTU 1500, MAC `7a:15:b2:1a:e7:9f` |
| `tailscale0` | UP | `100.72.209.43/32`, `fd7a:115c:a1e0::8638:d12e` | VPN Tailscale |
| `wlan0` | DORMANT | — | WiFi desconectado, MAC `28:2d:06:38:4e:26` |
| `docker0` | DOWN | `172.17.0.1/16` | Bridge Docker sin uso |
| `br-3fa393d24246` | DOWN | `172.18.0.1/16` | Red `tam-labs_default` |
| `br-b9ba9dc03144` | UP | `172.19.0.1/16` | Red `tam-labs_tamnet` |

- **Hecho [H]:** el enlace Ethernet negoció **100 Mb/s**, no 1 Gb/s. Puede ser el cable, el switch o el router. Para transferir el dataset (565 MB) supone ~45 s teóricos; para el modelo (13 MB), ~1 s. No es un problema para el proyecto, pero sí para copias grandes.
- **Hecho [H]:** la ruta por defecto es `192.168.0.1` por `eth0`; Tailscale funciona.
- **Hecho [H]:** la IP LAN es `192.168.0.240`, no `192.168.20.44` (esa era otra red/documentación antigua). El acceso estable es por `david@orange-server` (MagicDNS) o `david@100.72.209.43`.

### 7.2 Puertos en escucha

| Puerto | Interfaz | Servicio |
|---:|---|---|
| 22 | 0.0.0.0 / :: | SSH |
| 80 | * | Caddy |
| 8443 | `100.72.209.43%tailscale0` | Tailscale Funnel |
| 8002 | 127.0.0.1 | Servicio local (no identificado; no se tocó) |
| 8003 | 127.0.0.1 | `tam-labs` |
| 34932 | `100.72.209.43%tailscale0` | Servicio local de Tailscale/auxiliar |
| 8010 | interno del contenedor | `tam-rag` (no publicado al host) |
| 5432 | interno del contenedor | PostgreSQL |

- **Hecho [H]:** `tam-rag` está sano dentro de su contenedor, pero su puerto 8010 no está publicado al host; se accede a través de Caddy/Tailscale. No se modificó.
- **Hecho [H]:** el WiFi está desconectado; no se debe asumir conectividad inalámbrica.

---

## 8. Aceleradores

### 8.1 GPU Mali-G57

| Campo | Valor |
|---|---|
| DRM | `card0`, `card1`, `renderD128` |
| Driver | `panfrost` |
| Compatible | `arm,mali-valhall` |
| Dispositivo | `/soc@3000000/gpu@1800000` |
| devfreq | `150–696 MHz`, governor `simple_ondemand`, actual 696 MHz |
| OpenCL | **No**: no hay `clinfo` instalado, sin `/etc/OpenCL/vendors`, sin `libOpenCL` |

- **Hecho [H]:** la GPU existe y está gestionada por panfrost, pero **no hay stack OpenCL** instalado. No es una vía de inferencia utilizable sin construir Mesa Rusticl/OpenCL y validar el backend.
- **Hecho [H]:** no hay soporte CUDA (no aplica) ni ROCm.
- **Interpretación [I]:** la GPU no se usará en el plan base. Podría ser un experimento futuro con MNN/OpenCL, pero añade otra cadena de integración.

### 8.2 NPU VIP9000

| Campo | Valor |
|---|---|
| Nodo DT | `/soc@3000000/npu@7122000`, compatible `allwinner,npu` |
| Driver | `vipcore` (VeriSilicon), versión `1.13.0.0-AW-2023-01-09` |
| Módulo | `/lib/modules/5.15.147-sun55iw3/kernel/bsp/drivers/npu/aw_nna_vip/vipcore.ko` |
| Dispositivo | `/dev/vipcore`, major 199, minor 0, permisos `crw-rw-rw-` |
| IRQ | 109 (`vipcore_0`), 0 interrupciones en la auditoría |
| Frecuencia | 696 MHz (`NPU Use VF3, use freq 696`) |
| Voltaje | 1.0 V |
| Memoria de página | `allocate page for video memory, size: 0x2000000` (32 MB); el driver reporta `only can allocate 4M byte from page`, `vip_memsize=0x400000` (4 MB) |
| Toolchain | **No instalado**: no hay AWNN, ACUITY, `*.nb`, `viplite` en el sistema |
| Uso actual | 0 interrupciones; no hay proceso usando la NPU |

- **Hecho [H]:** la NPU **sí está presente y el driver está enlazado**; no es un nodo muerto. Una primera pasada sin privilegios no podía leer `dmesg` ni listar el nodo; la evidencia definitiva es `ls -l /dev/vipcore` y `/proc/devices` (major 199).
- **Hecho [H]:** el driver reserva solo 4 MB de memoria de página contiguous. No se sabe si el resto de la memoria se asigna por dma-buf en tiempo de ejecución; el log es explícito en que la página es de 4 MB. **Esto limita el tamaño de los tensores/weights que la NPU puede mantener en esa región** y exige validación antes de asumir que un YOLO completo cabe.
- **Hecho [H]:** no hay toolchain de conversión instalado. Para usar la NPU haría falta AWNN/ACUITY, convertir ONNX a NBG (target VIP9000NANOSI_PLUS), recortar el postprocesamiento y validar la cuantización.
- **Interpretación [I]:** la NPU es una **extensión real pero fuera del alcance inicial**. El plan base se queda en CPU/ONNX Runtime; la NPU se documenta como fase 2 condicionada a conseguir el SDK y a validar la memoria.

### 8.3 VPU Cedar

| Campo | Valor |
|---|---|
| Nodo | `/dev/cedar_dev` (major 150) |
| Driver | `cedar` / VPU Allwinner |
| Uso | Decodificación de video por hardware |
| Relevancia | Útil para la cámara/video, no para inferencia |

- **Hecho [H]:** el VPU existe; no se usó en esta fase.

---

## 9. Periféricos e interfaces

| Recurso | Estado | Relevancia |
|---|---|---|
| Cámara MIPI `imx219` | Driver cargado, I2C `0-0010`, `video0`/`video8`, `media0`; `video0` es `root:video` 660 y `david` no está en `video` | Posible cámara de la demo; captura no validada |
| Cámara MIPI `ov13850` | Driver cargado, I2C `3-0010` | Alternativa |
| USB | Hub Terminus 4 puertos, sin cámara USB conectada | Se puede conectar una webcam USB |
| UART | `serial-getty@ttyAS0` activo; `/dev/ttyS*` no listados | Consola serie |
| I2C | `i2c-0`, `i2c-3`, `i2c-6`, `i2c-31`; EEPROM `24c16`, PMIC `axp2202`, `axp1530` | Sensores/PMIC |
| GPIO | `gpiochip0`, `gpiochip1` | Control externo |
| SPI | No se listan `spidev` | — |
| HDMI | `card0-HDMI-A-1` | Salida local |
| Audio | `sunxi-drm`, codec | No relevante |
| PCIe | Bridge Synopsys USB3/PCIe, sin NVMe | No hay disco PCIe |
| Alimentación | PMIC AXP2202, USB presente, límite 2500 mA, temp 35–52 °C | Alimentación por USB-C |

- **Hecho [H]:** `v4l2-ctl --list-devices` lista `sunxi-vin` con `/dev/video0` y `/dev/video8`, más `media0`. No se capturó video ni se validó la cámara en esta fase.
- **Hecho [H] (2026-11-28):** `/dev/video0` y `/dev/video8` son `root:video` con modo 660; `david` está en `david,sudo,docker`, no en `video`. `v4l2-ctl --list-devices` falla con `Permission denied` sin sudo. Para habilitar la captura: `sudo usermod -aG video david`, cerrar y volver a abrir sesión; luego `v4l2-ctl --list-devices` y `v4l2-ctl -d /dev/video0 --list-formats-ext`.
- **Hecho [H]:** no hay `/dev/ttyUSB*` ni `/dev/ttyACM*` conectados.
- **Interpretación [I]:** para la demo final se puede usar una cámara MIPI (si el driver y el pipeline funcionan) o una webcam USB. La validación de captura queda pendiente y es un riesgo de integración.

---

## 10. Térmica y energía

### 10.1 Zonas y límites

| Zona | Tipo | Reposo | Carga (100 inferencias) |
|---|---|---:|---:|
| `thermal_zone0` | `cpul_thermal_zone` | 47.7 °C | 80.0 °C |
| `thermal_zone1` | `cpub_thermal_zone` | 47.1 °C | 78.7 °C |
| `thermal_zone2` | `gpu_thermal_zone` | 45.9 °C | 73.0 °C |
| `thermal_zone3` | `npu_thermal_zone` | 45.9 °C | 73.0 °C |
| `thermal_zone4` | `ddr_thermal_zone` | 47.6 °C | 79.4 °C |
| `thermal_zone5` | `axp2202-usb` | 34.6 °C | 47.3 °C |

- **Hecho [H]:** dos cooling devices: `cpufreq-cpu0` (max 8) y `cpufreq-cpu4` (max 9). El throttling se hace bajando frecuencia, no con ventilador.
- **Hecho [H]:** en la corrida limpia de 100 inferencias, la temperatura subió de ~52 °C a ~80 °C en ~40 s; en la corrida del modelo podado+INT8 llegó a 82.7 °C y `policy4` bajó de 1.8 a 1.68 GHz.
- **Hecho [H]:** no se detecta un ventilador ni control de fan en sysfs. La placa depende de disipación pasiva.
- **Interpretación [I]:** sin un disipador/ventilador adecuado, el benchmark sostenido no es reproducible: el p95 y el p99 se degradan por throttling. Para la demo y para la comparación final hay que **fijar el estado térmico** (temperatura base, tiempo de enfriamiento) y reportar temperatura/frecuencia. Un ventilador USB o un disipador mejoran la estabilidad; no se instaló ninguno en esta fase.

### 10.2 Energía

- PMIC AXP2202, entrada USB, `INPUT_CURRENT_LIMIT=2500` mA, `ONLINE=1`, `VOLTAGE_NOW=0` (no reporta voltaje útil), temperatura 35–52 °C.
- **Hecho [H]:** no hay batería; la placa se alimenta por USB-C.
- **Interpretación [I]:** la alimentación es suficiente para la placa, pero un hub USB con cámara y WiFi puede acercarse al límite. Para la demo, usar una fuente estable y evitar periféricos innecesarios.

---

## 11. Docker y servicios

### 11.1 Motor y estado

| Campo | Valor |
|---|---|
| Versión | 29.10.0 |
| Driver | `overlayfs` |
| Root | `/var/lib/docker` |
| CPUs visibles | 8 |
| Memoria total | 4.035.436.544 B ≈ 3.76 GiB |
| Contenedores | 3 (todos running, healthy) |
| Imágenes | 19 (1.841 GB) |
| Build cache | 2.613 GB (1.551 GB reclamable) |
| Volúmenes nombrados | 0 |
| Redes | `bridge`, `host`, `none`, `tam-labs_default`, `tam-labs_tamnet` |
| Proyecto compose | `tam-labs`, `/srv/apps/tam-labs/compose.yaml` |

### 11.2 Contenedores

| Nombre | Imagen | Estado | Límites | Uso observado | Puertos |
|---|---|---|---:|---|---|
| `tam-db` | `pgvector/pgvector:pg17` | Up 33 h (healthy) | 1.0 CPU / 512 MB | 184 MB, 0.00 % CPU | 5432 interno |
| `tam-rag` | `tam-rag:1.5.0` | Up 31 h (healthy) | 1.5 CPU / 768 MB | 507 MB, 0.04–0.08 % CPU | 8010 interno |
| `tam-labs` | `tam-labs:1.4.5` | Up 32 h (healthy) | 1.5 CPU / 256 MB | 10–11 MB, 0.00 % CPU | `127.0.0.1:8003` |

- **Hecho [H]:** los tres tienen `restart=unless-stopped` y healthchecks. `tam-db` y `tam-rag` usan bind mounts a `/srv/apps/tam-labs/pgdata` y `/srv/apps/tam-labs/data`; `tam-labs` no monta datos.
- **Hecho [H]:** el proyecto compose se llama `tam-labs`; los archivos `db.env`, `rag.env`, `backups/` son root-only (600/700). Por eso `docker compose up -d` como `david` falla con `permission denied`; hay que usar `sudo`.
- **Hecho [H]:** el uso conjunto es ~700 MB de RAM y cuotas de 4 CPUs (1.0+1.5+1.5). En reposo el CPU es ~0.1 %, pero la memoria y las cuotas condicionan cualquier benchmark.
- **Hecho [H]:** no hay volúmenes Docker nombrados; los datos persistentes están en bind mounts. **No borrar** `pgdata/` ni `data/`.

### 11.3 Otros servicios

`avahi-daemon`, `caddy`, `chrony`, `containerd`, `cron`, `dbus`, `docker`, `getty@tty1`, `haveged`, `NetworkManager`, `orangepi-status`, `rsyslog`, `serial-getty@ttyAS0`, `ssh`, `systemd-*`, `tailscaled`, `unattended-upgrades`, `user@1001`, `vnstat`, `wpa_supplicant`. Sin unidades fallidas.

- **Hecho [H]:** `orangepi-status` consume ~264 MB RSS y 1.6 % CPU. Es un servicio propio de la placa; no se tocó. Si se necesita liberar RAM, es un candidato a detener temporalmente, pero no es necesario para el benchmark (RSS del modelo ~128 MB).

---

## 12. Benchmark de inferencia en la placa

### 12.1 Modelos y protocolo

- Modelos: `yolov8n.onnx` (COCO, 80 clases, 12.85 MB) y su versión podada al 10 % de canales (`yolov8n_pruned10.onnx`, 10.35 MB), más las versiones INT8 QDQ (3.60 MB y 2.97 MB).
- Runtime: ONNX Runtime 1.32.0, CPU Execution Provider, `ORT_ENABLE_ALL`, batch 1, entrada 640×640 FP32, NCHW, valores aleatorios fijos (semilla 0). **No incluye preprocesamiento, NMS ni postprocesamiento.**
- Protocolo: 20 inferencias de calentamiento, 100 mediciones, mediana/p95/p99, RSS pico (`ru_maxrss`), temperatura y frecuencia antes/después, `load average`.
- Configuraciones: 8 hilos en CPU 0–7 y 4 hilos en el clúster rápido 4–7. Se probó también 4 hilos en el clúster lento 0–3 (solo en la primera corrida).
- Corrida "limpia": se detuvieron temporalmente los 3 contenedores, se enfrió 120 s hasta ~50 °C y se midió; luego se restauraron. Ver §14.

### 12.2 Resultados (8 hilos, 0–7)

| Modelo | Tamaño | Latencia mediana | p95 | p99 | FPS (modelo) | RSS pico | Temp. máx. |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n FP32 | 12.85 MB | **396.5 ms** | 464.1 ms | 807.6 ms | 2.52 | 128.4 MB | 80.0 °C |
| Podado 10 % FP32 | 10.35 MB | **330.2 ms** | 342.4 ms | 540.2 ms | 3.03 | 121.3 MB | 82.7 °C |
| YOLOv8n INT8 | 3.60 MB | **229.0 ms** | 308.9 ms | 393.4 ms | 4.37 | 134.4 MB | 78.3 °C |
| Podado 10 % + INT8 | 2.97 MB | **210.0 ms** | 330.2 ms | 530.7 ms | 4.76 | 128.1 MB | 81.6 °C |

### 12.3 Resultados (4 hilos, clúster rápido 4–7)

| Modelo | Latencia mediana | p95 | FPS | RSS pico | Temp. máx. |
|---|---:|---:|---:|---:|---:|
| YOLOv8n FP32 | 521.9 ms | 523.9 ms | 1.92 | 128.0 MB | 75.5 °C |
| Podado 10 % FP32 | 440.6 ms | 449.1 ms | 2.27 | 121.1 MB | 77.9 °C |
| YOLOv8n INT8 | 272.6 ms | 280.0 ms | 3.67 | 134.5 MB | 75.1 °C |
| Podado 10 % + INT8 | 246.9 ms | 252.4 ms | 4.05 | 128.1 MB | 77.4 °C |

### 12.4 Lectura

- **La poda del 10 % de canales reduce ~16–17 % la latencia** (396→330 ms; 522→441 ms) y ~19.6 % los parámetros/MACs. La reducción de latencia es menor que la de MACs, como era de esperar.
- **INT8 sí acelera en la CPU A55:** 396→229 ms (−42 %) y 330→210 ms (−37 %). El hardware tiene `asimddp`; el runtime usa kernels dotprod. En el PC x86, en cambio, INT8 fue **más lento** que FP32 (51 ms vs 30 ms), lo que confirma que no se puede extrapolar desde el PC.
- **8 hilos gana en mediana y p95**, pero tiene peor cola y más calor: 396/464 ms vs 522/524 ms, p99 807 ms vs 537 ms y 80 °C vs 75.5 °C. Para latencia típica, 8 hilos; para cola estable y menos calor, 4 hilos en el clúster rápido.
- **El p99 de la corrida limpia es alto** (807 ms en FP32, 540 ms en podado, 530 ms en podado+INT8) por throttling y planificación. Con 4 hilos el p99 es mucho más estable (536 ms, 466 ms, 260 ms).
- **El RSS es bajo** (121–134 MB), muy por debajo de los 3.76 GiB. El límite no es la RAM, es la CPU y la térmica.
- **La latencia estimada en el informe de investigación (266 ms para YOLOv8n FP32) subestimó ~48 %**; la medición real es 396 ms. Esto justifica medir siempre en la placa.

### 12.5 Interpretación para el proyecto

- Un YOLOv8n INT8 podado a 210 ms permite ~4.8 FPS de modelo; con pre/post y cámara, la demo realista queda en **2–4 FPS**. Es suficiente para una demostración de conteo, no para video fluido.
- YOLOv8s sería ~3× más lento (extrapolado por GFLOPs); a 640×640 no es un objetivo de despliegue razonable en esta CPU. Se puede usar como referencia de precisión en el PC, no como modelo final.
- La resolución 640 es viable; bajarla a 416/320 reduciría latencia pero afectaría la detección de billetes pequeños y no comprime los pesos. Mantener 640 en la comparación principal.
- La NPU no se usó; si se consigue el SDK, el objetivo sería reducir la latencia sin cambiar la precisión, pero es una línea separada.

### 12.6 Modelo de billetes entrenado (2026-11-28)

Mismo protocolo que §12.1: contenedores detenidos, 120 s de enfriamiento entre bloques, 20 warmup + 100 runs, batch 1, ORT 1.32.0, entrada aleatoria 640×640. Modelo: YOLOv8n de 6 clases entrenado con `billetes_det_v1` (test mAP50-95 0.9341).

**8 hilos (CPU 0–7):**

| Modelo | Tamaño | Latencia mediana | p95 | FPS | RSS pico | Temp. máx. |
|---|---:|---:|---:|---:|---:|---:|
| Billetes FP32 | 12.78 MB | **376.3 ms** | 393.1 ms | 2.66 | 127.8 MB | 76.4 °C |
| Billetes INT8 (PTQ) | 3.58 MB | **220.4 ms** | 297.9 ms | 4.54 | 133.8 MB | 75.5 °C |
| Billetes podado 10 % FP32* | 10.27 MB | **318.7 ms** | 694.1 ms* | 3.14 | 119.4 MB | 78.3 °C |

**4 hilos (clúster rápido 4–7):**

| Modelo | Latencia mediana | p95 | FPS | RSS pico | Temp. máx. |
|---|---:|---:|---:|---:|---:|
| Billetes FP32 | 511.3 ms | 516.3 ms | 1.96 | 127.8 MB | 69.1 °C |
| Billetes INT8 | 265.8 ms | 266.7 ms | 3.76 | 134.6 MB | 66.3 °C |

- **FP32 → INT8:** 376.3 → 220.4 ms (**−41.4 %**), tamaño 12.78 → 3.58 MB (**−72 %**).
- **8 vs 4 hilos:** FP32 −26.4 % (511.3 → 376.3 ms); INT8 −17.1 % (265.8 → 220.4 ms).
- **Contra el baseline COCO** (396.5 ms): el modelo de billetes es ~5 % más rápido por la cabeza de 6 clases (10 vs 84 canales de salida), no por la arquitectura.
- **p95/mediana FP32 = 1.045**, dentro del criterio ≤1.2. RSS ≤ 134.6 MB, muy por debajo de 512 MB. Temperatura máxima 78.3 °C; en los bloques de 8 hilos la frecuencia se mantuvo en 1.416/1.8 GHz.
- **\*Podado 10 %:** es un smoke test sin fine-tuning y su ONNX de humo conserva 6 salidas (mapas intermedios), por lo que el p95 no es comparable; la mediana sí orienta (~15 % menos). La poda real se hará en la fase 3 con export limpio.
- Evidencia: `results/pi_bench/billetes_summary.json`, `pi_billetes_*.json`, `billetes_clean_run_log.txt`.

---

## 13. Limitaciones de la auditoría

1. **No se pudieron leer las cachés L1/L2/L3** por sysfs; `lscpu -C` no las reporta en este kernel. [N]
2. **No se verificó el SKU exacto del T527** (M02 con NPU vs M00 sin NPU) ni el eFuse. El nodo NPU y el driver están presentes; es evidencia fuerte, no definitiva. [N]
3. **No se validó la cámara** (captura real, pipeline V4L2, exposición). Solo se verificó que los drivers y nodos existen. [N]
4. **No se midió el consumo eléctrico** en vatios; solo la temperatura del PMIC y el límite de corriente USB. [N]
5. **No se probó la NPU** con un modelo real; falta el toolchain AWNN/ACUITY y no se quiso instalar software vendor sin una validación previa. [N]
6. **No se probó OpenCL/GPU**; no hay ICD y construir Mesa Rusticl queda fuera del alcance. [N]
7. **La temperatura ambiente no se midió**; la comparación térmica es relativa. [N]
8. **El enlace Ethernet a 100 Mb/s** puede ser una limitación del cable/switch, no de la placa; no se cambió el cable. [N]
9. **La auditoría se hizo con los contenedores activos** salvo la corrida limpia; el estado base incluye ~700 MB de RAM y cuotas de CPU. [H]
10. **El benchmark §12.2–12.3 usa pesos COCO**; sirve para validar el runtime. El modelo de billetes se midió aparte en §12.6. [H]

---

## 14. Gestión de los contenedores durante el benchmark

### 14.1 Estado inicial

Los 3 contenedores estaban `Up` y `healthy`, con `restart=unless-stopped`:

```text
tam-db    pgvector/pgvector:pg17   1.0 CPU / 512 MB   184 MB
tam-rag   tam-rag:1.5.0           1.5 CPU / 768 MB   507 MB
tam-labs  tam-labs:1.4.5          1.5 CPU / 256 MB    10 MB
```

### 14.2 Detención temporal

Se detuvieron en orden inverso de dependencia:

```bash
docker stop tam-labs tam-rag tam-db
```

Resultado: los tres `Exited (0)`. La RAM usada bajó de ~1.63 GiB a ~0.95 GiB; disponible de ~2.2 GiB a ~2.9 GiB. **No se eliminó ningún contenedor, imagen, volumen ni dato.**

### 14.3 Restauración

El primer intento como usuario falló:

```text
open /srv/apps/tam-labs/db.env: permission denied
```

Causa: `db.env`, `rag.env` y `backups/` son `root:root` con modo 600/700. La restauración correcta fue:

```bash
sudo docker compose -f /srv/apps/tam-labs/compose.yaml up -d
```

Resultado:

```text
tam-db    Up (healthy)
tam-rag   Up (healthy)
tam-labs  Up (healthy)
tam-labs  HTTP 200 en 127.0.0.1:8003
caddy     HTTP 200 en 127.0.0.1:80
```

`tam-rag` no se puede probar por `127.0.0.1:8010` desde el host porque su puerto no está publicado; su healthcheck interno sí está `healthy`. **Los servicios quedaron restaurados y sanos.** Queda documentado que una futura detención debe restaurarse con `sudo docker compose ... up -d`, no como usuario sin privilegios.

**Alternativa sin sudo (verificada 2026-11-28):** los contenedores ya existen y `docker` funciona para el usuario `david`; `docker start tam-db`, `docker start tam-rag` y `docker start tam-labs` (en ese orden, esperando el healthcheck) los restaura sin tocar `db.env` ni necesitar TTY para sudo. Verificar `docker ps`, healthchecks, HTTP 200 en 8003 y 80, y `free -m`. Es la vía usada en la medición del modelo de billetes (§12.6).

### 14.4 Reglas para futuras detenciones

- No eliminar contenedores, imágenes, volúmenes ni bind mounts.
- No ejecutar `docker system prune`, `docker volume prune` ni `docker image prune`.
- No modificar `compose.yaml`, redes ni `db.env`/`rag.env`.
- Detener solo `tam-labs`, `tam-rag`, `tam-db`; registrar hora, motivo y estado.
- Restaurar con `sudo docker compose -f /srv/apps/tam-labs/compose.yaml up -d` o, si no hay TTY para sudo, con `docker start tam-db tam-rag tam-labs` en orden de dependencia.
- Verificar `docker ps`, healthchecks, HTTP 200 en 8003 y 80, y `free -m`.
- Si algo falla, no improvisar: reportar y restaurar desde el estado conocido.

---

## 15. Comandos utilizados (extracto)

```bash
# identificación
hostnamectl; uname -a; cat /etc/os-release; cat /etc/orangepi-release
tr -d '\0' < /proc/device-tree/model; tr '\0' '\n' < /proc/device-tree/compatible

# CPU / memoria / almacenamiento
lscpu; lscpu -e; cat /proc/cpuinfo
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  cat $p/scaling_governor $p/scaling_cur_freq $p/cpuinfo_max_freq; done
free -h; cat /proc/meminfo; cat /proc/swaps
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS; df -hT; df -i
cat /sys/block/mmcblk1/device/{type,name,manfid,oemid,date}
cat /sys/kernel/debug/mmc1/ios
sudo dd if=/dev/mmcblk1 of=/dev/null bs=1M count=256 iflag=direct

# red
ip -br addr; ip route; ss -tulpn; tailscale status; tailscale ip
cat /sys/class/net/eth0/{speed,duplex,address,operstate}

# aceleradores
ls -l /dev | grep -Ei "mali|dri|npu|cedar|video|i2c|gpio"
for d in /sys/class/devfreq/*; do echo $d $(cat $d/name) $(cat $d/cur_freq); done
cat /proc/devices | grep -Ei "vip|cedar"
sudo dmesg | grep -iE "npu|vipcore|mali|panfrost|mmc"
sudo modinfo vipcore
ls -l /dev/vipcore

# térmica
for z in /sys/class/thermal/thermal_zone*; do echo $z $(cat $z/type) $(cat $z/temp); done
for c in /sys/class/thermal/cooling_device*; do echo $c $(cat $c/type) $(cat $c/cur_state); done

# docker
docker version; docker info; docker ps -a; docker images; docker volume ls
docker network ls; docker compose ls; docker stats --no-stream
docker inspect <container> --format '{{.HostConfig.RestartPolicy.Name}} {{.HostConfig.Memory}} {{.HostConfig.NanoCpus}}'
cat /srv/apps/tam-labs/compose.yaml

# benchmark (ver scripts/bench_pi.py)
~/onnx-bench/venv/bin/python bench_pi.py --model yolov8n.onnx --threads 8 --cpus 0-7 --runs 100
```

**Evidencia:** las salidas completas están en `evidence/hardware/raw_audit_20261128_0212.txt`, `sudo_readonly_audit.txt`, `extra_facts.txt`, `npu_docker_detail.txt` y `results/pi_bench/`. Las figuras están en `evidence/figures/latencia_pi.png`, `temperatura_benchmark.png`, `tamano_vs_latencia.png`.

---

## 16. Conclusiones y recomendaciones

1. **La plataforma real es una Orange Pi 4A con T527, 3.76 GiB de RAM, microSD de 32 GB, sin NVMe ni eMMC, Ethernet a 100 Mb/s y NPU VIP9000 con driver pero sin toolchain.** Hay que corregir el `resumen.md` en los puntos de NVMe y en la suposición de que la NPU no existe.
2. **La CPU es suficiente para el plan base**, pero la latencia real de YOLOv8n FP32 a 640 es ~396 ms (2.5 FPS), no los ~266 ms estimados; el podado+INT8 baja a ~210 ms (4.8 FPS). La demo debe diseñarse para 2–4 FPS efectivos.
3. **La poda y la cuantización son medibles en esta placa** y justifican el proyecto: −17 % por poda del 10 %, −42 % por INT8, −47 % combinados (396→210 ms). La ganancia de INT8 no se reproduce en x86, lo que refuerza la necesidad de medir en el objetivo.
4. **La térmica es el principal riesgo de reproducibilidad.** Sin ventilación, la placa llega a 80–83 °C y el p99 se dispara. Hay que añadir un disipador/ventilador y fijar un protocolo de enfriamiento.
5. **La NPU es una fase 2, no el plan base.** Falta SDK, validar la memoria de 4 MB y comparar precisión; no se debe prometer.
6. **Los contenedores están restaurados y sanos.** Cualquier benchmark futuro debe detenerlos solo temporalmente y restaurarlos con `sudo docker compose`.
7. **No se modificó la configuración de la placa**: no se instalaron paquetes globales, no se tocaron redes, no se borraron datos, no se cambió el kernel. El único software nuevo es el venv `~/onnx-bench/venv` y los modelos/resultados en `~/onnx-bench/`.
