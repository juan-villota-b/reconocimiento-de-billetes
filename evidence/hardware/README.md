# Evidencias de hardware — orden de lectura

Los archivos se generaron en este orden. **El definitivo para la NPU es `sudo_readonly_audit.txt`**, porque la primera pasada se hizo sin `sudo` y no podía ver `/dev/vipcore` ni `dmesg`.

| Archivo | Cuándo | Qué contiene | Nota |
|---|---|---|---|
| `raw_audit_20261128_0212.txt` | Primera pasada, sin `sudo` | CPU, RAM, `lsblk`, `df`, red, `ss`, `lsusb`, `docker`, `systemctl`, térmicas, devfreq, módulos | La NPU aparece como nodo DT, pero no se ve `/dev/vipcore` por permisos |
| `npu_docker_detail.txt` | Segunda pasada, sin `sudo` | Detalle de NPU/DT, contenedores, límites, mounts, imágenes | **Superado** por `sudo_readonly_audit.txt` en lo relativo a NPU |
| `sudo_readonly_audit.txt` | Tercera pasada, con `sudo` | `dmesg` con `vipcore`, `/dev/vipcore`, MMC, zram, PMIC, I2C, V4L2 | **Definitivo** para NPU y almacenamiento |
| `extra_facts.txt` | Cuarta pasada, con `sudo` | Board release, Ethernet 100 Mb/s, IRQ NPU, topología, permisos de compose | Complementa la red y el board |

**Hecho clave:** la NPU VIP9000 **sí existe** y el driver `vipcore` está enlazado; `/dev/vipcore` es `crw-rw-rw-` (major 199). La confusión inicial se debió a que la primera pasada no tenía privilegios para leer `dmesg` ni listar el nodo. La evidencia correcta está en `sudo_readonly_audit.txt` y en `hardware.md` §8.2.

Las figuras y los resultados del benchmark están en `evidence/figures/` y `results/pi_bench/`, no en esta carpeta.
