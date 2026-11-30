# Despliegue

**Estado:** desplegada en la Orange Pi 4A el 2026-11-29. Solo `billetes-lab`
quedó corriendo; `tam-db`, `tam-rag` y `tam-labs` están detenidos. Caddy (host)
sirve `/billetes/`.

## PC de desarrollo

```bash
cd pagina-web
make install
make run            # http://127.0.0.1:8012
```

Variables útiles:

| Variable | Default | Qué hace |
|---|---|---|
| `ORT_THREADS` | 4 | Hilos de inferencia (se recorta a la cuota) |
| `MAX_UPLOAD_MB` | 8 | Tope del cuerpo |
| `MAX_PIXELS` | 16000000 | Tope de píxeles |
| `RUN_TTL_S` | 300 | Vida de los artefactos en memoria |
| `RUN_CACHE` | 6 | Corridas conservadas |
| `DEVICE_LABEL` | auto | Etiqueta del dispositivo |
| `VERIFY_HASHES` | 1 | Verifica SHA-256 al arrancar |

## Contenedor en el PC

```bash
cd pagina-web
docker compose up -d --build
docker compose ps
curl -s http://127.0.0.1:8012/health | jq
docker stats --no-stream billetes-lab
```

Si el puerto 8012 está ocupado por el servidor de desarrollo:

```bash
fuser -k 8012/tcp
docker compose down
docker compose up -d
```

> `docker compose up` reutiliza un contenedor creado cuando el puerto estaba
> ocupado y puede dejarlo sin mapeo. Si `docker ps` no muestra
> `127.0.0.1:8012->8012/tcp`, hacer `down` y volver a `up`.

## Orange Pi 4A

### 0. Estado de partida

- Docker 29.10, usuario `david` en el grupo `docker` (no hace falta `sudo` para
  Docker).
- Caddy 2.6.2 escucha en el puerto 80; `ufw` permite 22, 5353 y 80.
- La placa tiene 3.76 GiB y ~20 GB libres.
- Los contenedores TAM (`tam-db`, `tam-rag`, `tam-labs`) pueden estar detenidos;
  se levantan con `docker start` en ese orden, sin tocar sus datos.

### 1. Copiar el proyecto

Desde el PC, en la raíz del proyecto:

```bash
rsync -av --exclude '.venv' --exclude 'evidence' --exclude '.pytest_cache' \
  pagina-web/ david@orange-server:~/billetes-web/
```

No se copian los 16 MB de modelos dos veces: van dentro de `assets/models/` y el
`Dockerfile` los mete en la imagen.

### 2. Construir y levantar

En la placa:

```bash
cd ~/billetes-web
docker compose -f compose.yaml -f compose.pi.yaml up -d --build
docker compose -f compose.yaml -f compose.pi.yaml ps
docker logs --tail=50 billetes-lab
```

El build es nativo aarch64: no usa QEMU. La primera vez descarga la base
`python:3.12-slim-bookworm` y los wheels; luego queda en caché. La imagen final ronda los 470 MB en x86_64 (la base y ONNX Runtime
dominan); en arm64 puede variar.

El overlay `compose.pi.yaml` agrega:

- `DEVICE_LABEL=Orange Pi 4A`.
- `/sys/class/thermal` y `/sys/devices/system/cpu` read-only, para temperatura y
  frecuencia. Si Docker rechaza algún montaje, quitarlo: la app muestra `—` y
  sigue funcionando.

### 3. Ruta en Caddy (único paso con sudo)

Editar `/etc/caddy/Caddyfile` y agregar, **antes** del `reverse_proxy` final:

```caddyfile
redir /billetes /billetes/ 308
handle_path /billetes/* {
    reverse_proxy 127.0.0.1:8012
}
```

Queda dentro del bloque `route { ... }` existente, después de la ruta de TAM:

```caddyfile
route {
    redir /tam /tam/ 308
    handle_path /tam/* {
        reverse_proxy 127.0.0.1:8003
    }

    redir /billetes /billetes/ 308
    handle_path /billetes/* {
        reverse_proxy 127.0.0.1:8012
    }

    reverse_proxy 127.0.0.1:8002
}
```

Recargar:

```bash
sudo systemctl restart caddy
sudo systemctl status caddy --no-pager
```

> **Importante:** este Caddyfile tiene `admin off`, así que `systemctl reload
> caddy` falla (`caddy reload` no puede hablar con la API de administración).
> Usar `systemctl restart caddy`; el archivo ya quedó validado con
> `caddy validate`.

No se abre ningún puerto nuevo: el contenedor publica solo en
`127.0.0.1:8012` y Caddy sigue siendo el único que escucha en la LAN.

### 4. Validar desde el PC

```bash
curl -s http://orange-server/billetes/health | jq '{status,device:.device.label,default_model,threads}'
curl -s -X POST 'http://orange-server/billetes/api/analyze?sample=dos-billetes&model=int8&threads=4' \
  | jq -s 'map(select(.event=="done"))[0].data'
```

Abrir `http://orange-server/billetes/` en el navegador. En la página:

- El dispositivo debe decir **Orange Pi 4A**.
- El selector de hilos debe ofrecer 1, 2, 4 y 8 (cuota del contenedor); el default es 4.
- La etapa `system` debe mostrar `cpu.max` = 8 CPU, `memory.max` ≈ 402.7 MB,
  temperatura y frecuencia si los montajes funcionaron.
- Una imagen de 1600×1200 con INT8 a 4 hilos debe quedar en **≤ 450 ms
  totales** (inferencia de referencia: 266 ms).

### 4.1 Resultado de la migración inicial (cuota 4 CPU)

- Contenedor `billetes-lab` **healthy**, único contenedor en ejecución.
- Caddy validó el Caddyfile y se aplicó con `systemctl restart caddy` (el
  `reload` falla por `admin off`). Backup: `/etc/caddy/Caddyfile.bak-billetes`.
- `https://orange-server.tail3e4997.ts.net:8443/billetes/` (HTTPS, Tailscale Funnel),
  `http://orange-server.local/billetes/`, `http://192.168.0.240/billetes/` y
  `http://100.72.209.43/billetes/` responden 200.
- INT8 a 4 hilos: inferencia 297–318 ms; camino del modelo 330–417 ms; sonda
  163–167 ms; render 182–195 ms; página completa 703–844 ms; RSS 234 MB; cgroup
  206/402 MB; 52 °C.
- `/anatomia` carga las 13 imágenes; la sonda de activaciones se puede apagar
  con la casilla.

### 4.2 Cuota 8 CPU y funnel HTTPS (2026-11-30)

El contenedor se recreó con `cpus: 8.0` y `ORT_THREADS=4` por defecto. La interfaz ofrece 1, 2, 4 y 8 hilos; el default es 4 porque 8 no es estable.

Medición con `dos-billetes.jpg`, INT8 384, sonda apagada, corridas calientes:

| Hilos | Inferencia | Total página | FPS página | Observación |
|---:|---:|---:|---:|---|
| 4 | 115–118 ms | 242–255 ms | 3.9–4.1 | Estable |
| 8 | 104–199 ms | 229–343 ms | 2.9–4.4 | Alta varianza |

El cuello de la página no es la cuota de CPU: con la sonda apagada, el render de artefactos y la decodificación siguen pesando. La sonda de activaciones agrega ~187 ms y el render ~80–90 ms con `features=0`.

El funnel HTTPS no requiere `sudo` en la placa. Tailscale Funnel ya apunta a `127.0.0.1:8003`; un Caddy de usuario en `:8003` reenvía al Caddy del host en `:80`:

```caddyfile
{
    admin off
    auto_https off
}
:8003 {
    reverse_proxy 127.0.0.1:80
}
```

Se ejecuta con `/usr/bin/caddy run --config /home/david/billetes-funnel/Caddyfile` y se persiste con una línea `@reboot` en el crontab de `david`. URL pública:

```text
https://orange-server.tail3e4997.ts.net:8443/billetes/
```

### 5. Rollback

```bash
cd ~/billetes-web
docker compose -f compose.yaml -f compose.pi.yaml down
```

y quitar el bloque de `/billetes` del Caddyfile, luego
`sudo systemctl restart caddy`. Los contenedores TAM no se tocan.

## Diagnóstico

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| `address already in use` | Servidor de desarrollo en 8012 | `fuser -k 8012/tcp`; recrear el contenedor |
| 502 en `/billetes/` | Contenedor no sano o Caddy sin recargar | `docker logs billetes-lab`; `systemctl reload caddy` |
| 429 | Otra inferencia en curso | Reintentar; el worker es único a propósito |
| `sha256 mismatch` | Modelo alterado | Restaurar el ONNX congelado o regenerar `model_card.json` |
| `—` en temperatura/frecuencia | Montajes sysfs ausentes | Revisar `compose.pi.yaml`; la app degrada |
| `memory.max` vacío | cgroup v1 o sin límite | Revisar Docker/cgroup; la app muestra `—` |
| Todo lento y > 80 °C | 4 hilos sostenidos o placa caliente | Pausar, enfriar, no usar 8 hilos en el contenedor |
| Página sin estilos | Ruta sin barra final | Usar `/billetes/`; Caddy redirige `/billetes` |

## Lo que no se despliega

- No hay cámara en vivo: `getUserMedia` exige HTTPS o `localhost`, y la página se
  sirve por HTTP en la LAN. Queda como fase opcional.
- No se usa la NPU VIP9000: no hay toolchain disponible.
- No se reentrena ni se recalibra INT8 en la placa.
