# Guion de 5 minutos

## 1. El problema (40 s)

“2.2 mil millones de personas tienen discapacidad visual. Identificar un billete no es un detalle: es autonomía y seguridad. Las apps comerciales existen, pero muchas dependen del teléfono o de la nube. La literatura reporta mucha precisión, pero casi no reporta latencia, RAM, tamaño o térmica en hardware barato.”

## 2. El modelo y su costo (40 s)

“El modelo es un YOLOv8n entrenado con 14.261 imágenes y 6 denominaciones. En test da 0.9341 de mAP; en la Pi tarda 376 ms por frame, 2.66 FPS, usa 128 MB de 3.76 GiB y calienta a 76 °C sin ventilador. En RAM ya cabe: el límite es el tiempo, el calor y la energía.”

## 3. El problema formal (40 s)

“Formulé un problema multiobjetivo: minimizar latencia, tamaño y RAM sujeto a que el mAP no caiga más de Δ ≈ 0.01. Las variables son 9 bits de precisión por bloque, 1 = INT8 y 0 = FP32, más la resolución. Es mixto-entero, black-box, ruidoso y caro: por eso se resuelve por niveles de fidelidad, con un proxy barato y medición física solo de los finalistas.”

## 4. Qué se intentó (60 s)

“El plan original era poda estructurada con Torch-Pruning y DepGraph. Se implementó el parche `C2f_v2` porque `C2f` usa `chunk` y DepGraph no atribuye canales. La poda del 10% redujo 16% de parámetros, pero el mAP se derrumbó a 0.0024; una poda conservadora del 3.5% dio 0.6411. El control sin poda conservó 0.9240. Eso prueba que el problema era el harness de poda, no la arquitectura. La poda se descartó y se cambió a una ruta sin mutar la arquitectura. También se descartaron INT4/INT2 por falta de soporte general en ORT CPU, FP16 porque no acelera en esta CPU, y QAT/destilación/NAS por presupuesto de entrenamiento.”

## 5. Qué se hizo (60 s)

“B2 optimiza dos ejes: precisión por bloque y resolución. Se enumeraron 512 políticas y se corrió NSGA-II como control; el proxy colapsa a all-INT8 porque no incluye precisión. Se midieron 9 políticas con mAP real y 5 en la Pi. La ganadora fue all-INT8 a 384: mismos pesos, misma arquitectura, 3.48 MB, 100–112 ms, 94 MB RSS.”

## 6. Resultados (50 s)

“Mismo YOLOv8n, 384×384, INT8 QDQ. mAP test 0.9313 vs 0.9341: −0.0028. Latencia 376.3 → 100–112 ms: hasta −73%. Tamaño 12.78 → 3.48 MB: −72.8%. RAM 127.8 → 94.1 MB: −26.4%. La demo end-to-end da 127 ms y 5.93 FPS. La clase 100.000 es la más afectada: −0.0215.”

## 7. Cierre (30 s)

“No es un modelo más pequeño; es un modelo más barato de ejecutar. Tampoco es el óptimo global: es un camino medido y reproducible. El método se puede llevar a otros modelos y placas; la poda, QAT, INT4/INT2, destilación, NAS, NPU y la cámara quedaron como trabajo futuro.”

## Frases que conviene tener a mano

- “El modelo final no está podado: está cuantizado y a 384.”
- “INT8 no siempre acelera: en el PC fue más lento; en la Pi aceleró por `sdot`/`udot`.”
- “La resolución aporta la mayor parte de la latencia; INT8 aporta el tamaño.”
- “El control sin poda conservó el mAP; la poda no. Fue un fallo del harness.”
- “La regla se fijó antes de ver resultados: latencia mínima sujeto a Δ.”

## Recursos

- Repositorio: <https://github.com/juan-villota-b/reconocimiento-de-billetes>
- Demo HTTPS: <https://orange-server.tail3e4997.ts.net:8443/billetes/>
