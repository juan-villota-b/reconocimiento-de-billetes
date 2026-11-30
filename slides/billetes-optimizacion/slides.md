---
theme: default
title: Detección de billetes para baja visión
info: |
  ## De 376 ms a 100 ms en una Orange Pi 4A
  YOLOv8n · 384×384 · INT8 · ONNX Runtime
class: text-left
highlighter: shiki
lineNumbers: false
drawings:
  persist: false
transition: slide-left
aspectRatio: 16/9
canvasWidth: 980
colorSchema: light
comark: true
background: '#f6f7fb'
layout: cover
---

<div class="absolute inset-0 z-0 bg-[#111827]"></div>

<div class="relative z-10 grid grid-cols-[1.05fr_0.95fr] gap-10 items-start -mt-4">

<div class="text-white">

<div class="text-[10px] uppercase tracking-[0.22em] text-slate-300 font-semibold">Detección de billetes · 2026</div>

<h1 class="text-[32px] leading-[1.06] font-bold tracking-tight pt-2">
Detección de billetes para baja visión
</h1>

<p class="text-slate-300 text-[12px] leading-relaxed pt-2 max-w-[440px]">
Billetes colombianos, 6 denominaciones, conteo y valor total.
YOLOv8n en una Orange Pi 4A: del modelo al despliegue.
</p>

<div class="grid grid-cols-3 gap-2 pt-2">
<div class="border border-white/10 rounded-xl p-1.5 bg-white/5">
<div class="text-[16px] font-bold leading-none">14.261</div>
<div class="text-[8px] uppercase tracking-widest text-slate-400 pt-1">imágenes</div>
</div>
<div class="border border-white/10 rounded-xl p-1.5 bg-white/5">
<div class="text-[16px] font-bold leading-none">6</div>
<div class="text-[8px] uppercase tracking-widest text-slate-400 pt-1">clases</div>
</div>
<div class="border border-white/10 rounded-xl p-1.5 bg-white/5">
<div class="text-[16px] font-bold leading-none">0.9341</div>
<div class="text-[8px] uppercase tracking-widest text-slate-400 pt-1">mAP test</div>
</div>
</div>

</div>

<div>
<div class="relative h-[330px] rounded-2xl overflow-hidden border border-white/10 shadow-2xl">
<img src="/b2_50k_pred_384.jpg" class="w-full h-full object-cover opacity-85" />
<div class="absolute inset-0 bg-gradient-to-t from-[#111827] via-transparent to-transparent"></div>
<div class="absolute bottom-4 left-4 text-white text-[10px] bg-black/45 backdrop-blur px-3 py-1.5 rounded-full">
50.000 · conf 0.87 · 384 px
</div>
</div>
<div class="pt-2 text-[9px] text-slate-400 text-right">Juan David · Ingeniería Electrónica · UNAL</div>
</div>

</div>

<!-- Notas: Abrir con la idea central: el modelo ya cabe en RAM, pero no en el presupuesto de tiempo, energía y calor. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Contexto</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Identificar dinero sin verlo</h1>

<div class="grid grid-cols-[1.1fr_0.9fr] gap-8 pt-5 items-start">

<div>
<div class="text-[56px] font-bold leading-none text-slate-900">2.2B</div>
<div class="text-[11px] text-slate-500 pt-1">personas con discapacidad visual en el mundo · US$ 411 mil millones de productividad perdida [1]</div>

<div class="grid grid-cols-3 gap-3 pt-5">
<div class="bg-white border border-slate-200 rounded-xl p-3">
<div class="text-[#1e3a5f] text-xl"><mdi-hand-heart /></div>
<div class="text-[12px] font-semibold pt-1">Autonomía</div>
<div class="text-[10px] text-slate-500">No depender de otra persona para separar el dinero.</div>
</div>
<div class="bg-white border border-slate-200 rounded-xl p-3">
<div class="text-[#1e3a5f] text-xl"><mdi-shield-alert-outline /></div>
<div class="text-[12px] font-semibold pt-1">Seguridad</div>
<div class="text-[10px] text-slate-500">Evitar fraudes y pagos incorrectos.</div>
</div>
<div class="bg-white border border-slate-200 rounded-xl p-3">
<div class="text-[#1e3a5f] text-xl"><mdi-counter /></div>
<div class="text-[12px] font-semibold pt-1">Conteo</div>
<div class="text-[10px] text-slate-500">Saber cuántos hay y cuánto suman.</div>
</div>
</div>
</div>

<div>
<img src="/b2_demo_frame_0040.jpg" class="w-full rounded-2xl border border-slate-200 shadow-sm" />
<div class="text-[9px] text-slate-500 pt-1">Detección real en la Orange Pi.</div>
</div>

</div>

<div class="mt-4 p-3 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4] text-[11px] text-[#44403c]">
<b>La brecha:</b> las apps comerciales existen, pero muchas dependen del teléfono, de la nube o de hardware dedicado [15][16].
</div>

<!-- Notas: No es un nicho. Es autonomía y seguridad financiera. Diferenciar “reconocer un billete centrado” de “detectar y contar en escena”. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Estado del arte</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">La precisión está resuelta; el despliegue no</h1>

<div class="grid grid-cols-[1.25fr_0.75fr] gap-6 pt-4 items-start">

<div class="text-[9px] leading-tight">

| Trabajo | Moneda | Modelo | Métrica | Hardware |
|---|---|---|---|---|
| Bandara 2025 [2] | Sri Lanka | EfficientDet-lite2 | AP 0.9847 | 69 ms móvil |
| Ghanem 2025 [3] | Egipto | YOLOv10 | mAP50 0.9934 | 34 FPS |
| Pachón 2021 [4] | Colombia | CNN propia | 6.48× vs TL en CPU | No ARM |
| Pachón 2023 [5] | Colombia | CNN podada | Poda de red | No ARM |
| Irak / India / Etiopía [2] | — | YOLOv3/v5 | 95.7–97.9% | No reporta |
| Sarker 2019 [2] | Bangladés | ORB | 100% controlado | 0.17 s |

</div>

<div class="space-y-2 text-[10px]">
<div class="p-3 rounded-xl bg-white border border-slate-200 border-l-2 border-l-[#991b1b]">
<b>1. Métricas de despliegue</b><br/>Latencia, RAM, tamaño y energía casi no se reportan.
</div>
<div class="p-3 rounded-xl bg-white border border-slate-200 border-l-2 border-l-[#991b1b]">
<b>2. Hardware real</b><br/>Muchos corren en phone/GPU; pocos en CPU ARM barata.
</div>
<div class="p-3 rounded-xl bg-white border border-slate-200 border-l-2 border-l-[#991b1b]">
<b>3. Detección y conteo</b><br/>Predomina la clasificación de un billete centrado.
</div>
<div class="p-3 rounded-xl bg-white border border-slate-200 border-l-2 border-l-[#991b1b]">
<b>4. Moneda regional</b><br/>Colombia: datasets de falsificación; falta detección/conteo.
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-slate-50 border border-slate-200 border-l-2 border-l-[#1e3a5f] text-[10px] text-slate-700">
<b>El aporte de este trabajo:</b> no otra arquitectura; una metodología reproducible para medir y reducir el costo real de inferencia en una placa real.
</div>

<!-- Notas: La tabla sintetiza la revisión de Bandara (2025) y el estudio egipcio (2025). La mayoría reporta accuracy; muy pocos reportan latencia/tamaño/RAM en el hardware objetivo. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Modelo</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">14.261 imágenes, un solo entrenamiento</h1>

<div class="grid grid-cols-[1.05fr_0.95fr] gap-6 pt-4 items-start">

<div>
<div class="grid grid-cols-3 gap-2 text-center text-[10px]">
<div class="bg-white border border-slate-200 rounded-xl p-2"><div class="text-[20px] font-bold text-slate-900">14.261</div><div class="text-slate-500">imágenes</div></div>
<div class="bg-white border border-slate-200 rounded-xl p-2"><div class="text-[20px] font-bold text-slate-900">6</div><div class="text-slate-500">clases</div></div>
<div class="bg-white border border-slate-200 rounded-xl p-2"><div class="text-[20px] font-bold text-slate-900">0</div><div class="text-slate-500">fugas por grupo</div></div>
</div>
<div class="grid grid-cols-3 gap-2 pt-2 text-[9px] text-slate-500">
<div>9.832 train</div><div>2.198 val</div><div>2.231 test</div>
</div>
<img src="/distribucion_clases.png" class="w-full rounded-xl border border-slate-200 pt-2" style="max-height: 150px; object-fit: contain;" />
<div class="text-[9px] text-slate-500 pt-1">100.000 · 50.000 · 20.000 · 10.000 · 5.000 · 2.000. Falta el billete de 1.000.</div>
</div>

<div class="grid grid-cols-2 gap-2 text-[10px]">
<div class="bg-white border border-slate-200 rounded-xl p-3"><div class="text-[20px] font-bold text-[#1e3a5f]">3.14 M</div><div class="text-slate-500">parámetros</div></div>
<div class="bg-white border border-slate-200 rounded-xl p-3"><div class="text-[20px] font-bold text-[#1e3a5f]">12.78 MB</div><div class="text-slate-500">ONNX FP32</div></div>
<div class="bg-white border border-slate-200 rounded-xl p-3"><div class="text-[20px] font-bold text-[#0f766e]">0.9341</div><div class="text-slate-500">mAP test</div></div>
<div class="bg-white border border-slate-200 rounded-xl p-3"><div class="text-[20px] font-bold text-[#0f766e]">0.9906</div><div class="text-slate-500">recall test</div></div>
<div class="bg-white border border-slate-200 rounded-xl p-3 col-span-2"><div class="text-[20px] font-bold text-slate-900">50 épocas · 58 min</div><div class="text-slate-500">YOLOv8n, T4, 640 px, batch 32, seed 42</div></div>
<div class="bg-[#f5f5f4] border border-[#e7e5e4] rounded-xl p-3 col-span-2 text-[9px] text-[#44403c]">Un entrenamiento principal; los candidatos heredan los pesos.</div>
</div>

</div>

<!-- Notas: La restricción de un solo entrenamiento es la que obliga a evaluar candidatos con pesos heredados. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Anatomía</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Qué hay dentro de YOLOv8n</h1>

<div class="flex items-center justify-between gap-2 pt-5 text-[9px]">

<div class="flex-1 bg-white border border-slate-200 rounded-xl p-3 text-center">
<div class="text-slate-400 text-lg"><mdi-image /></div>
<b>Imagen</b><br/>640×640×3
</div>
<div class="text-slate-300 text-lg">→</div>
<div class="flex-1 bg-white border border-slate-200 border-t-2 border-t-[#1e3a5f] rounded-xl p-3 text-center">
<div class="text-[#1e3a5f] text-lg"><mdi-layers /></div>
<b>Backbone</b><br/>Conv + C2f + SPPF
</div>
<div class="text-slate-300 text-lg">→</div>
<div class="flex-1 bg-white border border-slate-200 border-t-2 border-t-[#1e3a5f] rounded-xl p-3 text-center">
<div class="text-[#1e3a5f] text-lg"><mdi-vector-polyline /></div>
<b>Neck</b><br/>PAN-FPN P3/P4/P5
</div>
<div class="text-slate-300 text-lg">→</div>
<div class="flex-1 bg-white border border-slate-200 border-t-2 border-t-[#1e3a5f] rounded-xl p-3 text-center">
<div class="text-[#1e3a5f] text-lg"><mdi-target /></div>
<b>Head</b><br/>3 escalas, DFL
</div>
<div class="text-slate-300 text-lg">→</div>
<div class="flex-1 bg-white border border-slate-200 border-t-2 border-t-[#1e3a5f] rounded-xl p-3 text-center">
<div class="text-[#1e3a5f] text-lg"><mdi-format-list-numbered /></div>
<b>Salida</b><br/>4 cajas + 6 clases
</div>
<div class="text-slate-300 text-lg">→</div>
<div class="flex-1 bg-slate-50 border border-slate-200 rounded-xl p-3 text-center">
<div class="text-slate-500 text-lg"><mdi-filter /></div>
<b>NMS</b><br/>fuera del grafo
</div>

</div>

<div class="grid grid-cols-4 gap-3 pt-5 text-[10px]">
<div class="bg-white border border-slate-200 rounded-xl p-3">
<div class="text-[#1e3a5f] font-bold">P3</div>
80×80 · 6.400 anchors
</div>
<div class="bg-white border border-slate-200 rounded-xl p-3">
<div class="text-[#1e3a5f] font-bold">P4</div>
40×40 · 1.600 anchors
</div>
<div class="bg-white border border-slate-200 rounded-xl p-3">
<div class="text-[#1e3a5f] font-bold">P5</div>
20×20 · 400 anchors
</div>
<div class="bg-[#111827] text-white rounded-xl p-3">
<div class="text-slate-300 font-bold">Salida</div>
[1, 10, 8.400]
</div>
</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#111827] text-white text-[10px]">
<b>3.14 M parámetros · 4.32 GMACs a 640.</b> El DFL convierte 16 bins en 4 distancias; por eso la salida es 4+6, no 64+6.
</div>

<!-- Notas: No entrar capa por capa. El flujo y el tensor de salida son lo que hay que entender. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Perfil</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">El cuello no es solo el backbone</h1>

<div class="grid grid-cols-[1.05fr_0.95fr] gap-6 pt-4 items-start">

<div>
<img src="/block_macs.png" class="w-full rounded-2xl border border-slate-200 shadow-sm" style="max-height: 270px; object-fit: contain;" />
</div>

<div class="space-y-2 text-[10px]">
<div class="p-3 rounded-xl bg-slate-50 border border-slate-200">
<div class="text-[22px] font-bold text-[#1e3a5f] leading-none">23.2%</div>
<b>B9 · clases</b><br/>La rama más cara del modelo.
</div>
<div class="p-3 rounded-xl bg-slate-50 border border-slate-200">
<div class="text-[22px] font-bold text-[#1e3a5f] leading-none">17.5%</div>
<b>B8 · cajas</b><br/>La segunda rama de la cabeza.
</div>
<div class="p-3 rounded-xl bg-[#111827] text-white">
<div class="text-[22px] font-bold text-slate-300 leading-none">40.7%</div>
<b>Cabeza completa</b><br/>Es el bloque más caro del modelo.
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-slate-50 border border-slate-200 border-l-2 border-l-[#1e3a5f] text-[10px] text-slate-700">
<b>B9 (clases) + B8 (cajas) = 40.7% de los MACs.</b> Es el bloque más caro; el backbone no es el único cuello.
</div>

<!-- Notas: El backbone no es el único cuello. B9 y B8 justifican la política all-INT8. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Costo en la placa</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">376 ms y 76 °C: el límite no es la RAM</h1>

<div class="grid grid-cols-[1.05fr_0.95fr] gap-6 pt-4 items-start">

<div>
<div class="text-[44px] font-bold leading-none text-slate-900">376.26 ms</div>
<div class="text-[10px] text-slate-500 pt-1">mediana · 8 hilos · batch 1 · 2.66 FPS</div>
<div class="grid grid-cols-3 gap-2 pt-3 text-[10px]">
<div class="bg-white border border-slate-200 rounded-xl p-2"><b>393 ms</b><br/><span class="text-slate-500">p95</span></div>
<div class="bg-white border border-slate-200 rounded-xl p-2"><b>127.8 MB</b><br/><span class="text-slate-500">RSS</span></div>
<div class="bg-white border border-slate-200 rounded-xl p-2"><b>76.4 °C</b><br/><span class="text-slate-500">sin ventilador</span></div>
</div>
<img src="/pi_billetes_pred.jpg" class="w-full rounded-xl border border-slate-200 pt-2" style="max-height: 135px; object-fit: cover;" />
</div>

<div class="space-y-2 text-[10px]">
<div class="p-2.5 rounded-xl bg-white border border-slate-200"><b>20 warmups + 100 runs.</b><br/><span class="text-slate-500">La primera inferencia no entra en la estadística.</span></div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200"><b>Mediana y p95, no promedio.</b><br/><span class="text-slate-500">La distribución no es normal; hay throttling.</span></div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200"><b>8 hilos intra-op, 1 inter-op.</b><br/><span class="text-slate-500">Misma resolución y preprocesamiento.</span></div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200"><b>Temperatura y frecuencia.</b><br/><span class="text-slate-500">La placa no tiene ventilador; el p95 se degrada.</span></div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#111827] text-white text-[10px]">
<b>No se compara</b> un modelo medido con contenedores detenidos contra otro medido con la placa cargada. La condición se reporta.
</div>

<!-- Notas: La RAM no es el problema: 128 MB de 3.76 GiB. El problema es CPU + térmica. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Problema</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Caber en RAM no es caber en el tiempo</h1>

<div class="grid grid-cols-[1.05fr_0.95fr] gap-6 pt-5 items-start">

<div class="grid grid-cols-2 gap-3">
<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="text-[24px] font-bold text-[#1e3a5f] leading-none">376.26 ms</div>
<div class="text-[9px] uppercase tracking-widest text-slate-400 pt-1">por frame</div>
<div class="text-[10px] text-slate-500 pt-2">Mediana en la Pi, 8 hilos, batch 1.</div>
</div>
<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="text-[24px] font-bold text-[#991b1b] leading-none">2.66 FPS</div>
<div class="text-[9px] uppercase tracking-widest text-slate-400 pt-1">modelo</div>
<div class="text-[10px] text-slate-500 pt-2">La aplicación pide 5–10 FPS.</div>
</div>
<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="text-[24px] font-bold text-[#1e3a5f] leading-none">128 / 3.76 GB</div>
<div class="text-[9px] uppercase tracking-widest text-slate-400 pt-1">RAM usada / total</div>
<div class="text-[10px] text-slate-500 pt-2">El modelo sí cabe en RAM.</div>
</div>
<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="text-[24px] font-bold text-[#991b1b] leading-none">76 °C</div>
<div class="text-[9px] uppercase tracking-widest text-slate-400 pt-1">sin ventilador</div>
<div class="text-[10px] text-slate-500 pt-2">Throttling y cola de latencia inestable.</div>
</div>
</div>

<div>
<img src="/fps_gap.png" class="w-full rounded-2xl border border-slate-200 shadow-sm" style="max-height: 235px; object-fit: contain;" />
<div class="text-[9px] text-slate-500 pt-1">El baseline está por debajo de los umbrales de la aplicación.</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#111827] text-white text-[10px]">
<b>El modelo ya cabe en RAM;</b> el problema es el tiempo, el calor y la energía. Todavía no sabemos cuánto se puede mejorar.
</div>

<!-- Notas: La Orange Pi tiene 3.76 GiB y el modelo usa 128 MB: el límite no es la RAM, es la CPU y la térmica. Todavía no se presentan resultados de optimización. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Formulación</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">El problema es multiobjetivo</h1>

<div class="grid grid-cols-[1.1fr_0.9fr] gap-6 pt-4 items-start">

<div class="bg-[#111827] text-slate-100 rounded-2xl p-5">
<div class="text-[10px] uppercase tracking-[0.2em] text-slate-300 font-semibold">Objetivo</div>
<div class="pt-2 text-[20px] font-mono text-white">min [ T, S, M ]</div>
<div class="pt-1 text-[10px] text-slate-400">b ∈ {0,1}^9 · r ∈ {320 … 640}</div>
<div class="text-[10px] uppercase tracking-[0.2em] text-slate-300 font-semibold pt-4">Restricciones</div>
<div class="pt-1 text-[12px] font-mono text-slate-200">mAP50-95 ≥ mAP0 − Δ</div>
<div class="text-[12px] font-mono text-slate-200">M ≤ M_lim · S ≤ S_lim</div>
<div class="pt-3 text-[10px] text-slate-400">Δ ≈ 0.01 · M_lim: RAM · S_lim: tamaño</div>
</div>

<div class="space-y-2">
<div class="flex items-center gap-3 bg-white border border-slate-200 rounded-xl p-2.5">
<div class="w-9 h-9 rounded-lg bg-slate-100 text-[#1e3a5f] flex items-center justify-center font-bold text-[12px]">b</div>
<div class="text-[10px]"><b>9 bits</b><br/><span class="text-slate-500">1 = INT8, 0 = FP32 por bloque</span></div>
</div>
<div class="flex items-center gap-3 bg-white border border-slate-200 rounded-xl p-2.5">
<div class="w-9 h-9 rounded-lg bg-slate-100 text-[#1e3a5f] flex items-center justify-center font-bold text-[12px]">r</div>
<div class="text-[10px]"><b>5 resoluciones</b><br/><span class="text-slate-500">320, 384, 416, 512, 640</span></div>
</div>
<div class="flex items-center gap-3 bg-white border border-slate-200 rounded-xl p-2.5">
<div class="w-9 h-9 rounded-lg bg-slate-100 text-[#1e3a5f] flex items-center justify-center font-bold text-[12px]">T</div>
<div class="text-[10px]"><b>Latencia</b><br/><span class="text-slate-500">mediana en la Pi, batch 1</span></div>
</div>
<div class="flex items-center gap-3 bg-white border border-slate-200 rounded-xl p-2.5">
<div class="w-9 h-9 rounded-lg bg-slate-100 text-[#1e3a5f] flex items-center justify-center font-bold text-[12px]">S</div>
<div class="text-[10px]"><b>Tamaño</b><br/><span class="text-slate-500">bytes del `.onnx`</span></div>
</div>
<div class="flex items-center gap-3 bg-white border border-slate-200 rounded-xl p-2.5">
<div class="w-9 h-9 rounded-lg bg-slate-100 text-[#1e3a5f] flex items-center justify-center font-bold text-[12px]">M</div>
<div class="text-[10px]"><b>RAM</b><br/><span class="text-slate-500">pico de RSS durante la inferencia</span></div>
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#111827] text-white text-[10px]">
<b>Regla de decisión:</b> minimizar latencia sujeto a mAP ≥ mAP0 − Δ; en empate, tamaño; luego RAM.
</div>

<!-- Notas: Es mixto-entero, black-box, ruidoso y caro. Por eso se resuelve con proxy + medición física, no con una fórmula cerrada. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Pareto</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">No existe “el mejor”; existe el frente</h1>

<div class="grid grid-cols-[1fr_0.9fr] gap-6 pt-4 items-start">

<div>
<img src="/pareto_concept.png" class="w-full rounded-2xl border border-slate-200 shadow-sm" style="max-height: 230px; object-fit: contain;" />
<div class="text-[10px] text-slate-500 pt-2">
x domina a y si f_i(x) ≤ f_i(y) para todo i y al menos uno es estricto. El frente son las soluciones no dominadas.
</div>
</div>

<div class="space-y-2 text-[10px]">
<div class="flex items-center gap-2 bg-white border border-slate-200 rounded-lg p-2">
<div class="w-7 h-7 rounded-full bg-slate-100 text-slate-600 flex items-center justify-center font-bold">0</div>
<div><b>Proxy</b> · 512 políticas · milisegundos</div>
</div>
<div class="flex items-center gap-2 bg-white border border-slate-200 rounded-lg p-2">
<div class="w-7 h-7 rounded-full bg-[#eef2f7] text-[#1e3a5f] flex items-center justify-center font-bold">1</div>
<div><b>NSGA-II</b> · 1.200 evaluaciones · segundos</div>
</div>
<div class="flex items-center gap-2 bg-white border border-slate-200 rounded-lg p-2">
<div class="w-7 h-7 rounded-full bg-[#ecfdf5] text-[#0f766e] flex items-center justify-center font-bold">2</div>
<div><b>mAP real</b> · 9 políticas · 1–2 min</div>
</div>
<div class="flex items-center gap-2 bg-white border border-slate-200 rounded-lg p-2">
<div class="w-7 h-7 rounded-full bg-[#f5f5f4] text-[#57534e] flex items-center justify-center font-bold">3</div>
<div><b>Medición física</b> · 5 políticas · ~40 s + enfriamiento</div>
</div>
<div class="flex items-center gap-2 bg-white border border-slate-200 rounded-lg p-2">
<div class="w-7 h-7 rounded-full bg-[#f3f4f6] text-[#374151] flex items-center justify-center font-bold">4</div>
<div><b>Test final</b> · 1 modelo · una sola vez</div>
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4] text-[10px] text-[#44403c]">
<b>Multi-fidelidad:</b> medir mAP de 58.000 candidatos costaría semanas. El proxy filtra; la placa decide.
</div>

<!-- Notas: La regla se fija antes de ver resultados: latencia mínima sujeto a Δ; empate → tamaño → RAM. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Optimización</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Seis familias de optimización</h1>

<div class="grid grid-cols-3 gap-3 pt-4 text-[10px]">

<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="flex items-center justify-between"><div class="text-slate-600 text-xl"><mdi-database-outline /></div><span class="text-[8px] uppercase tracking-widest text-[#0f766e] font-bold">Usado</span></div>
<div class="font-bold text-[12px] pt-1">Datos</div>
<div class="text-slate-500">Resolución, ROI, augmentación, calibración.</div>
<div class="text-[9px] text-slate-400 pt-2">Gana cómputo; cuesta accuracy.</div>
</div>

<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="flex items-center justify-between"><div class="text-slate-600 text-xl"><mdi-cube-outline /></div><span class="text-[8px] uppercase tracking-widest text-slate-400 font-bold">No usado</span></div>
<div class="font-bold text-[12px] pt-1">Modelo</div>
<div class="text-slate-500">Poda, destilación, NAS, bloques compactos.</div>
<div class="text-[9px] text-slate-400 pt-2">Gana params; cuesta entrenamiento.</div>
</div>

<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="flex items-center justify-between"><div class="text-slate-600 text-xl"><mdi-numeric-8-box-outline /></div><span class="text-[8px] uppercase tracking-widest text-[#0f766e] font-bold">Usado</span></div>
<div class="font-bold text-[12px] pt-1">Números</div>
<div class="text-slate-500">FP16, INT8 PTQ/QAT, INT4, sparsity.</div>
<div class="text-[9px] text-slate-400 pt-2">Gana tamaño; cuesta accuracy/soporte.</div>
</div>

<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="flex items-center justify-between"><div class="text-slate-600 text-xl"><mdi-engine-outline /></div><span class="text-[8px] uppercase tracking-widest text-[#0f766e] font-bold">Usado</span></div>
<div class="font-bold text-[12px] pt-1">Runtime</div>
<div class="text-slate-500">ONNX, graph opts, threads, providers.</div>
<div class="text-[9px] text-slate-400 pt-2">Gana latencia; cuesta tuning.</div>
</div>

<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="flex items-center justify-between"><div class="text-slate-600 text-xl"><mdi-filter /></div><span class="text-[8px] uppercase tracking-widest text-[#0f766e] font-bold">Usado</span></div>
<div class="font-bold text-[12px] pt-1">Postproceso</div>
<div class="text-slate-500">NMS, top-k, umbrales, decodificación.</div>
<div class="text-[9px] text-slate-400 pt-2">Gana cola; cuesta recall.</div>
</div>

<div class="bg-white border border-slate-200 rounded-2xl p-4">
<div class="flex items-center justify-between"><div class="text-slate-600 text-xl"><mdi-chip /></div><span class="text-[8px] uppercase tracking-widest text-[#57534e] font-bold">Parcial</span></div>
<div class="font-bold text-[12px] pt-1">Hardware</div>
<div class="text-slate-500">CPU/GPU/NPU, ISA, memoria, térmica.</div>
<div class="text-[9px] text-slate-400 pt-2">Gana todo; cuesta toolchain.</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#111827] text-white text-[10px]">
<b>La ruta elegida:</b> resolución + INT8 + runtime. La poda, la destilación y la NPU quedaron fuera por una razón concreta, no por falta de interés.
</div>

<!-- Notas: Esta slide responde “todas las formas que hay, no solo la que se aplicó”. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Decisión</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Dónde atacar y por qué</h1>

<div class="grid grid-cols-[1fr_0.95fr] gap-6 pt-4 items-start">

<div class="space-y-2 text-[10px]">
<div class="p-2.5 rounded-xl bg-white border border-slate-200 border-l-2 border-l-[#1e3a5f]"><b>1. Resolución</b> · 640² → 384² reduce los MACs al 36%. 320 pierde la clase 5.000; 416/512 no mejoran lo suficiente.</div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200 border-l-2 border-l-[#1e3a5f]"><b>2. Precisión</b> · 63 de 64 convoluciones se pueden cuantizar; el DFL es sensible y queda FP32.</div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200 border-l-2 border-l-[#1e3a5f]"><b>3. Arquitectura</b> · la poda promete 20–40% de params, pero el harness no fue confiable.</div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200 border-l-2 border-l-[#1e3a5f]"><b>4. Runtime</b> · graph optimizations, 8 hilos, NMS fuera del grafo.</div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200 border-l-2 border-l-[#1e3a5f]"><b>5. Hardware</b> · la NPU no tiene toolchain; la CPU tiene <code>asimddp</code> y no tiene ventilador.</div>
</div>

<div class="bg-white border border-slate-200 rounded-2xl p-4 text-[10px]">
<div class="font-bold text-[12px] pb-2">La ruta, en una tabla</div>
<div class="flex items-center justify-between py-1.5 border-b border-slate-100"><span>Resolución</span><span class="text-[#0f766e] font-bold">Sí · −64% MACs</span></div>
<div class="flex items-center justify-between py-1.5 border-b border-slate-100"><span>INT8 PTQ</span><span class="text-[#0f766e] font-bold">Sí · −73% tamaño</span></div>
<div class="flex items-center justify-between py-1.5 border-b border-slate-100"><span>Poda</span><span class="text-[#991b1b] font-bold">No · harness</span></div>
<div class="flex items-center justify-between py-1.5 border-b border-slate-100"><span>Destilación / NAS</span><span class="text-[#991b1b] font-bold">No · entrenamiento</span></div>
<div class="flex items-center justify-between py-1.5"><span>NPU</span><span class="text-[#991b1b] font-bold">No · toolchain</span></div>
<div class="pt-3 text-[9px] text-slate-500">La ruta más ambiciosa no es la que se puede medir y defender.</div>
</div>

</div>

<!-- Notas: Si preguntan “¿por qué no podaste?”, la respuesta está en la tercera fila. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Optimización</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Lo que se descartó y por qué</h1>

<div class="bg-white border border-slate-200 rounded-xl overflow-hidden mt-2">
<table class="w-full text-[8.5px] leading-tight">
<thead class="bg-slate-50 text-slate-500">
<tr><th class="text-left p-1.5">Técnica</th><th class="text-left p-1.5">Qué promete</th><th class="text-left p-1.5">Por qué no se usó</th><th class="text-left p-1.5">Qué haría falta</th></tr>
</thead>
<tbody>
<tr class="border-t border-slate-100"><td class="p-1.5 font-bold">Poda estructurada / no estructurada</td><td class="p-1.5">−20–40% params/MACs; ceros</td><td class="p-1.5">Harness de poda no confiable: control 0.9240 vs poda 0.0024/0.6411. Los ceros no reducen latencia en kernels densos.</td><td class="p-1.5">Arreglar herencia de pesos + fine-tuning; kernels sparse.</td></tr>
<tr class="border-t border-slate-100"><td class="p-1.5 font-bold">INT4</td><td class="p-1.5">~8× menos tamaño</td><td class="p-1.5">En ORT CPU el soporte es weight-only para MatMul/Gather; no hay Conv INT4 general. Riesgo de accuracy.</td><td class="p-1.5">Soporte de Conv INT4 + calibración específica.</td></tr>
<tr class="border-t border-slate-100"><td class="p-1.5 font-bold">INT2</td><td class="p-1.5">~16× menos tamaño</td><td class="p-1.5">Sin soporte en ORT CPU; la accuracy se degrada de forma inaceptable.</td><td class="p-1.5">Kernels y calibración específicos; no disponible.</td></tr>
<tr class="border-t border-slate-100"><td class="p-1.5 font-bold">FP16</td><td class="p-1.5">2× menos tamaño</td><td class="p-1.5">El CPU EP convierte a FP32 y añade casts; no acelera en esta placa.</td><td class="p-1.5">GPU/NPU con FP16 nativo.</td></tr>
<tr class="border-t border-slate-100"><td class="p-1.5 font-bold">QAT</td><td class="p-1.5">Mejor accuracy que PTQ</td><td class="p-1.5">Otra fase de entrenamiento; PTQ ya cumplió Δ con −0.0028.</td><td class="p-1.5">Presupuesto de entrenamiento.</td></tr>
<tr class="border-t border-slate-100"><td class="p-1.5 font-bold">Destilación</td><td class="p-1.5">10–30% menos latencia</td><td class="p-1.5">Requiere teacher/student y entrenamiento; no había presupuesto.</td><td class="p-1.5">Teacher y tiempo de entrenamiento.</td></tr>
<tr class="border-t border-slate-100"><td class="p-1.5 font-bold">NAS</td><td class="p-1.5">Arquitectura óptima</td><td class="p-1.5">Búsqueda y entrenamiento enormes; inviable en el proyecto.</td><td class="p-1.5">Cluster/GPU y semanas.</td></tr>
<tr class="border-t border-slate-100"><td class="p-1.5 font-bold">NPU</td><td class="p-1.5">3–10× potencial</td><td class="p-1.5">Sin toolchain AWNN/ACUITY ni target validado.</td><td class="p-1.5">SDK del fabricante y validación.</td></tr>
</tbody>
</table>
</div>

<div class="mt-2 grid grid-cols-2 gap-2 text-[9px]">
<div class="p-2 rounded-xl bg-[#fef2f2] border border-[#fecaca] text-[#7f1d1d]">
<b>Poda:</b> no se descartó porque “no sirva”; el control sin poda conservó 0.9240 y la poda colapsó. El problema fue el harness.
</div>
<div class="p-2 rounded-xl bg-slate-50 border border-slate-200 border-l-2 border-l-[#1e3a5f] text-slate-700">
<b>INT4/INT2:</b> no son un toggle. En ORT CPU no hay Conv INT4/INT2 general; el soporte es weight-only para MatMul/Gather.
</div>
</div>

<!-- Notas: La poda se descartó por un fallo de harness, no porque la técnica no sirva. INT4/INT2 no tienen soporte general para convoluciones en ORT CPU; FP16 no acelera en CPU; QAT, destilación y NAS requieren entrenamiento; la NPU no tiene toolchain. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Proceso</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Cómo se llegó al modelo final</h1>

<div class="grid grid-cols-2 gap-8 pt-4 text-[10px]">

<div>
<div class="text-[9px] uppercase tracking-widest text-[#1e3a5f] font-bold pb-2">Antes de optimizar</div>
<div class="space-y-1.5">
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#1e3a5f] text-white flex items-center justify-center text-[9px] font-bold">1</div><div><b>Auditar</b> hardware, dataset y entorno.</div></div>
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#1e3a5f] text-white flex items-center justify-center text-[9px] font-bold">2</div><div><b>Entrenar</b> el baseline (50 épocas).</div></div>
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#1e3a5f] text-white flex items-center justify-center text-[9px] font-bold">3</div><div><b>Exportar</b> a ONNX y medir en PC/Pi.</div></div>
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#1e3a5f] text-white flex items-center justify-center text-[9px] font-bold">4</div><div><b>Perfilar</b> MACs, capas, memoria, térmica.</div></div>
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#1e3a5f] text-white flex items-center justify-center text-[9px] font-bold">5</div><div><b>Formular</b> variables, Δ y restricciones.</div></div>
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#991b1b] text-white flex items-center justify-center text-[9px] font-bold">✕</div><div class="text-[#991b1b]"><b>Poda:</b> se intentó y se descartó.</div></div>
</div>
</div>

<div>
<div class="text-[9px] uppercase tracking-widest text-[#0f766e] font-bold pb-2">Después de formular</div>
<div class="space-y-1.5">
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#0f766e] text-white flex items-center justify-center text-[9px] font-bold">6</div><div><b>Proxy + NSGA-II</b> sobre 512 políticas.</div></div>
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#0f766e] text-white flex items-center justify-center text-[9px] font-bold">7</div><div><b>Materializar</b> y medir 9 candidatos con mAP.</div></div>
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#0f766e] text-white flex items-center justify-center text-[9px] font-bold">8</div><div><b>Medir 5 finalistas</b> en la Pi.</div></div>
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#0f766e] text-white flex items-center justify-center text-[9px] font-bold">9</div><div><b>Elegir</b> con la regla lexicográfica.</div></div>
<div class="flex items-center gap-2"><div class="w-6 h-6 rounded-full bg-[#0f766e] text-white flex items-center justify-center text-[9px] font-bold">10</div><div><b>Test único</b> y demo end-to-end.</div></div>
</div>
<div class="mt-3 p-2.5 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4] text-[9px] text-[#44403c]">
El 80% del trabajo es medir y formular; NSGA-II es solo una pieza.
</div>
</div>

</div>

<!-- Notas: La gente cree que el proyecto es NSGA-II. En realidad, primero se mide y se entiende dónde se va el tiempo. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Poda</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">La poda no fue confiable</h1>

<div class="grid grid-cols-[1fr_0.95fr] gap-6 pt-4 items-start">

<div>
<img src="/pruning_attempt.png" class="w-full rounded-2xl border border-slate-200 shadow-sm" style="max-height: 230px; object-fit: contain;" />
<div class="text-[9px] text-slate-500 pt-1">Control 0% vs poda conservadora vs poda agresiva.</div>
</div>

<div class="text-[10px]">
<div class="bg-white border border-slate-200 rounded-xl overflow-hidden">
<table class="w-full text-[9px]">
<thead class="bg-slate-50 text-slate-500"><tr><th class="text-left p-2">Variante</th><th class="text-right p-2">Params</th><th class="text-right p-2">mAP</th></tr></thead>
<tbody>
<tr class="border-t border-slate-100"><td class="p-2">Control 0%</td><td class="text-right p-2">3.139.218</td><td class="text-right p-2 text-[#0f766e] font-bold">0.9240</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">Conservador 3.5%</td><td class="text-right p-2">3.028.968</td><td class="text-right p-2 text-[#57534e] font-bold">0.6411</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">Agresivo 16%</td><td class="text-right p-2">2.635.475</td><td class="text-right p-2 text-[#991b1b] font-bold">0.0024</td></tr>
</tbody>
</table>
</div>
<div class="mt-2 p-2.5 rounded-xl bg-[#fef2f2] border border-[#fecaca] text-[9px] text-[#7f1d1d]">
<b>Diagnóstico:</b> una poda del 3.5% no puede tumbar el mAP a 0.64. El control prueba que el parche <code>C2f_v2</code> no rompe el modelo; el fallo está en la materialización/herencia de pesos.
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#111827] text-white text-[10px]">
<b>No es que la poda no sirva:</b> no pudimos hacer una poda confiable en el tiempo. Se descartó y se cambió a una ruta sin mutar la arquitectura.
</div>

<!-- Notas: No decir “la poda no sirve”. Decir “el harness no fue confiable”. La diferencia es enorme. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">B2</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Precisión por bloque + resolución</h1>

<div class="grid grid-cols-[1fr_1.05fr] gap-6 pt-4 items-start">

<div>
<div class="text-[9px] uppercase tracking-widest text-slate-500 font-bold">9 bits · 1 = INT8 · 0 = FP32</div>
<div class="flex gap-1.5 pt-2">
<div class="w-8 h-8 rounded-lg bg-[#1e3a5f] text-white flex items-center justify-center font-bold">1</div>
<div class="w-8 h-8 rounded-lg bg-[#1e3a5f] text-white flex items-center justify-center font-bold">1</div>
<div class="w-8 h-8 rounded-lg bg-slate-200 text-slate-500 flex items-center justify-center font-bold">0</div>
<div class="w-8 h-8 rounded-lg bg-[#1e3a5f] text-white flex items-center justify-center font-bold">1</div>
<div class="w-8 h-8 rounded-lg bg-[#1e3a5f] text-white flex items-center justify-center font-bold">1</div>
<div class="w-8 h-8 rounded-lg bg-[#1e3a5f] text-white flex items-center justify-center font-bold">1</div>
<div class="w-8 h-8 rounded-lg bg-[#1e3a5f] text-white flex items-center justify-center font-bold">1</div>
<div class="w-8 h-8 rounded-lg bg-[#1e3a5f] text-white flex items-center justify-center font-bold">1</div>
<div class="w-8 h-8 rounded-lg bg-[#1e3a5f] text-white flex items-center justify-center font-bold">1</div>
</div>
<div class="text-[9px] text-slate-500 pt-1">B1 … B9 · B10 (DFL) siempre FP32</div>

<div class="text-[9px] uppercase tracking-widest text-slate-500 font-bold pt-4">5 resoluciones</div>
<div class="flex gap-1.5 pt-2 text-[10px]">
<div class="px-2 py-1 rounded-lg bg-slate-100 border border-slate-200">320</div>
<div class="px-2 py-1 rounded-lg bg-[#1e3a5f] text-white font-bold">384</div>
<div class="px-2 py-1 rounded-lg bg-slate-100 border border-slate-200">416</div>
<div class="px-2 py-1 rounded-lg bg-slate-100 border border-slate-200">512</div>
<div class="px-2 py-1 rounded-lg bg-slate-100 border border-slate-200">640</div>
</div>
<div class="text-[9px] text-slate-500 pt-2">512 políticas × 5 resoluciones = 2.560 combinaciones.</div>
</div>

<div class="bg-[#111827] text-slate-100 rounded-2xl p-4 text-[10px]">
<div class="text-[9px] uppercase tracking-widest text-slate-300 font-bold">Proxy lineal</div>
<div class="pt-1 text-[10px] font-mono text-slate-200">T_hat = T_INT8 + (T_FP32 − T_INT8) · f_MAC</div>
<div class="pt-1 text-[10px] font-mono text-slate-200">S_hat = S_INT8 + (S_FP32 − S_INT8) · f_param</div>
<div class="grid grid-cols-3 gap-2 pt-2 text-[9px]">
<div class="p-2 rounded-lg bg-white/5 border border-white/10">220.44 ms</div>
<div class="p-2 rounded-lg bg-white/5 border border-white/10">376.26 ms</div>
<div class="p-2 rounded-lg bg-white/5 border border-white/10">3.58 → 12.78 MB</div>
</div>
<div class="pt-2 text-[9px] text-slate-400">Interpolación entre dos anclas medidas; no es una ley física.</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4] text-[10px] text-[#44403c]">
<b>El proxy filtra; no decide.</b> Sirve para ordenar 512 políticas y descartar; la decisión final usa mAP y latencia medidas.
</div>

<!-- Notas: La partición por bloques es lo que hace interpretable la política. El proxy solo tiene dos anclas; se valida con la medición. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">NSGA-II</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">NSGA-II: cómo busca</h1>

<div class="grid grid-cols-[0.8fr_1.2fr] gap-6 pt-4 items-start">

<div>
<div class="space-y-1 text-[10px]">
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200 text-center">Población 40</div>
<div class="text-center text-slate-300 text-[9px]">↓</div>
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200 text-center">Evaluar proxy</div>
<div class="text-center text-slate-300 text-[9px]">↓</div>
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200 text-center">Frente no dominado</div>
<div class="text-center text-slate-300 text-[9px]">↓</div>
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200 text-center">Crowding + selección</div>
<div class="text-center text-slate-300 text-[9px]">↓</div>
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200 text-center">Cruce + mutación</div>
</div>
</div>

<div class="space-y-2 text-[10px]">
<div class="p-2.5 rounded-xl bg-white border border-slate-200">
<b>Qué es</b><br/><span class="text-slate-600">Algoritmo evolutivo multiobjetivo (Deb et al., 2002). Mantiene una población de políticas, no un único punto.</span>
</div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200">
<b>Operadores</b><br/><span class="text-slate-600">Ordenamiento no dominado, crowding distance, torneo binario, cruce SBX y mutación.</span>
</div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200">
<b>Parámetros</b><br/><span class="text-slate-600">Población 40 · 30 generaciones · seed 42 · 9 variables binarias · 2 objetivos: latencia y tamaño.</span>
</div>
<div class="p-2.5 rounded-xl bg-[#111827] text-white">
<b>Por qué no mAP en el proxy</b><br/><span class="text-slate-300">Un mAP cuesta 1–2 min; 1.200 evaluaciones serían 20–40 h. El proxy cuesta milisegundos.</span>
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-slate-50 border border-slate-200 border-l-2 border-l-[#1e3a5f] text-[10px] text-slate-700">
<b>NSGA-II genera y ordena; no decide.</b> La precisión entra después, con medición real.
</div>

<!-- Notas: NSGA-II es un algoritmo evolutivo multiobjetivo: no devuelve un único modelo, devuelve un frente. Se usó para explorar 9 bits × 2 objetivos con un proxy barato. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">NSGA-II</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">NSGA-II: qué encontró</h1>

<div class="grid grid-cols-[1.05fr_0.95fr] gap-6 pt-4 items-start">

<div>
<img src="/pareto_pc.png" class="w-full rounded-2xl border border-slate-200 shadow-sm" style="max-height: 225px; object-fit: contain;" />
<div class="text-[9px] text-slate-500 pt-1 text-center">Frente medido en PC: 14 candidatos.</div>
</div>

<div class="space-y-2 text-[10px]">
<div class="p-2.5 rounded-xl bg-white border border-slate-200">
<b>El proxy colapsa</b><br/><span class="text-slate-600">Latencia y tamaño crecen con la fracción FP32. Sin un término de precisión, all-INT8 domina: el frente es un solo punto.</span>
</div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200">
<b>Exhaustiva vs NSGA-II</b><br/><span class="text-slate-600">512 políticas: ambas dan 1 punto y coinciden (<code>nsga_covered=1</code>). NSGA-II escala a espacios mayores; la poda original tenía 57.915 combinaciones.</span>
</div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200">
<b>La decisión es 3D</b><br/><span class="text-slate-600">14 candidatos → 9 medidos con mAP en PC → 5 en la Pi → 1 test. El frente real usa latencia, tamaño y mAP.</span>
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#111827] text-white text-[10px]">
<b>NSGA-II no decide:</b> genera y ordena políticas. La decisión final usa el frente 3D medido: latencia, tamaño y mAP.
</div>

<!-- Notas: Si preguntan “¿por qué NSGA-II si el frente colapsa?”, responder: para el problema general; para 9 bits se puede enumerar y usar como control. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Búsqueda</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Otros algoritmos de búsqueda</h1>

<div class="bg-white border border-slate-200 rounded-xl overflow-hidden mt-3">
<table class="w-full text-[9px] leading-tight">
<thead class="bg-slate-50 text-slate-500">
<tr><th class="text-left p-2">Algoritmo</th><th class="text-left p-2">Idea</th><th class="text-left p-2">¿Se usó?</th><th class="text-left p-2">Por qué</th></tr>
</thead>
<tbody>
<tr class="border-t border-slate-100"><td class="p-2 font-bold">Exhaustiva</td><td class="p-2">Evaluar las 512 políticas</td><td class="p-2 text-[#0f766e] font-bold">Sí, ground truth</td><td class="p-2">9 bits es pequeño; coincide con NSGA-II: 1 punto.</td></tr>
<tr class="border-t border-slate-100"><td class="p-2 font-bold">NSGA-II</td><td class="p-2">Evolutivo multiobjetivo</td><td class="p-2 text-[#0f766e] font-bold">Sí</td><td class="p-2">Escala a espacios mayores; 1.200 evaluaciones de proxy.</td></tr>
<tr class="border-t border-slate-100"><td class="p-2 font-bold">LHS / Sobol</td><td class="p-2">Muestreo del espacio</td><td class="p-2 text-slate-500">No</td><td class="p-2">No aprovecha la estructura binaria ni el frente; baseline.</td></tr>
<tr class="border-t border-slate-100"><td class="p-2 font-bold">Bayesian optimization / TPE</td><td class="p-2">Surrogate + adquisición</td><td class="p-2 text-slate-500">No</td><td class="p-2">9D discreto, ruidoso, pocos puntos; no identificable con 15 mediciones.</td></tr>
<tr class="border-t border-slate-100"><td class="p-2 font-bold">Successive halving</td><td class="p-2">Asignar repeticiones</td><td class="p-2 text-slate-500">No</td><td class="p-2">Se usó multi-fidelidad manual: proxy → mAP → Pi → test.</td></tr>
<tr class="border-t border-slate-100"><td class="p-2 font-bold">Búsqueda local</td><td class="p-2">Perturbar ±1 paso</td><td class="p-2 text-slate-500">No</td><td class="p-2">Opcional; no cambió la decisión.</td></tr>
</tbody>
</table>
</div>

<div class="mt-3 p-2.5 rounded-xl bg-slate-50 border border-slate-200 border-l-2 border-l-[#1e3a5f] text-[10px] text-slate-700">
<b>La decisión no la toma el algoritmo:</b> NSGA-II y la exhaustiva coinciden; la diferencia la hacen los 9 candidatos medidos con mAP y los 5 en la Pi.
</div>

<!-- Notas: La exhaustiva es el ground truth para 9 bits; NSGA-II es la herramienta que escala. LHS/Sobol no aprovecha el frente; BO/TPE no es identificable con pocos puntos ruidosos; successive halving se reemplazó por multi-fidelidad manual; la búsqueda local era opcional. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Cuantización</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">INT8 no es un grafo entero</h1>

<div class="flex items-center justify-center gap-1.5 pt-3 text-[9px]">
<div class="px-2.5 py-1.5 rounded-lg bg-slate-100 border border-slate-200">FP32</div>
<div class="text-slate-300">→</div>
<div class="px-2.5 py-1.5 rounded-lg bg-[#eef2f7] border border-[#cbd5e1] text-center">Q<br/><span class="text-[8px] text-slate-500">s, z</span></div>
<div class="text-slate-300">→</div>
<div class="px-2.5 py-1.5 rounded-lg bg-[#dde5ee] border border-[#cbd5e1]">INT8</div>
<div class="text-slate-300">→</div>
<div class="px-2.5 py-1.5 rounded-lg bg-[#dde5ee] border border-[#cbd5e1]">Conv INT8</div>
<div class="text-slate-300">→</div>
<div class="px-2.5 py-1.5 rounded-lg bg-[#dde5ee] border border-[#cbd5e1]">INT8</div>
<div class="text-slate-300">→</div>
<div class="px-2.5 py-1.5 rounded-lg bg-[#ecfdf5] border border-[#99f6e4]">DQ</div>
<div class="text-slate-300">→</div>
<div class="px-2.5 py-1.5 rounded-lg bg-slate-100 border border-slate-200">FP32 SiLU</div>
</div>

<div class="grid grid-cols-[1fr_0.8fr] gap-6 pt-4 items-start">

<div class="text-[10px]">
<div class="text-[9px] uppercase tracking-widest text-slate-500 font-bold">Cuantización afín</div>
<div class="pt-1 text-[10px] font-mono text-slate-800">q = clamp(round(x/s) + z, qmin, qmax)</div>
<div class="text-[10px] font-mono text-slate-800">x_hat = s(q − z)</div>
<div class="pt-2 p-2.5 rounded-xl bg-white border border-slate-200">
<b>Calibración:</b> 300 imágenes de train · MinMax · per-channel · pesos simétricos · activaciones asimétricas.
</div>
<div class="pt-2 p-2.5 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4] text-[9px] text-[#44403c]">
<b>Nunca</b> calibrar con val o test. El conjunto de calibración no es el conjunto de evaluación.
</div>
</div>

<div class="flex items-center gap-4">
<div class="relative w-32 h-32 rounded-full shrink-0" style="background: conic-gradient(#0f766e 0 98.4%, #e2e8f0 98.4% 100%);">
<div class="absolute inset-3 rounded-full bg-white flex items-center justify-center text-center">
<div><div class="text-[22px] font-bold text-slate-900 leading-none">63/64</div><div class="text-[8px] text-slate-500 pt-1">Conv INT8</div></div>
</div>
</div>
<div class="text-[9px] space-y-1.5">
<div class="p-2 rounded-lg bg-white border border-slate-200"><b>DFL</b> · FP32 · softmax sensible</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><b>SiLU</b> · FP32 · isla entre convoluciones</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><b>NMS</b> · fuera del grafo · dinámico</div>
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#111827] text-white text-[10px]">
<b>La aceleración no es 4×:</b> es 1.71× a 640 y 1.43× a 384. Las islas FP32 y el overhead Q/DQ se comen parte de la ganancia.
</div>

<!-- Notas: Es INT8 en convoluciones, con islas FP32. Esta es una de las preguntas técnicas más probables. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Hardware</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">El hardware cambia el signo de la ganancia</h1>

<div class="grid grid-cols-[1fr_0.95fr] gap-6 pt-4 items-start">

<div>
<img src="/resolution_latency.png" class="w-full rounded-2xl border border-slate-200 shadow-sm" style="max-height: 245px; object-fit: contain;" />
<div class="text-[9px] text-slate-500 pt-1 text-center">320 es más rápido; 384 es el codo. 416/512 no compensan.</div>
</div>

<div class="text-[10px]">
<div class="bg-white border border-slate-200 rounded-xl overflow-hidden">
<table class="w-full text-[9px]">
<thead class="bg-slate-50 text-slate-500"><tr><th class="text-left p-2">384 px</th><th class="text-right p-2">PC</th><th class="text-right p-2">Pi</th></tr></thead>
<tbody>
<tr class="border-t border-slate-100"><td class="p-2">FP32</td><td class="text-right p-2">13.65 ms</td><td class="text-right p-2">143.36 ms</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">INT8</td><td class="text-right p-2">30.14 ms</td><td class="text-right p-2">100.53 ms</td></tr>
<tr class="border-t border-slate-100"><td class="p-2 font-bold">INT8 / FP32</td><td class="text-right p-2 text-[#991b1b] font-bold">0.45×</td><td class="text-right p-2 text-[#0f766e] font-bold">1.43×</td></tr>
</tbody>
</table>
</div>
<div class="mt-2 p-2.5 rounded-xl bg-[#eef2f7] border border-[#cbd5e1] text-[9px] text-[#1e3a5f]">
<b>La ISA manda:</b> el Cortex-A55 tiene <code>asimddp</code> (SDOT/UDOT) y no tiene <code>i8mm</code>. En el PC medido, el QDQ fue más lento.
</div>
<div class="mt-2 p-2.5 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4] text-[9px] text-[#44403c]">
<b>No extrapolar:</b> el mismo ONNX puede ser más rápido o más lento según la placa y el runtime.
</div>
</div>

</div>

<!-- Notas: El PC sirve para entrenar y evaluar; no para predecir la latencia de la ARM. Medir en el destino. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Descomposición</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">No es solo bajar la resolución</h1>

<div class="grid grid-cols-[1.15fr_0.85fr] gap-6 pt-4 items-start">

<div>
<div class="bg-white border border-slate-200 rounded-xl overflow-hidden">
<table class="w-full text-[8.5px] leading-tight">
<thead class="bg-slate-50 text-slate-500">
<tr><th class="text-left p-1.5">Config</th><th class="text-left p-1.5">Precisión</th><th class="text-right p-1.5">Latencia</th><th class="text-right p-1.5">Tamaño</th><th class="text-right p-1.5">RSS</th><th class="text-right p-1.5">mAP</th></tr>
</thead>
<tbody>
<tr class="border-t border-slate-100"><td class="p-1.5">FP32 640</td><td class="p-1.5">FP32</td><td class="text-right p-1.5">376.26 ms</td><td class="text-right p-1.5">12.78 MB</td><td class="text-right p-1.5">127.8 MB</td><td class="text-right p-1.5">0.9341 test</td></tr>
<tr class="border-t border-slate-100"><td class="p-1.5">FP32 384</td><td class="p-1.5">FP32</td><td class="text-right p-1.5">143.36 ms</td><td class="text-right p-1.5">12.67 MB</td><td class="text-right p-1.5">95.4 MB</td><td class="text-right p-1.5">0.9294 val</td></tr>
<tr class="border-t border-slate-100"><td class="p-1.5">INT8 640</td><td class="p-1.5">INT8</td><td class="text-right p-1.5">220.44 ms</td><td class="text-right p-1.5">3.58 MB</td><td class="text-right p-1.5">133.8 MB</td><td class="text-right p-1.5">0.918 val</td></tr>
<tr class="border-t border-slate-100 bg-slate-50"><td class="p-1.5 font-bold">INT8 384</td><td class="p-1.5">INT8</td><td class="text-right p-1.5 font-bold">100–112 ms</td><td class="text-right p-1.5 font-bold">3.48 MB</td><td class="text-right p-1.5 font-bold">94.1 MB</td><td class="text-right p-1.5 font-bold">0.9313 test</td></tr>
</tbody>
</table>
</div>
<div class="text-[8px] text-slate-500 pt-1">mAP val/test según disponibilidad; la comparación final es pareada en test.</div>
</div>

<div class="space-y-2 text-[10px]">
<div class="p-2.5 rounded-xl bg-white border border-slate-200">
<b>Solo resolución</b><br/>640→384 FP32: <b>−61.9%</b> latencia, <b>−0.9%</b> tamaño, <b>−25.4%</b> RAM.
</div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200">
<b>Solo INT8</b><br/>FP32→INT8 a 384: <b>−29.9%</b> latencia, <b>−72.5%</b> tamaño, <b>−1.4%</b> RAM.
</div>
<div class="p-2.5 rounded-xl bg-[#111827] text-white">
<b>Combinado</b><br/>−73.3% latencia, −72.8% tamaño, −26.4% RAM, −0.0028 mAP test.
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-slate-50 border border-slate-200 border-l-2 border-l-[#1e3a5f] text-[10px] text-slate-700">
<b>La resolución explica la mayor parte de la latencia; INT8 explica el tamaño y un extra de latencia.</b> El modelo final no es “el mismo modelo más chico”: es otro grafo numérico (121 Q, 247 DQ, 63/64 Conv INT8).
</div>

<!-- Notas: Si solo se hubiera bajado la resolución, el modelo FP32 384 pesaría 12.67 MB y tardaría 143 ms. El tamaño de 3.48 MB es de INT8, no de la resolución. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Resultados</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">El modelo final</h1>

<div class="text-[10px] leading-tight pt-3">

| Métrica | Baseline FP32 640 | INT8 640 | **INT8 384** |
|---|---:|---:|---:|
| mAP test 50-95 | 0.9341 | — | **0.9313** |
| mAP50 test | 0.9949 | — | **0.9920** |
| Latencia Pi 8 hilos | 376.3 ms | 220.4 ms | **100–112 ms** |
| Tamaño | 12.78 MB | 3.58 MB | **3.48 MB** |
| RSS modelo | 127.8 MB | 133.8 MB | **94.1 MB** |
| FPS modelo | 2.66 | 4.54 | **9.95** |

</div>

<div class="grid grid-cols-4 gap-2 pt-3 text-center text-[10px]">
<div class="p-2 rounded-xl bg-slate-50 border border-slate-200"><div class="text-[18px] font-bold text-[#1e3a5f]">−70/−73%</div><div class="text-slate-500">latencia</div></div>
<div class="p-2 rounded-xl bg-slate-50 border border-slate-200"><div class="text-[18px] font-bold text-[#1e3a5f]">−72.8%</div><div class="text-slate-500">tamaño</div></div>
<div class="p-2 rounded-xl bg-slate-50 border border-slate-200"><div class="text-[18px] font-bold text-[#1e3a5f]">−26.4%</div><div class="text-slate-500">RAM</div></div>
<div class="p-2 rounded-xl bg-[#fef2f2] border border-[#fecaca]"><div class="text-[18px] font-bold text-[#991b1b]">−0.0028</div><div class="text-slate-500">mAP test</div></div>
</div>

<div class="mt-2 text-[9px] text-slate-500 text-center">
Mismos pesos y misma arquitectura: solo cambia el formato numérico y la resolución de export.
</div>

<!-- Notas: Esta es la tabla que hay que memorizar. La caída de mAP es −0.0028; la latencia y el tamaño caen ~73%. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Qué aporta cada cambio</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Resolución e INT8 no aportan lo mismo</h1>

<div class="grid grid-cols-[1.1fr_0.9fr] gap-6 pt-4 items-start">

<div>
<img src="/waterfall.png" class="w-full rounded-2xl border border-slate-200 shadow-sm" style="max-height: 235px; object-fit: contain;" />
<div class="text-[9px] text-slate-500 pt-1 text-center">640→384: −61.9% · FP32→INT8: −29.9% adicional</div>
</div>

<div class="text-[12px]">
<div class="bg-white border border-slate-200 rounded-xl overflow-hidden text-[10px]">
<table class="w-full">
<thead class="bg-slate-50 text-slate-500"><tr><th class="text-left p-2">Clase</th><th class="text-right p-2">Δ mAP</th></tr></thead>
<tbody>
<tr class="border-t border-slate-100"><td class="p-2">100.000</td><td class="text-right p-2 text-[#991b1b] font-bold">−0.0215</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">5.000</td><td class="text-right p-2 text-[#991b1b]">−0.0041</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">50.000</td><td class="text-right p-2 text-[#0f766e]">+0.0034</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">10.000</td><td class="text-right p-2 text-[#0f766e]">+0.0080</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">2.000</td><td class="text-right p-2 text-[#0f766e]">+0.0017</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">20.000</td><td class="text-right p-2 text-[#991b1b]">−0.0044</td></tr>
</tbody>
</table>
</div>
<div class="mt-2 p-2.5 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4] text-[9px] text-[#44403c]">
<b>La deuda:</b> 100.000 es la clase más afectada; el resto está dentro de ±0.01. El Δ global es −0.0028.
</div>
</div>

</div>

<!-- Notas: La resolución aporta la mayor parte de la latencia; INT8 aporta el tamaño. No sobreatribuir la ganancia a INT8. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">En la placa</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">100–112 ms y 5.93 FPS end-to-end</h1>

<div class="grid grid-cols-[0.95fr_1.05fr] gap-6 pt-4 items-start">

<div>
<img src="/pi_latency.png" class="w-full rounded-2xl border border-slate-200 shadow-sm" style="max-height: 230px; object-fit: contain;" />
<div class="text-[9px] text-slate-500 pt-1 text-center">Mediana y p95 por política; 8 hilos.</div>
</div>

<div>
<div class="grid grid-cols-2 gap-2">
<img src="/b2_demo_frame_0040.jpg" class="w-full rounded-xl border border-slate-200" />
<img src="/b2_demo_frame_0080.jpg" class="w-full rounded-xl border border-slate-200" />
</div>
<div class="grid grid-cols-4 gap-1.5 pt-2 text-center text-[9px]">
<div class="p-1.5 rounded-lg bg-[#eef2f7] border border-[#cbd5e1]"><b>127 ms</b><br/>e2e</div>
<div class="p-1.5 rounded-lg bg-[#eef2f7] border border-[#cbd5e1]"><b>103.7 ms</b><br/>inferencia</div>
<div class="p-1.5 rounded-lg bg-[#eef2f7] border border-[#cbd5e1]"><b>5.93</b><br/>FPS</div>
<div class="p-1.5 rounded-lg bg-[#eef2f7] border border-[#cbd5e1]"><b>150.9 MB</b><br/>RSS demo</div>
</div>
<div class="text-[9px] text-slate-500 pt-1">Video sintético de 8 s desde una imagen de validación; la cámara queda pendiente.</div>
</div>

</div>

<div class="mt-2 p-2 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4] text-[9px] text-[#44403c]">
<b>Ojo:</b> la demo prueba el pipeline, no la generalización a escenas densas con varios billetes.
</div>

<!-- Notas: La mediana es robusta; el p95 es ruidoso por el contenedor web y la térmica. La demo es sintética. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Decisión final</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Por qué 384 y qué precio pagamos</h1>

<div class="grid grid-cols-[1.05fr_0.95fr] gap-6 pt-4 items-start">

<div class="text-[9px] leading-tight">
<div class="bg-white border border-slate-200 rounded-xl overflow-hidden">
<table class="w-full">
<thead class="bg-slate-50 text-slate-500"><tr><th class="text-left p-2">Alternativa</th><th class="text-right p-2">Latencia</th><th class="text-right p-2">mAP</th><th class="text-left p-2">Por qué no</th></tr></thead>
<tbody>
<tr class="border-t border-slate-100 bg-slate-100"><td class="p-2 font-bold">int8_384</td><td class="text-right p-2">100–112</td><td class="text-right p-2">0.927</td><td class="p-2">Elegido</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">int8_320</td><td class="text-right p-2">77–88</td><td class="text-right p-2">0.915</td><td class="p-2">5.000 = 0.894</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">int8_416</td><td class="text-right p-2">116–189</td><td class="text-right p-2">0.929</td><td class="p-2">+0.002 por 16–70%</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">head_fp32</td><td class="text-right p-2">127.7</td><td class="text-right p-2">0.9309</td><td class="p-2">27% más lento</td></tr>
<tr class="border-t border-slate-100"><td class="p-2">qoperator_416</td><td class="text-right p-2">105–116</td><td class="text-right p-2">0.9279</td><td class="p-2">5.000 = 0.911</td></tr>
</tbody>
</table>
</div>
<div class="mt-2 p-2 rounded-lg bg-[#111827] text-white text-[9px]">
<b>Regla:</b> latencia mínima sujeto a mAP ≥ mAP0 − Δ; empate → tamaño → RAM.
</div>
</div>

<div class="grid grid-cols-2 gap-2 text-[9px]">
<div class="p-2 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4]"><b>100.000</b><br/>−0.0215 mAP</div>
<div class="p-2 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4]"><b>Demo</b><br/>sintética</div>
<div class="p-2 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4]"><b>Cámara</b><br/>V4L2 pendiente</div>
<div class="p-2 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4]"><b>Térmica</b><br/>sin ventilador</div>
<div class="p-2 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4]"><b>Δ</b><br/>sin bootstrap</div>
<div class="p-2 rounded-xl bg-[#f5f5f4] border border-[#e7e5e4]"><b>Poda</b><br/>harness no confiable</div>
</div>

</div>

<!-- Notas: La decisión es defendible por la regla, no por gusto. Las limitaciones se declaran antes de que las pregunten. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Alcance</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Un camino, no el óptimo global</h1>

<div class="grid grid-cols-[1.05fr_0.95fr] gap-6 pt-4 items-start">

<div>
<div class="text-[9px] uppercase tracking-widest text-slate-500 font-bold pb-2">Lo que sí se logró</div>
<div class="grid grid-cols-2 gap-2 text-[10px]">
<div class="p-2.5 rounded-xl bg-white border border-slate-200"><div class="text-[20px] font-bold text-[#1e3a5f] leading-none">−73%</div><div class="text-slate-500 pt-1">latencia</div></div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200"><div class="text-[20px] font-bold text-[#1e3a5f] leading-none">−72.8%</div><div class="text-slate-500 pt-1">tamaño</div></div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200"><div class="text-[20px] font-bold text-[#1e3a5f] leading-none">−26.4%</div><div class="text-slate-500 pt-1">RAM</div></div>
<div class="p-2.5 rounded-xl bg-white border border-slate-200"><div class="text-[20px] font-bold text-[#991b1b] leading-none">−0.0028</div><div class="text-slate-500 pt-1">mAP test</div></div>
</div>
<div class="mt-2 p-2.5 rounded-xl bg-slate-50 border border-slate-200 text-[9px] text-slate-600">
Medido en la placa, con test único y comparación pareada contra el baseline.
</div>
</div>

<div>
<div class="text-[9px] uppercase tracking-widest text-slate-500 font-bold pb-2">Lo que quedó fuera</div>
<div class="space-y-1.5 text-[10px]">
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200">Poda bien implementada + fine-tuning</div>
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200">QAT / INT4 / INT2 con kernels propios</div>
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200">Destilación / NAS</div>
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200">NPU VIP9000</div>
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200">Otras arquitecturas: YOLO11n, YOLO26n, RT-DETR</div>
<div class="p-2 rounded-lg bg-slate-50 border border-slate-200">ROI, multi-billete, cámara</div>
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-[#111827] text-white text-[10px]">
<b>No es el óptimo global.</b> Se midieron 9 candidatos, el harness de poda falló y la NPU no tenía toolchain. Es un punto defendible y reproducible del espacio de compromisos.
</div>

<div class="mt-2 text-[9px] text-slate-500 text-center">
La contribución es el método y la evidencia, no la pretensión de optimalidad. Otro equipo con más tiempo, hardware y toolchain podría llegar más lejos.
</div>

<!-- Notas: No sobrevender. Se optimizó el modelo, pero no se demostró que sea el óptimo global. Es un camino medido y reproducible; quedaron poda, QAT, INT4/INT2, destilación, NAS, NPU, otras arquitecturas y la cámara. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Generalización</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">El método no es de este modelo</h1>

<div class="grid grid-cols-2 gap-6 pt-4 text-[10px]">

<div>
<div class="text-[9px] uppercase tracking-widest text-slate-500 font-bold pb-2">Archivos</div>
<div class="grid grid-cols-2 gap-1.5">
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.pt</code> · checkpoint</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.onnx</code> · grafo</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.json</code> · métricas</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.csv</code> · benchmark</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.yaml</code> · config</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.sha256</code> · integridad</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.mp4</code> · demo</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.py</code> · método</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.md</code> · ficha</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><code>.zip</code> · paquete</div>
</div>
</div>

<div>
<div class="text-[9px] uppercase tracking-widest text-slate-500 font-bold pb-2">Portar</div>
<div class="space-y-1.5">
<div class="p-2 rounded-lg bg-white border border-slate-200"><b>1. ISA</b> · ¿dot product INT8? ¿<code>i8mm</code>?</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><b>2. RAM/flash</b> · ¿cabe modelo + runtime?</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><b>3. Térmica</b> · ¿ventilador? ¿throttling?</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><b>4. Runtime</b> · ONNX, TFLite, vendor SDK.</div>
<div class="p-2 rounded-lg bg-white border border-slate-200"><b>5. Medir</b> · mediana, p95, RSS, °C.</div>
</div>
</div>

</div>

<div class="mt-3 p-2.5 rounded-xl bg-slate-50 border border-slate-200 border-l-2 border-l-[#1e3a5f] text-[10px] text-slate-700">
<b>El método:</b> medir baseline → perfilar → formular → proxy → materializar → medir → decidir. Cambian las anclas, los bloques y el runtime; no el proceso.
</div>

<!-- Notas: La optimización es un proceso, no un script. El mismo método aplica a YOLO11n, RT-DETR, NanoDet o TFLite Micro, con otros números. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Cierre</div>
<h1 class="text-[30px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Cinco ideas para llevarse</h1>

<div class="space-y-2 pt-4 text-[11px]">

<div class="flex gap-3 items-start p-2.5 rounded-xl bg-white border border-slate-200">
<div class="text-[18px] font-bold text-[#1e3a5f] leading-none w-7">01</div>
<div><b>El problema es real:</b> 2.2 mil millones de personas con discapacidad visual; identificar dinero es autonomía, no un lujo.</div>
</div>

<div class="flex gap-3 items-start p-2.5 rounded-xl bg-white border border-slate-200">
<div class="text-[18px] font-bold text-[#1e3a5f] leading-none w-7">02</div>
<div><b>La literatura mide accuracy, no despliegue:</b> latencia, RAM, tamaño y térmica casi no se reportan.</div>
</div>

<div class="flex gap-3 items-start p-2.5 rounded-xl bg-white border border-slate-200">
<div class="text-[18px] font-bold text-[#1e3a5f] leading-none w-7">03</div>
<div><b>“Ya cabe” no es “ya rinde”:</b> 128 MB de 3.76 GiB, pero 376 ms y 76 °C. El límite es CPU y térmica.</div>
</div>

<div class="flex gap-3 items-start p-2.5 rounded-xl bg-white border border-slate-200">
<div class="text-[18px] font-bold text-[#1e3a5f] leading-none w-7">04</div>
<div><b>La ruta final:</b> mismo YOLOv8n, 384×384, INT8 QDQ; sin poda; hasta −73% latencia, −73% tamaño, −26% RAM, −0.0028 mAP test.</div>
</div>

<div class="flex gap-3 items-start p-2.5 rounded-xl bg-white border border-slate-200">
<div class="text-[18px] font-bold text-[#1e3a5f] leading-none w-7">05</div>
<div><b>El método generaliza y es reproducible,</b> pero este es un camino medido, no el óptimo global.</div>
</div>

</div>

<div class="mt-3 p-3 rounded-xl bg-[#111827] text-white text-center text-[13px] font-semibold">
No es un modelo más pequeño. Es un modelo más barato de ejecutar.
</div>

<!-- Notas: Cerrar con la frase. Luego pasar a preguntas. -->

---
layout: default
---

<div class="text-[10px] uppercase tracking-[0.2em] text-slate-500 font-semibold">Referencias</div>
<h1 class="text-[26px] leading-[1.1] font-bold tracking-tight text-slate-900 pt-1">Fuentes y cierre</h1>

<div class="grid grid-cols-2 gap-x-6 pt-3 text-[8.5px] leading-[1.2] text-slate-600">

<div class="space-y-1.5">
<div>[1] WHO. Blindness and vision impairment. 2026. who.int</div>
<div>[2] Bandara. Money Recognition for the Visually Impaired: Sri Lankan Banknotes. arXiv:2502.14267.</div>
<div>[3] Ghanem et al. Recognizing Egyptian currency for people with visual impairment. Sci. Reports 15:34288, 2025.</div>
<div>[4] Pachón et al. Fake Banknote Recognition Using Deep Learning. Applied Sciences 11(3):1281, 2021.</div>
<div>[5] Pachón et al. An efficient deep learning model using network pruning for fake banknote recognition. ESWA, 2023.</div>
<div>[6] El Zeinaty et al. Designing Object Detection Models for TinyML. arXiv:2508.08352.</div>
<div>[7] Luo. YOLOv8n Pruning and Quantization for Compact Object Detection. DAML 2025.</div>
<div>[8] ONNX Runtime. Quantize ONNX models. onnxruntime.ai</div>
</div>

<div class="space-y-1.5">
<div>[9] Arm. Exploring the Arm dot product instructions. developer.arm.com</div>
<div>[10] Is INT8 Portable? A Cross-Platform Measurement Study. arXiv:2609.16085.</div>
<div>[11] Ultralytics. YOLOv8. docs.ultralytics.com</div>
<div>[12] Fang et al. DepGraph: Towards Any Structural Pruning. CVPR 2023.</div>
<div>[13] Torch-Pruning. github.com/VainF/Torch-Pruning</div>
<div>[14] American Foundation for the Blind. Accessible Mobile Apps; U.S. BEP. Currency Reader Program.</div>
<div>[15] Banco de la República. Nueva familia de billetes: preguntas y respuestas.</div>
</div>

</div>

<div class="mt-2 p-2.5 rounded-xl bg-white border border-slate-200 text-[11px] leading-relaxed">
<div><b class="text-slate-500">GitHub:</b> <a href="https://github.com/juan-villota-b/reconocimiento-de-billetes" class="text-[#1e3a5f] underline">juan-villota-b/reconocimiento-de-billetes</a></div>
<div><b class="text-slate-500">Demo HTTPS:</b> <a href="https://orange-server.tail3e4997.ts.net:8443/billetes/" class="text-[#1e3a5f] underline">orange-server.tail3e4997.ts.net:8443/billetes/</a></div>
</div>

<div class="mt-2 p-2.5 rounded-xl bg-[#111827] text-white flex items-center justify-between gap-4">
<div>
<div class="text-[14px] font-semibold">Gracias · Preguntas</div>
<div class="text-[9px] text-slate-400">El modelo: billetes_yolov8n_int8_384.onnx · 3.48 MB · SHA-256 18aab131…</div>
</div>
<div class="text-[9px] text-slate-400 text-right shrink-0">Juan David · UNAL<br/>Optimización 2026</div>
</div>

<!-- Notas: Dejar las referencias para consulta; no leerlas en voz alta. Cerrar con la demo o el repositorio. -->
