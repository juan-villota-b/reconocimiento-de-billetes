# Formulación matemática de la optimización

**Objetivo:** reducir el costo de inferencia de un detector YOLO en la CPU ARM de la Orange Pi 4A mediante poda estructurada de canales y cuantización PTQ INT8, con una pérdida de precisión acotada y medición física.
**Alcance:** poda de backbone/neck; cabeza `Detect` intacta; cuantización después de la poda; búsqueda multiobjetivo con presupuesto pequeño (12–16 candidatos en PC, 3–5 en la placa).
**Evidencia propia:** `results/toolchain/pruning_test.json`, `results/pi_bench/all_runs.csv`, `hardware.md` §12.

> **Nota de ruta (2026-11-29):** la poda estructurada se descartó al medir su mAP real: el podado 10 % con `C2f_v2` dio 0.0024 y el conservador 0.6411, por un fallo del harness, no por falta de fine-tuning. La ruta activa es **B2: cuantización mixta por bloques + resolución, con NSGA-II y validación multi-fidelidad**, sin poda y sin reentrenamiento. Ver `docs/optimizacion/b2-cuantizacion-mixta.md`. Las secciones de poda de este documento quedan como referencia histórica.

> Convención: **[V]** verificado; **[P]** propuesta de ingeniería; **[N]** no verificado. Las fórmulas son el marco; los valores concretos se fijan con la línea base experimental.

---

## 1. Problema

Sea una red $f_\theta$ con pesos $\theta$, entrada $x\in\mathbb{R}^{3\times640\times640}$, salida $f_\theta(x)\in\mathbb{R}^{(4\cdot16+n_c)\times8400}$ para YOLOv8 con `reg_max=16` y $n_c=6$. Se busca una estructura podada $\mathcal{S}$ y un formato numérico $q$ que minimicen el costo de inferencia en la CPU ARM:

\min_{\mathcal{S},\,q}\;\big[\,T(\mathcal{S},q),\;S(\mathcal{S},q),\;M(\mathcal{S},q)\,\big


sujeto a

$$
\operatorname{mAP}_{50:95}(\mathcal{S},q)\ge \operatorname{mAP}_0-\Delta,\qquad M(\mathcal{S},q)\le M_{\lim},\qquad S(\mathcal{S},q)\le S_{\lim}.
$$

- $T$: latencia de inferencia por imagen en la placa (mediana), batch 1.
- $S$: tamaño del modelo desplegable (bytes del `.onnx`).
- $M$: pico de RSS durante la inferencia.
- $\operatorname{mAP}_0$: mAP del modelo original bajo las mismas condiciones.
- $\Delta$: pérdida máxima tolerable, fijada **antes** de la búsqueda (ver §7).

La latencia es la función más cara y ruidosa; el mAP es caro pero determinista; el tamaño es barato; la RAM es medible pero variable. Por eso el problema se resuelve en dos niveles: **screening en PC** con proxies baratos y **medición física** de pocos finalistas.

---

## 2. Variables de decisión

### 2.1 Grupos de poda

DepGraph agrupa los canales acoplados por la arquitectura. Sea $\mathcal{G}=\{1,\dots,K\}$ el conjunto de grupos podables. Para cada grupo $g$:

$$
r_g\in[0,1],\qquad n_g=\left\lfloor r_g\,C_g^0\right\rfloor_{a_g},\qquad a_g\in\{1,8,16\},
$$

donde $C_g^0$ es el número de canales originales del grupo, $n_g$ los canales conservados y $\lfloor\cdot\rfloor_a$ el redondeo al múltiplo de $a$. El vector de decisión es

$$
r=(r_1,\dots,r_K)\in[0,1]^K \quad\text{o, equivalentemente,}\quad n=(n_1,\dots,n_K)\in\mathbb{Z}^K.
$$

En la práctica se optimiza sobre $r$ (continuo) y se evalúa el modelo **después** del redondeo, porque la latencia y el mAP son discontinuos respecto a $r$.

### 2.2 Restricciones estructurales

$$
n_g\in\mathcal{N}_g,\qquad \mathcal{N}_g=\{\text{valores admisibles según DepGraph, la cabeza y los concat/residual}\}.
$$

Casos:

- **Conv → BN → activación:** mismo número de canales; un solo grupo.
- **Residual/add:** las dos ramas deben conservar el mismo número; DepGraph las acopla.
- **Concat:** $C_{\text{out}}=\sum_{m\in\text{in}} n_m$; podar una rama cambia la entrada de la convolución siguiente.
- **Detect:** la salida está fijada por la tarea; $n_{\text{head}}=C_{\text{head}}^0$ (no podar).
- **Primera Conv (3 canales):** no podar.
- **DFL:** 16→1; no podar en la fase 1.

### 2.3 Macro-grupos

Para que la búsqueda sea viable con pocas evaluaciones, se agrupan las capas en $M=5$ macro-grupos:

| Macro-grupo | Contenido | Cota inferior propuesta |
|---|---|---:|
| $B_{12}$ | Backbone P1–P2 (alta resolución) | 0.80 |
| $B_3$ | Backbone P3 | 0.60 |
| $B_4$ | Backbone P4 | 0.50 |
| $B_5$ | Backbone P5 / SPPF | 0.40 |
| $N$ | Neck PAN-FPN | 0.60 |

$$
r_g = \rho_{m(g)},\qquad \rho_m\in[\rho_m^{\min},1].
$$

El vector de decisión baja a $\rho=(\rho_{B12},\rho_{B3},\rho_{B4},\rho_{B5},\rho_N)\in[0,1]^5$. Es una simplificación deliberada: reduce la dimensión y hace interpretables los candidatos; dentro de cada macro-grupo, los canales se ordenan por importancia y se podan globalmente.

---

## 3. Objetivos

### 3.1 Latencia

La latencia no es proporcional a los MACs. Un modelo roofline:

$$
T(\rho)\;\ge\;\sum_{\ell}\max\left(\frac{\operatorname{FLOPs}_\ell(\rho)}{\Pi},\;\frac{\operatorname{Bytes}_\ell(\rho)}{B}\right)+T_{\text{launch}},
$$

donde $\Pi$ es el pico de cómputo efectivo, $B$ el ancho de banda efectivo y $T_{\text{launch}}$ el overhead de lanzamiento. Para el A55, $\Pi$ y $B$ se calibran con microbenchmarks o con 1–2 mediciones; no se asumen.

**En la práctica:** usar la latencia medida en la placa como $T$. En el screening, usar un proxy $\hat T$ calibrado con las mediciones de la línea base (por ejemplo, regresión sobre MACs + bytes + profundidad). No presentar $\hat T$ como medición.

### 3.2 Tamaño

$$
S(\rho)=\frac{b_w}{8}P(\rho)+\frac{b_a}{8}A(\rho)+S_{\text{graph}},
$$

donde $P$ son parámetros, $A$ activaciones persistidas (si las hay), $b_w,b_a$ bits por peso/activación (32 FP32, 8 INT8, 16 FP16) y $S_{\text{graph}}$ el overhead de protobuf, escalas, zero-points y nodos no cuantizados.

Para una convolución:

$$
P_\ell=\frac{C_{\text{out}}C_{\text{in}}k^2}{g}+C_{\text{out}},\qquad \operatorname{MACs}_\ell=\frac{HWC_{\text{out}}C_{\text{in}}k^2}{g}.
$$

En poda uniforme de canales con ratio $p$, la reducción de parámetros es aproximadamente

$$
\frac{P_{\text{after}}}{P_{\text{before}}}\approx(1-p)^2,
$$

porque se reduce la entrada y la salida de las capas acopladas. Un $p=0.10$ de canales reduce ~19 % de parámetros; un $p=0.20$ reduce ~36 %. **No confundir $p$ (canales) con reducción de parámetros.**

### 3.3 RAM

$$
M(\rho)\ge \max_t \sum_{v\in\text{live}(t)}\text{bytes}(v)+M_{\text{runtime}},
$$

donde $\text{live}(t)$ son los tensores vivos en el paso $t$. ONNX Runtime reserva un arena allocator; por eso $M$ se mide con `ru_maxrss`/`VmHWM`, no se calcula solamente.

---

## 4. Poda estructurada

### 4.1 Por qué no poda no estructurada

En un kernel denso, la convolución recorre todos los índices:

$$
y_o=\sum_{c,k}W_{o,c,k}x_{c,k}+b_o.
$$

Un peso en cero se sigue cargando y multiplicando; la latencia depende de $C_{\text{in}},C_{\text{out}},k^2$, no del número de ceros. Para aprovechar la esparsidad haría falta un formato disperso y un kernel que la explote; NEON no tiene dot product disperso. **La poda no estructurada no reduce la latencia en kernels densos; la estructurada sí reduce dimensiones.**

### 4.2 Importancia

Para un grupo $g$, la importancia L2 agregada es

$$
I_g=\sqrt{\sum_{(\ell,j)\in g}\|W_{\ell,j}\|_2^2}.
$$

Alternativas:

| Criterio | Fórmula | Costo | Uso |
|---|---|---|---|
| L1/L2 por filtro | $\|W_{\ell,o}\|_p$ | Barato | Base |
| BN gamma | $|\gamma_{\ell,o}|$ | Barato | Solo si se entrenó con L1 sobre $\gamma$ |
| Taylor | $|g_{\ell,o}^\top w_{\ell,o}|$ | Una pasada backward | Reordenar si hay datos |
| Group magnitude | $\sqrt{\sum_{(\ell,j)\in g}\|W_{\ell,j}\|_2^2}$ | Barato | **Recomendado** |

Se usa **L2 por grupo** porque es determinista, barato y coincide con `GroupMagnitudeImportance` de Torch-Pruning. Taylor se reserva para un refinamiento opcional; no se usa con pocos datos.

### 4.3 Poda global vs jerárquica

- **Global:** ordenar todos los grupos y eliminar una fracción global. Puede concentrar la poda en capas sensibles.
- **Por capa:** mismo ratio en todos los grupos; seguro pero subóptimo.
- **Jerárquica (recomendada):** presupuesto por macro-grupo, poda global dentro de cada uno. Es la formulación de §2.3.

### 4.4 El parche `C2f_v2`

`C2f.forward` usa `torch.chunk(2,1)`, que DepGraph no puede atribuir a una rama. Sin parche, la poda es un no-op (verificado: 45 grupos, 0 reducción). La solución es separar `cv1` en `cv0` y `cv1`:

$$
y=[\operatorname{Conv}_{0}(x),\operatorname{Conv}_{1}(x)],\qquad y.\text{extend}(\text{Bottleneck}_i(y[-1])),\qquad \text{out}=\operatorname{Conv}_{2}(\operatorname{cat}(y)).
$$

La equivalencia numérica verificada es $ \max|\Delta|=4.8\times10^{-7} $. Con el parche, la poda del 10 % de canales redujo:

| Métrica | Antes | Después | Ratio |
|---|---:|---:|---:|
| Parámetros | 3.157.200 | 2.537.216 | 0.804 |
| MACs | 4.402.208.000 | 3.530.118.400 | 0.802 |
| Tamaño ONNX | 12.85 MB | 10.35 MB | 0.805 |

**Implementación:** `scripts/test_pruning.py` (adaptación del ejemplo oficial a Ultralytics 8.4.220).

### 4.5 Herencia de pesos

Al eliminar canales, los pesos que sobreviven se obtienen por slicing:

$$
W'=W[S_{\text{out}},:,:,:][:,:,S_{\text{in}},:,:],\qquad b'=b[S_{\text{out}}],
$$

y de forma análoga para $\gamma,\beta,\mu,\sigma^2$ de BN. No hay reentrenamiento en el screening. La caída de mAP mide el daño; si un candidato queda justo por debajo de $\Delta$, se puede probar reconstrucción por mínimos cuadrados antes de descartarlo:

$$
\min_{W'}\|Y-W'X'\|_F^2+\lambda\|W'\|_F^2.
$$

Es una regresión por capa, sin retropropagación; si se usa, se documenta como variante distinta de la herencia pura.

---

## 5. Cuantización

### 5.1 Cuantización afín

$$
q=\operatorname{clamp}\left(\operatorname{round}\left(\frac{x}{s}\right)+z,\;q_{\min},\;q_{\max}\right),\qquad \hat x=s(q-z).
$$

Asimétrico:

$$
s=\frac{x_{\max}-x_{\min}}{2^b-1},\qquad z=\operatorname{round}\left(-\frac{x_{\min}}{s}\right).
$$

Simétrico:

$$
s=\frac{\max(|x_{\min}|,|x_{\max}|)}{2^{b-1}-1},\qquad z=0.
$$

Por canal (pesos):

$$
s_{w,o}=\frac{\max_{c,k}|W_{o,c,k}|}{2^{b-1}-1},\qquad \hat W_{o,c,k}=s_{w,o}q_{o,c,k}.
$$

### 5.2 Error

Si $\hat w=w+\delta_w$, $|\delta_w|\le s_w/2$, y $\hat x=x+\delta_x$, $|\delta_x|\le s_x/2$, entonces

$$
|\hat w\hat x-wx|\le |w||\delta_x|+|x||\delta_w|+|\delta_w||\delta_x|,
$$

y sumando $K$ términos:

$$
|y-\hat y|\le \frac{s_w}{2}\|x\|_1+\frac{s_x}{2}\|w\|_1+\frac{K s_w s_x}{4}.
$$

Los **outliers** fuerzan una escala grande y aumentan el error de todos los canales; por eso la cuantización por canal de los pesos es importante.

### 5.3 Calibración

| Método | Idea | Uso |
|---|---|---|
| MinMax | mínimo/máximo observados | Baseline |
| Entropy (KL) | umbral que minimiza KL entre FP32 y cuantizado | Finalistas |
| Percentile | recorta el 99.9–99.99 % | Robusto a outliers |
| MSE | minimiza error cuadrático | No expuesto en ORT; requeriría calibrador propio |

**Protocolo:** 100–500 imágenes de **train**, estratificadas por clase y luz, con el mismo letterbox/normalización que el despliegue. **Nunca** calibrar con val o test.

### 5.4 QDQ vs QOperator

- **QDQ:** `QuantizeLinear`/`DequantizeLinear` alrededor de tensores; portable, default de `quantize_static`.
- **QOperator:** `QLinearConv`, `QLinearMatMul`; menos nodos, más atado a kernels.
- ONNX Runtime recomienda **QDQ S8S8** como primera opción. En ARM conviene medir ambos, pero el punto de partida es QDQ.

### 5.5 Qué soporta realmente la CPU ARM64

- El CPU EP ejecuta **U8U8, U8S8, S8S8**.
- Los kernels INT8 usan `sdot`/`udot` en A55 (hay `asimddp`); no hay `i8mm`.
- **INT16 no es un camino de cómputo general:** `QLinearConv` solo admite 8 bits; `DequantizeLinear` admite int16, pero es almacenamiento/dequantización, no convolución entera de 16 bits. En la práctica, INT16 reduce el archivo pero no acelera.
- **FP16 no acelera en el CPU EP:** el runtime convierte a FP32 y añade casts. Solo reduce tamaño.
- **INT8 no garantiza acelerar:** depende de las islas FP32 (SiLU, Softmax, DFL, concat) y de la calibración. En nuestra placa **sí** aceleró (396→229 ms), pero se midió.

### 5.6 Pitfalls de YOLO

- **NMS:** dejar fuera del grafo; no tiene versión cuantizada fiable y añade ops dinámicas.
- **DFL:** softmax de 16 bins + conv 16→1; sensible. Excluir de la cuantización en la fase 1.
- **Concat/residual:** escalas distintas generan requantizaciones; verificar el grafo.
- **SiLU:** tiene lóbulo negativo; una escala simétrica agresiva lo recorta. Probar U8U8 o excluir.
- **Primera/última capa:** mantener FP32.
- **Tamaño:** no asumir 4×; medir el archivo y los inicializadores.
- **Latencia:** no asumir mejora; medir en la placa.

---

## 6. Búsqueda multiobjetivo

### 6.1 Dominancia y Pareto

$x$ domina a $y$ si

$$
f_i(x)\le f_i(y)\;\forall i,\qquad \exists j:\;f_j(x)<f_j(y).
$$

El frente de Pareto $\mathcal{P}^*$ son las soluciones no dominadas. Para comparar frentes, se usa el hipervolumen:

$$
\operatorname{HV}(\mathcal{S},r)=\Lambda\left(\bigcup_{x\in\mathcal{S}}\prod_{i=1}^{m}[f_i(x),r_i]\right),
$$

con $r$ un punto de referencia que domina a todos los candidatos y objetivos normalizados. El HV es monótono respecto a la dominancia, pero sensible a la escala y a $r$; fijarlos antes de comparar.

### 6.2 Algoritmo multi-fidelidad

**Los 12–16 candidatos con mAP son la fase cara, no todo el algoritmo.** La optimización evalúa miles de configuraciones en un proxy barato y solo unas pocas con mAP y hardware.

**Espacio de búsqueda.** 5 macro-grupos con ratios de 0.40 a 1.00 en pasos de 0.05, con cotas $B12\ge0.80$, $B3\ge0.60$, $B4\ge0.50$, $B5\ge0.40$, $N\ge0.60$. El número de combinaciones factibles es **57.915**; con paso de 0.10, 3.150. Si se usaran los 45 grupos de DepGraph en vez de 5 macro-grupos, el espacio sería inmanejable; por eso se jerarquiza.

| Nivel | Qué se evalúa | Costo | Cantidad |
|---|---|---|---|
| 0 | Proxy: params, MACs, tamaño, RAM proxy, latencia roofline | ms/config | hasta 58k, o 2.000–5.000 muestras LHS |
| 1 | **NSGA-II sobre el proxy**: población 40–60, 30–50 generaciones | s/min | 1.200–3.000 evaluaciones; frente de ~100–200 puntos |
| 2 | Poda real + mAP con pesos heredados + filtro $\Delta$/recall | ~1–2 min/candidato | 12–16 diversos |
| 3 | Medición física completa | ~40 s + enfriamiento | 3–5 finalistas |
| 4 | Refinamiento local ($\pm1$–2 pasos por macro-grupo) | variable | opcional, una ronda |

**Por qué no exhaustivo.** El mAP sobre 2.198 imágenes cuesta ~1–2 min; 58k candidatos serían ~40 días. Una medición física de 100 runs cuesta ~40 s + enfriamiento; otros ~40 días. El proxy cuesta milisegundos. La optimización es multi-fidelidad por costo, no por comodidad.

**Qué es “la mejor”.** No hay un único mejor en multiobjetivo. Se reporta el frente Pareto y se elige con la regla lexicográfica: minimizar latencia sujeto a $\operatorname{mAP}\ge\operatorname{mAP}_0-\Delta$, $RAM\le M_{\lim}$, $S\le S_{\lim}$; en empate, tamaño; luego RAM. Repetir para $\Delta=0.01,0.02,0.03,0.05$ muestra el compromiso; el $\Delta$ final se congela antes de buscar.

### 6.2.1 Algoritmos candidatos

| Técnica | Uso | Comentario |
|---|---|---|
| LHS/Sobol | Baseline de muestreo | Barato, sin modelo; útil para comparar |
| **NSGA-II sobre proxy** | **Algoritmo principal** | Multiobjetivo, variables enteras, restricciones; 1.200–3.000 evaluaciones |
| GP-BO / TPE | Refinamiento local | 5D, discreto y ruidoso; no es identificable con 15 puntos |
| Successive halving | Asignar repeticiones | 20 → 100 → 500 mediciones de los finalistas |
| Regresión roofline | Surrogate de latencia | Se calibra con 10–15 mediciones cortas; se valida con Spearman |
| Búsqueda local | Refinamiento del frente | Perturbar ±1–2 pasos; una sola ronda |

**Herramientas:** `pymoo` u Optuna para NSGA-II; `torch-pruning` para materializar; `scipy`/`scikit-learn` para la regresión y la correlación.

**Advertencia:** la ganancia de la asignación por grupos frente a la poda uniforme **es la hipótesis del proyecto**; no hay un porcentaje garantizado. Se mide y se reporta, incluso si el resultado es que la poda uniforme es igual de buena.

### 6.3 Elección de $\Delta$

1. Medir $\operatorname{mAP}_{50:95}$ del baseline en validación y su IC bootstrap al 95 %.
2. Fijar

$$
\Delta=\max\left(0.01,\;\text{semiancho del IC}\right).
$$

3. Añadir restricciones por clase:

$$
\operatorname{recall}_c\ge0.95\,\operatorname{recall}_c^0,\qquad \operatorname{AP}_c\ge\operatorname{AP}_c^0-0.05.
$$

4. Congelar $\Delta$ y las cotas antes de ver candidatos. No cambiarlas después.

**Justificación:** un $\Delta$ menor que el ruido de validación produce selección aleatoria; uno mucho mayor permite degradar el modelo sin que se note. Para conteo de billetes, el recall por denominación importa más que el mAP global: una clase perdida sesga el valor total.

### 6.4 Regla de decisión

Lexicográfica:

$$
\min \tilde T\quad\text{s.t.}\quad \operatorname{mAP}\ge\operatorname{mAP}_0-\Delta,\; \tilde S\le0.5,\; \tilde M\le1.0,
$$

donde $\tilde T=T/T_0$, $\tilde S=S/S_0$, $\tilde M=M/M_0$. Si hay empate estadístico en latencia, minimizar tamaño; luego RAM. No usar una suma ponderada con pesos elegidos después de ver los resultados.

### 6.5 Evitar sobreajuste a validación

- Pre-registrar el grid, $\Delta$, las cotas y la regla.
- Validación solo para seleccionar; test una vez al final.
- Evaluar todos los candidatos con el mismo val; comparaciones pareadas.
- Una sola ronda adaptativa.
- Reportar el sesgo de selección (el mejor de $K$ está sesgado).
- No calibrar en val/test.
- 5-fold CV solo para el finalista, no para los 14.

---

## 7. Estrategia experimental concreta

### 7.1 Etapas

| Etapa | Qué se hace | Salida | Costo |
|---|---|---|---|
| 0 | Línea base YOLOv8n | mAP, latencia, RSS, tamaño, temperatura | 1 día |
| 1 | DepGraph + macro-grupos | grupos, cotas, candidatos | 1 día |
| 2 | LHS/proxy 200–1000 | frente Pareto proxy | 1 día |
| 3 | 12–16 candidatos con mAP heredado | conjunto factible | 2–3 días |
| 4 | 3–5 finalistas en la placa | latencia/RSS/temperatura reales | 1–2 días |
| 5 | Fine-tuning de 0–1 finalista | mAP recuperado | 1–2 días |
| 6 | Test final + video | tabla comparativa | 1 día |

### 7.2 Candidatos ilustrativos

Macro-grupos $B12,B3,B4,B5,N$; ratios conservados. Ajustar tras la línea base; no son definitivos.

| ID | B12 | B3 | B4 | B5 | N | Nota |
|---|---:|---:|---:|---:|---:|---|
| A1 | 0.90 | 0.90 | 0.90 | 0.90 | 0.90 | uniforme 10 % |
| A2 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | uniforme 20 % |
| A3 | 0.90 | 0.80 | 0.65 | 0.55 | 0.80 | backbone agresivo |
| A4 | 0.80 | 0.70 | 0.70 | 0.70 | 0.60 | neck agresivo |
| A5 | 1.00 | 0.90 | 0.80 | 0.70 | 0.90 | conservador |
| L1 | 0.90 | 0.70 | 0.60 | 0.50 | 0.70 | |
| L2 | 0.80 | 0.90 | 0.70 | 0.60 | 0.80 | |
| L3 | 0.85 | 0.75 | 0.80 | 0.50 | 0.65 | |
| L4 | 0.95 | 0.65 | 0.70 | 0.55 | 0.75 | |
| L5 | 0.80 | 0.80 | 0.60 | 0.70 | 0.85 | |
| L6 | 0.90 | 0.85 | 0.75 | 0.45 | 0.60 | |
| L7 | 0.85 | 0.90 | 0.65 | 0.65 | 0.70 | |
| L8 | 0.95 | 0.70 | 0.85 | 0.60 | 0.80 | |
| L9 | 0.75 | 0.85 | 0.75 | 0.55 | 0.75 | |

### 7.3 Criterios de aceptación

- $\operatorname{mAP}_{50:95}\ge\operatorname{mAP}_0-\Delta$.
- $\operatorname{recall}_c\ge0.95\,\operatorname{recall}_c^0$ para las 6 clases.
- Latencia mediana ≤ 300 ms en 8 hilos (objetivo de demo; ajustable).
- p95 ≤ 1.2× mediana (estabilidad).
- RSS pico ≤ 512 MB.
- Sin throttling severo (frecuencia ≥90 % de la máxima, temperatura <85 °C).
- ONNX carga y ejecuta en ORT ARM64 con la misma configuración.

---

## 8. Protocolo de medición

### 8.1 Definiciones

- **Latencia del modelo:** `session.run` con entrada fija, batch 1, sin carga, pre/post ni NMS.
- **Latencia extremo a extremo:** captura + preprocesamiento + inferencia + NMS + dibujo.
- **FPS:** $1/T$ del modelo; para el pipeline, el inverso del tiempo entre frames procesados.
- **Tamaño:** bytes del `.onnx` y de los inicializadores.
- **RAM pico:** `ru_maxrss` / `VmHWM` del proceso.
- **MACs/params:** convención declarada; FLOPs = 2×MACs para convoluciones.

### 8.2 Preparación

- Detener o registrar los contenedores; anotar `load average`.
- Fijar versión de ORT, opset, nivel de optimización, hilos y gobernador.
- Batch 1, 640×640, mismo preprocesamiento.
- Enfriar hasta una temperatura base (<50 °C) y registrar temperatura/frecuencia.
- No usar `/tmp` (tmpfs) para modelos.

### 8.3 Medición

- 20–50 warmups; 100–500 runs; guardar cada tiempo.
- Reportar mediana, p95, p99, IQR, mín/máx; media/SD solo si la distribución es simétrica (no suele serlo).
- IC bootstrap para mediana/p95.
- Comparaciones pareadas por iteración (A/B intercalados) para cancelar deriva térmica.
- Hilos: 4 (clúster 1.8 GHz) y 8 (0–7); documentar afinidad.
- Gobernador: `ondemand` (real) o `performance` (reproducible); registrar.
- Temperatura/frecuencia a 1 Hz durante la corrida.
- Descartar corridas con caída de frecuencia >10 % o temperatura >85 °C, o reportarlas.

### 8.4 Pitfalls

- No normalidad de la latencia → mediana/p95.
- Autocorrelación → bloques/intercalado.
- Deriva térmica → aleatorizar orden, enfriar.
- Carga de fondo → contenedores/SSH.
- Comparaciones múltiples → Holm/BH o comparación primaria preespecificada.
- Winner's curse → test final y reporte del sesgo.
- Caché → warmup; primera inferencia más lenta.
- Dependencia de la entrada → imágenes reales fijas, no ruido, para el pipeline.
- Unidades → ms/s, MB/MiB, MACs/FLOPs.

---

## 9. Línea base empírica (esta placa)

Medición propia, 640×640, batch 1, 20 warmup + 100 runs, contenedores detenidos, temperatura inicial ~50 °C:

| Modelo | 8 hilos (0–7) | 4 hilos (4–7) | Tamaño | RSS |
|---|---:|---:|---:|---:|
| YOLOv8n FP32 | 396.5 ms / 2.52 FPS | 521.9 ms / 1.92 FPS | 12.85 MB | 128 MB |
| Podado 10 % FP32 | 330.2 ms / 3.03 FPS | 440.6 ms / 2.27 FPS | 10.35 MB | 121 MB |
| YOLOv8n INT8 | 229.0 ms / 4.37 FPS | 272.6 ms / 3.67 FPS | 3.60 MB | 134 MB |
| Podado+INT8 | 210.0 ms / 4.76 FPS | 246.9 ms / 4.05 FPS | 2.97 MB | 128 MB |

**Interpretación:**

- La poda del 10 % de canales reduce ~16–17 % la latencia, no el 20 % de los MACs. La latencia no es proporcional.
- INT8 reduce ~42 % (FP32→INT8) y ~37 % (podado→podado+INT8). El hardware tiene `asimddp`; el runtime lo usa.
- La combinación reduce 47 % (396→210 ms) y 77 % el tamaño (12.85→2.97 MB).
- 8 hilos gana en mediana pero calienta a 80–83 °C; 4 hilos es más estable.
- El p99 se degrada por throttling; hay que reportarlo y añadir refrigeración.

**Nota:** estos resultados usan pesos COCO, no el modelo de billetes; sirven para validar runtime y poda, no para reportar precisión del proyecto.

---

## 10. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| La poda rompe concat/residual | DepGraph + `check_pruning_group` + forward antes de mAP |
| `C2f` bloquea la poda | `C2f_v2` (implementado y validado) |
| INT8 no acelera | Medir; si no, quedarse en FP32 podado; no asumir |
| Islas FP32 en el grafo | Inspeccionar nodos; excluir cabeza/DFL |
| Throttling térmico | Enfriar, ventilador, registrar frecuencia/temperatura |
| Sobreajuste a validación | Pre-registrar, test único, bootstrap pareado |
| Cambio de versión de ORT | Fijar versión y repetir la línea base |
| Pérdida de precisión por poda | Empezar moderado, Δ antes de buscar, fine-tuning de un finalista |
| Generalización a varios billetes | Reportar aparte; no usar video como sustituto del test |

---

## 11. Referencias

- Fang et al., *DepGraph: Towards Any Structural Pruning*, CVPR 2023: https://arxiv.org/abs/2301.12900
- Torch-Pruning: https://github.com/VainF/Torch-Pruning
- Li et al., *Pruning Filters for Efficient ConvNets*: https://arxiv.org/abs/1608.08710
- Liu et al., *Network Slimming*: https://arxiv.org/abs/1708.06519
- Molchanov et al., *Pruning CNNs for Resource Efficient Inference*: https://arxiv.org/abs/1611.06440
- He et al., *Channel Pruning for Accelerating Very Deep Neural Networks*: https://arxiv.org/abs/1707.06168
- Hoefler et al., *Sparsity in Deep Learning*: https://arxiv.org/abs/2102.00554
- Williams et al., *Roofline*: https://doi.org/10.1145/1498765.1498785
- ONNX Runtime, quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- ONNX Runtime, float16: https://onnxruntime.ai/docs/performance/model-optimizations/float16.html
- ONNX Runtime, threading: https://onnxruntime.ai/docs/performance/tune-performance/threading.html
- ONNX `QLinearConv`: https://onnx.ai/onnx/operators/onnx__QLinearConv.html
- Deb et al., *NSGA-II*: https://doi.org/10.1109/4235.996017
- Zitzler & Thiele, *Hypervolume*: https://doi.org/10.1109/4235.797969
- Jamieson & Talwalkar, *Successive Halving*: https://arxiv.org/abs/1502.07943
- Cawley & Talbot, *Selection bias*: https://jmlr.org/papers/v11/cawley10a.html
- Evidencia propia: `results/toolchain/pruning_test.json`, `results/pi_bench/all_runs.csv`, `hardware.md` §12.
