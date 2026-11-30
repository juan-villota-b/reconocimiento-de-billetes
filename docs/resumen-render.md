# Resumen del proyecto (copia renderizable)

> Copia de `resumen.md` para visores que no renderizan los delimitadores de bloque de LaTeX.
> El original `resumen.md` se conserva sin cambios. Solo se cambiaron los delimitadores de bloque por el delimitador de bloque.

# Resumen del proyecto: optimización de YOLO para reconocimiento de billetes colombianos en Orange Pi 4A

## 1. Problema y propósito

El proyecto busca desarrollar y optimizar un detector de objetos basado en YOLO para **detectar, identificar y contar billetes colombianos**. La demostración final utilizará una cámara que entrega video: el modelo procesará imágenes (frames) y dibujará una caja delimitadora y la denominación estimada para cada billete detectado. A partir de las detecciones de un frame se podrá calcular cuántos billetes hay de cada denominación y, como función derivada, el valor total del efectivo visible.

El objeto principal de investigación no es construir una aplicación comercial ni un sistema completo de seguimiento, sino **reducir el costo de inferencia de una red YOLO y comprobar el efecto de esa reducción en hardware embebido real**.

La optimización se realiza sobre el procesamiento de cada imagen. El video en tiempo real será el escenario de demostración y validación final.

### Alcance inicial

- Detectar y clasificar las denominaciones presentes en el dataset.
- Contar las detecciones de cada frame.
- Ejecutar el modelo en la CPU de una Orange Pi 4A.
- Comparar el modelo original con modelos comprimidos.
- Medir precisión, tamaño, parámetros, operaciones, RAM y latencia.

### Fuera del alcance inicial

- Autenticación de billetes genuinos o detección de falsificaciones.
- Una aplicación móvil, producto comercial o interfaz compleja.
- Seguimiento de billetes entre frames (tracking) y conteo acumulado de objetos que entran o salen de escena.
- Despliegue obligatorio en la NPU de la Orange Pi.
- Cuantización INT4/INT2.

## 2. Advertencia importante sobre el dataset y la prueba con varios billetes

El dataset disponible contiene **imágenes individuales: un billete por imagen**. Se utilizará ese dataset para entrenar el detector, sin crear inicialmente un dataset sintético de escenas con varios billetes ni ampliar el conjunto de entrenamiento.

YOLO es un detector y puede producir varias detecciones en una misma imagen, aunque sus imágenes de entrenamiento contengan un único objeto. Sin embargo, esto **no garantiza** que generalice correctamente a escenas con varios billetes. La distribución de la prueba (varios objetos, proximidad, oclusión, fondos y perspectivas) será distinta de la distribución de entrenamiento.

Por tanto:

- La evaluación cuantitativa principal del modelo se hará sobre un conjunto de prueba independiente que conserve las características del dataset individual.
- La prueba con video y varios billetes se reportará como una evaluación adicional de generalización. No se debe afirmar de antemano que el modelo contará correctamente cualquier cantidad de billetes.
- Se debe comprobar que las etiquetas del dataset sean de **detección** (clase y coordenadas de bounding box). Si solo hay una etiqueta de clase por imagen, primero habrá que crear/obtener las cajas delimitadoras; un dataset de clasificación no se puede usar directamente como dataset YOLO de detección.
- Las imágenes de un mismo billete físico o de una misma sesión de captura deben mantenerse en una sola partición para reducir la fuga de información entre entrenamiento, validación y prueba.

El sistema no determinará si un billete es auténtico. Reconocer una denominación mediante una imagen RGB no equivale a verificar sus elementos de seguridad.

## 3. Modelo de aprendizaje automático

### Arquitectura propuesta

Se propone utilizar **YOLOv8s** como candidato inicial para detección de objetos, con transferencia de aprendizaje a partir de pesos preentrenados. No se entrenará desde cero.

Debido a que el computador de desarrollo no tiene GPU dedicada, antes del entrenamiento definitivo se realizará una prueba piloto corta para medir el tiempo por época y comprobar que YOLOv8s es viable en CPU. Si el tiempo o la memoria resultan excesivos, se cambiará a **YOLOv8n antes de fijar la línea base**. No se deben mezclar resultados de variantes diferentes como si fueran el mismo experimento.

La resolución de entrada, el tamaño de batch y las demás condiciones de entrenamiento/despliegue se definirán en la prueba piloto y luego se mantendrán constantes en las comparaciones principales.

### Dataset

Se utilizará un solo dataset, organizado una sola vez en particiones:

```text
billetes_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

Una partición inicial posible es 70 % entrenamiento, 15 % validación y 15 % prueba, ajustable según el tamaño y diversidad reales del dataset. El conjunto `test` se reserva para la evaluación final y no se utiliza para seleccionar candidatos ni ajustar hiperparámetros.

Las clases serán las denominaciones efectivamente presentes en el dataset; se debe verificar su lista y consistencia antes de entrenar.

## 4. Hardware y ejecución local

### Computador de desarrollo

- Procesador: Intel Core i5 de 13.ª generación (modelo exacto pendiente de confirmar).
- RAM: 16 GB.
- Gráficos: integrados; no hay GPU dedicada NVIDIA/CUDA.
- Uso: entrenamiento de referencia, poda, evaluación de candidatos, fine-tuning final, exportación y cuantización.

El entrenamiento se realizará en CPU. Es viable técnicamente, pero puede ser lento. Por eso se hará una prueba piloto y se limitará la cantidad de candidatos y entrenamientos. No se presupone una duración concreta sin medir el procesador, el dataset y la configuración.

### Hardware objetivo

- Orange Pi 4A.
- RAM disponible: 4 GB.
- SoC Allwinner T527, CPU ARM Cortex-A55 de ocho núcleos.
- NPU integrada, que no será obligatoria en la primera versión.
- Almacenamiento NVMe.

**Objetivo inicial de despliegue: CPU ARM de la Orange Pi 4A**, utilizando ONNX Runtime si la compatibilidad del modelo exportado lo permite. La NPU se deja como posible extensión porque su cadena de conversión, controladores y operadores compatibles puede introducir trabajo adicional y riesgo de integración.

### Trabajo sin nube

El entrenamiento y la optimización pueden realizarse localmente. El dataset y los modelos no necesitan subirse a la nube. Se requiere descargar inicialmente los paquetes, dependencias y pesos preentrenados, pero después el flujo puede ejecutarse sin servicios de entrenamiento externos. Los modelos se pueden transferir del PC a la Orange Pi por la red local mediante SSH/SCP o un medio de almacenamiento.

## 5. Núcleo del proyecto: optimización del modelo

La técnica principal será la **poda estructurada de canales**. Como experimento complementario se estudiará la cuantización posterior al entrenamiento, principalmente **INT8**. FP16 podrá evaluarse como comparación de tamaño, pero no se asumirá que acelera la CPU ARM.

### 5.1 Poda estructurada

YOLO contiene convoluciones y bloques con conexiones, divisiones y concatenaciones. La poda debe eliminar canales completos y reconstruir coherentemente las capas dependientes. No basta con poner pesos individuales en cero.

Se utilizará como base técnica Torch-Pruning y su mecanismo DepGraph para gestionar dependencias entre capas. La herramienta es infraestructura para implementar la poda; la parte de optimización del proyecto será decidir qué grupos de canales podar y en qué proporción.

Se comenzará con niveles moderados de poda y una búsqueda pequeña. Por ejemplo, se podrán explorar presupuestos globales iniciales del 5 %, 10 %, 15 % y 20 %, entendidos como puntos de exploración y no como garantías de reducción total de parámetros. La reducción real depende de los bloques afectados y de sus dependencias.

La búsqueda más interesante será asignar diferentes presupuestos a grupos de bloques del backbone y/o neck, conservando inicialmente la cabeza de detección y las dimensiones estructuralmente sensibles cuando sea necesario.

**Poda no estructurada no será la técnica principal:** poner pesos en cero no reduce por sí mismo las dimensiones de las matrices ni garantiza menor latencia en kernels densos convencionales.

### 5.2 Cuantización

Se estudiará la cuantización posterior al entrenamiento (PTQ), sin reentrenar desde cero:

- **INT8:** experimento principal de cuantización. Se utilizará cuantización estática con un conjunto pequeño y representativo de imágenes de calibración. Se comprobará que los operadores y kernels INT8 estén soportados por el proveedor de ejecución de la CPU ARM.
- **FP16:** experimento opcional para comprobar reducción del almacenamiento de pesos. No se asumirá aceleración en CPU; el soporte real depende del runtime y de los kernels disponibles.
- **INT4/INT2:** fuera del alcance.

La cuantización puede reducir el almacenamiento de los pesos (INT8 usa nominalmente 8 bits por valor frente a 32 bits en FP32), pero el tamaño del archivo completo no tiene por qué reducirse exactamente a una cuarta parte. Tampoco está garantizado que INT8 reduzca la latencia: debe medirse en la Orange Pi.

### 5.3 Optimizaciones de despliegue

Se exportarán los modelos a ONNX y se podrán aplicar las optimizaciones estándar del grafo de ONNX Runtime, manteniendo la misma configuración para todos los modelos comparados. Estas optimizaciones son complementarias y no sustituyen la contribución de poda estructurada.

La resolución de entrada se mantendrá fija durante la comparación principal. Reducir de 640 × 640 a otra resolución puede reducir operaciones, pero no comprime los pesos ni los parámetros y afecta la capacidad de detectar billetes pequeños. Por eso no se mezclará con la variable principal de poda en la primera fase.

## 6. Planteamiento matemático de la optimización

### Variables de decisión

Se agrupan determinados bloques podables de YOLO. Para cada grupo `i` se define:

- `n_i`: número de canales que se conservan en el grupo `i`; o
- `r_i`: proporción de canales conservados en ese grupo.

El vector de decisión es:

$$
x=(n_1,n_2,\ldots,n_k) \quad\text{o, equivalentemente,}\quad x=(r_1,r_2,\ldots,r_k).
$$

Las dimensiones deben respetar las dependencias de la arquitectura y, cuando sea conveniente para la ejecución, restricciones de múltiplos de canales (por ejemplo, múltiplos de 8). Los valores permitidos se definirán según los bloques concretos y la herramienta de poda.

La cuantización `q` (FP32, INT8 y, opcionalmente, FP16) se tratará inicialmente como un **factor experimental separado**, no como una variable mezclada con la búsqueda de poda. Primero se selecciona la estructura; después se comparan sus formatos numéricos.

### Objetivos

Una formulación multiobjetivo posible es:

$$
\min_x \; \big[ T_{OPi}(x),\; S(x),\; RAM_{peak}(x) \big]
$$

sujeto a:

$$
mAP_{50:95}(x) \geq mAP_{0}-\Delta,
$$

$$
RAM_{peak}(x) \leq RAM_{limite}.
$$

Donde:

- `T_OPi(x)`: latencia de inferencia por imagen medida en la CPU de Orange Pi.
- `S(x)`: tamaño del modelo desplegable.
- `RAM_peak(x)`: pico de RAM durante la inferencia.
- `mAP_50:95(x)`: calidad de detección en validación.
- `mAP_0`: mAP del modelo original bajo las mismas condiciones.
- `Δ`: pérdida máxima tolerable de mAP, que debe fijarse antes de la búsqueda y justificarse experimentalmente.

MACs y número de parámetros se usarán como métricas auxiliares y filtros de bajo costo. No se supondrá que una reducción de MACs produce una reducción proporcional de latencia.

La frontera de Pareto permite identificar modelos que ofrecen distintos compromisos entre velocidad, tamaño, RAM y calidad. Se podrá utilizar NSGA-II o una búsqueda evolutiva pequeña, pero no se comenzará con miles de candidatos. Primero se hará una exploración controlada y se medirá el costo real de cada etapa.

### Evaluación en dos niveles

1. **PC:** generar el modelo podado, heredar los pesos que permanecen y medir mAP en el conjunto de validación, parámetros y MACs. Esta evaluación no requiere retropropagación.
2. **Orange Pi:** exportar y ejecutar un grupo reducido de candidatos para obtener latencia y RAM reales. La medición física puede alimentar directamente el proceso de selección multiobjetivo.

Para limitar el costo, se propone empezar con aproximadamente 10–15 candidatos en PC y llevar a medición física únicamente los candidatos que superen los filtros de precisión y compresión. La cantidad final se ajustará según los tiempos medidos.

## 7. ¿Cuántos entrenamientos se necesitan?

La metodología se diseña para limitar el trabajo de entrenamiento:

| Actividad | ¿Actualiza pesos mediante entrenamiento? | Cantidad prevista |
|---|---:|---:|
| Prueba piloto de viabilidad (3–5 épocas) | Sí, parcialmente | Una prueba corta; se puede continuar desde su checkpoint |
| Entrenamiento de referencia con transferencia de aprendizaje | Sí | 1 entrenamiento principal |
| Evaluación de cada arquitectura podada sin fine-tuning | No | Varios candidatos, solo inferencia en validación |
| Calibración PTQ INT8 / conversión FP16 | No | Sin entrenamiento |
| Fine-tuning de la mejor arquitectura podada | Sí | 0 o 1, solo si hace falta |
| QAT | Sí | No incluido en el plan base |

Por tanto, el compromiso del proyecto es **un entrenamiento principal y, como máximo, un fine-tuning de una única arquitectura finalista**. La prueba piloto es corta y, si la configuración es viable, se debe continuar desde su checkpoint en vez de empezar innecesariamente desde cero.

No se entrenará cada candidato de poda. La evaluación inicial de candidatos utilizará los pesos heredados del modelo original. Si la pérdida de precisión es demasiado alta, se puede ajustar una sola arquitectura finalista.

QAT se excluye del plan base porque añadiría otra fase de entrenamiento. Solo se consideraría si PTQ INT8 resulta imprescindible y pierde demasiada precisión, y si el tiempo del proyecto lo permite.

## 8. Protocolo de medición

### Línea base

Antes de optimizar se registrará el modelo original:

- mAP50 y mAP50–95.
- Precisión y recall por clase.
- Número de parámetros y MACs.
- Tamaño del archivo FP32.
- Latencia de inferencia en Orange Pi.
- RAM máxima durante la inferencia.
- FPS de inferencia bajo condiciones controladas.

### Benchmark en Orange Pi

Para comparar de forma justa:

1. Utilizar el mismo runtime, versión, resolución de entrada y configuración de hilos.
2. Ejecutar el modelo con batch 1.
3. Realizar inferencias de calentamiento que no se incluyan en la estadística.
4. Medir repetidamente la inferencia y guardar los tiempos individuales.
5. Reportar mediana y percentil 95 de latencia; opcionalmente media y desviación estándar.
6. Registrar RAM, utilización de CPU y temperatura para detectar presión de memoria o throttling térmico.

Como protocolo inicial se pueden realizar 20 inferencias de calentamiento y 100 mediciones por modelo; el número se puede ampliar si las mediciones son inestables.

Se distinguirá entre:

- **Latencia del modelo:** tiempo de inferencia de una imagen, bajo una configuración fija.
- **Latencia extremo a extremo:** captura, preprocesamiento, inferencia, postprocesamiento y visualización.
- **FPS:** frecuencia efectiva de procesamiento. No se debe calcular únicamente como FPS de la cámara.

En el video se puede utilizar una cola de frames pequeña (por ejemplo, conservar el frame más reciente) para evitar acumular imágenes antiguas mientras el modelo procesa. Esta decisión pertenece al programa de demostración, no a la poda del modelo.

## 9. Resultados que se compararán

La tabla final debe incluir al menos:

| Modelo | Precisión | Parámetros | MACs | Tamaño | Latencia Orange Pi | RAM pico |
|---|---:|---:|---:|---:|---:|---:|
| Original FP32 | Medir | Medir | Medir | Medir | Medir | Medir |
| Podado FP32 | Medir | Medir | Medir | Medir | Medir | Medir |
| Original INT8 | Medir | Igual estructura | Según formato | Medir | Medir | Medir |
| Podado + INT8 | Medir | Igual estructura podada | Según formato | Medir | Medir | Medir |
| FP16 (opcional) | Medir | Igual estructura | Igual estructura | Medir | Medir | Medir |

Los resultados de video con varios billetes se presentarán por separado: cantidad detectada por frame, denominaciones reconocidas, valor total cuando aplique, y fallos observados. No se utilizarán esos resultados como sustituto del mAP medido sobre el conjunto de prueba del dataset individual.

## 10. Riesgos y decisiones de control

1. **Entrenamiento CPU lento:** realizar una prueba piloto antes de comprometerse con el entrenamiento completo; reducir batch o elegir YOLOv8n si fuera necesario.
2. **Poda incompatible con la arquitectura:** usar una herramienta con análisis de dependencias (DepGraph) y verificar que el modelo podado pueda ejecutar una inferencia antes de evaluar su precisión.
3. **Pérdida de precisión:** comenzar con poda moderada, establecer `Δ` antes de optimizar y ajustar solo una arquitectura finalista.
4. **MACs no predicen perfectamente la velocidad:** medir latencia física en Orange Pi; no presentar FLOPs como una medición de tiempo.
5. **INT8 no necesariamente acelera:** comprobar soporte de kernels INT8 en el runtime ARM instalado y medir el resultado real.
6. **FP16 puede reducir el archivo sin acelerar CPU:** mantenerlo como comparación opcional de almacenamiento, no como promesa de velocidad.
7. **NPU y controladores:** dejar la NPU fuera del alcance inicial hasta que el flujo CPU esté reproducible.
8. **Generalización a varios billetes:** el dataset individual no garantiza detección robusta de escenas múltiples ni oclusiones; reportar esta limitación en la validación de video.
9. **Temperatura y condiciones de benchmark:** controlar calentamiento, alimentación, número de hilos y carga del sistema para que la comparación sea reproducible.

## 11. Plan de trabajo resumido

1. Verificar formato de etiquetas, clases, ejemplares físicos y particiones del dataset.
2. Instalar localmente PyTorch, Ultralytics, Torch-Pruning, ONNX y ONNX Runtime.
3. Hacer una prueba corta de entrenamiento CPU y confirmar la variante YOLO (v8s o, si es inviable, v8n).
4. Entrenar el modelo base una vez mediante transferencia de aprendizaje.
5. Exportar el modelo original a ONNX y establecer la línea base en PC y Orange Pi.
6. Definir bloques podables, variables `n_i`/`r_i`, tolerancia `Δ` y restricciones de memoria.
7. Generar y evaluar un conjunto pequeño de candidatos podados sin fine-tuning.
8. Medir en Orange Pi los candidatos que superen los filtros iniciales.
9. Seleccionar una arquitectura y realizar un único fine-tuning si es necesario.
10. Comparar FP32, INT8 y, opcionalmente, FP16 mediante conversión/calibración, sin añadir entrenamiento salvo que se decida explícitamente QAT.
11. Ejecutar la validación final con video y documentar los resultados y limitaciones.

## 12. Referencias técnicas iniciales

- Ultralytics — Entrenamiento: https://docs.ultralytics.com/modes/train/
- Ultralytics — Exportación: https://docs.ultralytics.com/modes/export/
- Torch-Pruning — repositorio y DepGraph: https://github.com/VainF/Torch-Pruning
- Torch-Pruning — ejemplos de YOLOv8: https://github.com/VainF/Torch-Pruning/tree/master/examples/YOLOv8
- ONNX Runtime — cuantización: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- ONNX Runtime — optimización del grafo: https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html

---

## Síntesis ejecutiva

El proyecto entrenará localmente un único detector YOLOv8 (v8s como candidato inicial, con v8n como alternativa si el entrenamiento CPU resulta demasiado lento) usando el dataset existente de billetes individuales. El núcleo será desarrollar una estrategia de **poda estructurada de canales** que seleccione qué partes de la arquitectura conservar, evaluando cada candidato con los pesos heredados y sin reentrenarlo. Se buscarán compromisos entre latencia real en Orange Pi 4A, tamaño, RAM y precisión. Después se comparará la cuantización PTQ INT8 y, opcionalmente, FP16. El plan contempla un entrenamiento principal y como máximo un fine-tuning de una única arquitectura finalista; no contempla entrenar cada candidato ni utilizar la nube. La ejecución objetivo inicial será la CPU ARM de la Orange Pi. El video con varios billetes será la demostración final, con la limitación explícita de que el entrenamiento con imágenes individuales no garantiza generalización a escenas con múltiples objetos.
