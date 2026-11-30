# Deck — Optimización de un detector de billetes para baja visión

- **Repositorio:** <https://github.com/juan-villota-b/reconocimiento-de-billetes>
- **Demo HTTPS:** <https://orange-server.tail3e4997.ts.net:8443/billetes/>

Presentación Slidev de 30 slides, organizada en cinco actos:

1. **Contexto** — baja visión y estado del arte.
2. **Modelo** — dataset, YOLOv8n, anatomía, perfil de cómputo y costo real en la placa.
3. **Problema y formulación** — “ya cabe pero no rinde”, variables, objetivos, restricciones y Pareto.
4. **Optimización** — poda y otras técnicas descartadas (INT4/INT2/FP16/QAT/KD/NAS/NPU), B2, NSGA-II, INT8, resolución, hardware y descomposición.
5. **Resultados y generalización** — mAP, latencia, tamaño, RAM, demo, decisión, alcance (no es el óptimo global) y portabilidad.

## Cómo correrlo

En esta máquina `node` no está en el `PATH` por defecto; hay que agregarlo:

```bash
export PATH="$HOME/.local/share/pnpm/bin:$HOME/.local/share/node26/bin:$PATH"
cd slides/billetes-optimizacion
pnpm install
pnpm dev       # http://localhost:3030
pnpm build     # dist/
pnpm export    # slides.pdf
```

## Dónde está la evidencia

- `slides.md`: el deck completo, con notas de orador en comentarios `<!-- ... -->`.
- `slides.pdf`: export listo para proyectar o imprimir.
- `guion-5min.md`: guion corto de exposición y frases clave para la defensa.
- `public/`: figuras del proyecto y gráficas generadas para el deck.
- `../..`: repositorio del proyecto; las rutas de evidencia están citadas en las slides.

## Notas de diseño

- Tema `default`, `colorSchema: light`, 16:9, `canvasWidth: 980`.
- Paleta sobria: azul marino, gris acero, blanco, verde petróleo y rojo apagado.
- Las notas de orador están al final de cada slide; se ven en el modo presentador de Slidev (`pnpm dev` + tecla `p`).
- Las tablas densas usan 9–11 px para caber en la diapositiva; el PDF es la referencia de legibilidad.
- Las gráficas `pareto_pc.png`, `pi_latency.png`, `waterfall.png`, `per_class_delta.png`,
  `resolution_latency.png`, `fps.png`, `block_macs.png`, `size.png` y `pruning_attempt.png`
  se generaron a partir de `experiments/opt/b2/results_384.json` y de los JSON de
  `results/pi_bench/b2/`.

## Fuentes externas

Las referencias [1]–[18] están al final del deck. Las fuentes principales son:

- OMS, ceguera y discapacidad visual (2026).
- Bandara, *Money Recognition for the Visually Impaired: Sri Lankan Banknotes* (arXiv:2502.14267).
- Ghanem et al., *Recognizing Egyptian currency for people with visual impairment* (Scientific Reports, 2025).
- Pachón et al., *Fake Banknote Recognition Using Deep Learning* (Applied Sciences, 2021) y el trabajo de poda (2023).
- El Zeinaty et al., *Designing Object Detection Models for TinyML* (arXiv:2508.08352).
- ONNX Runtime, *Quantize ONNX models*.
- Arm, *Exploring the Arm dot product instructions*; *Is INT8 Portable?* (arXiv:2609.16085).
- Ultralytics, *YOLOv8*; Torch-Pruning; DepGraph (CVPR 2023).
