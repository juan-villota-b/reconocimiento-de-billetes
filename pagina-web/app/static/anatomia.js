/* Anatomy page: all numbers come from static/anatomia/anatomia.json. */
(() => {
  "use strict";

  const { el, fixed } = window.Billetes;

  document.addEventListener("DOMContentLoaded", init);

  async function init() {
    try {
      const response = await fetch("static/anatomia/anatomia.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      render(data);
    } catch (error) {
      const box = document.getElementById("anatomy-error");
      box.hidden = false;
      box.textContent = `No se pudo cargar la anatomía: ${error.message}`;
      document.getElementById("anatomy-footer").textContent = "Anatomía · no disponible";
    }
  }

  function setImage(id, name, alt) {
    const node = document.getElementById(id);
    node.src = `static/anatomia/${name}`;
    node.alt = alt;
  }

  function kvNodes(entries) {
    return entries.map(([key, value]) =>
      el("div", {}, el("dt", { text: key }), el("dd", { text: String(value) }))
    );
  }

  function render(data) {
    const first = data.first_conv;
    const quant = data.quant;
    const head = data.class_head;

    setImage("filters-img", first.images.filters, "Galería de los 16 filtros de la primera convolución");
    setImage("weights-img", first.images.fp32, "Matriz de pesos 16 por 27 de la primera convolución");
    document.getElementById("first-stats").replaceChildren(
      ...kvNodes([
        ["forma", first.shape.join(" × ")],
        ["pesos", first.weights],
        ["sesgos", first.bias],
        ["media", fixed(first.stats_fp32.mean, 3)],
        ["σ", fixed(first.stats_fp32.std, 3)],
        ["rango", `${fixed(first.stats_fp32.min, 3)} … ${fixed(first.stats_fp32.max, 3)}`],
        ["|w| máx", fixed(first.vmax, 3)],
      ])
    );

    setImage("class-head-img", head.image, "Matriz de pesos de la cabeza de clases, 6 por 80");
    document.getElementById("class-stats").replaceChildren(
      ...kvNodes([
        ["forma", head.shape.join(" × ")],
        ["parámetros", head.params.toLocaleString("es-CO")],
        ["clases", head.classes.length],
        ["|w| máx", fixed(head.vmax, 4)],
      ])
    );

    setImage("int8-fp32-img", first.images.fp32, "Matriz de pesos FP32");
    setImage("int8-int8-img", first.images.int8, "Matriz de pesos INT8 decuantizados");
    setImage("int8-error-img", first.images.error, "Matriz de error absoluto FP32 contra INT8");
    setImage("hist-img", first.images.hist, "Histogramas de pesos FP32 e INT8");
    setImage("scales-img", first.images.scales, "Escalas por canal de la cuantización INT8");
    const scaleMin = Math.min(...quant.scales);
    const scaleMax = Math.max(...quant.scales);
    const zeroMin = Math.min(...quant.zero_points);
    const zeroMax = Math.max(...quant.zero_points);
    document.getElementById("quant-stats").replaceChildren(
      ...kvNodes([
        ["error máximo", fixed(quant.max_abs_error, 4)],
        ["error medio", fixed(quant.mean_abs_error, 5)],
        ["error relativo", `${fixed(quant.relative_error * 100, 2)} %`],
        ["escala mín.", scaleMin.toExponential(2)],
        ["escala máx.", scaleMax.toExponential(2)],
        ["zero point", `${zeroMin} … ${zeroMax}`],
        ["canales", quant.scales.length],
      ])
    );

    document.getElementById("sample-img").src = data.sample.image;
    document.getElementById("sample-caption").textContent = data.sample.caption;
    const grid = document.getElementById("activation-grid");
    grid.replaceChildren();
    for (const stage of data.probe.stages) {
      const height = stage.shape[2];
      const width = stage.shape[3];
      grid.append(
        el(
          "figure",
          { class: "activation-card" },
          el("img", {
            src: `static/anatomia/${stage.image}`,
            alt: `Mapas de activación de ${stage.label}`,
          }),
          el("figcaption", {
            text: `${stage.label} · ${stage.channels} canales · ${width}×${height} · se muestran ${stage.shown}`,
          })
        )
      );
    }

    const body = document.getElementById("layer-rows");
    body.replaceChildren();
    for (const layer of data.layers) {
      body.append(
        el(
          "tr",
          {},
          el("td", {}, el("code", { text: layer.block })),
          el("td", { text: layer.kind }),
          el("td", { class: "num", text: layer.shape.join(" × ") }),
          el("td", { class: "num", text: layer.params.toLocaleString("es-CO") }),
          el("td", { text: layer.note })
        )
      );
    }

    document.getElementById("anatomy-footer").textContent =
      `${data.probe.stages.length} etapas · ${data.generated}`;
  }
})();
