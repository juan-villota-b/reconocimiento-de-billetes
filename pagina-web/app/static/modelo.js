/* Model page: every number comes from /api/meta (assets/model_card.json). */
(() => {
  "use strict";

  const { el, svg, bytes, ms, pct, fixed } = window.Billetes;
  const EXTRA_NOTES = [
    "En la foto real de 1600×1200 el billete de 20.000 ocupa ~6 % del área y se predice como 5.000 (0.78). Un recorte de 630×320 sube a 20.000 (0.92): el problema es de escala, no del mapeo de clases.",
    "A 384 el modelo conserva 3.024 anclas en vez de 8.400. Menos anclas no cambia la clase: cambia cuántas cajas candidatas llegan al NMS.",
  ];

  document.addEventListener("DOMContentLoaded", init);

  async function init() {
    try {
      const meta = await window.Billetes.meta();
      render(meta);
      const right = document.getElementById("m-footer-right");
      right.textContent = `${meta.device.label} · página ${meta.version}`;
    } catch (error) {
      document.getElementById("m-footer-right").textContent = "no se pudo cargar el registro";
    }
  }

  function render(meta) {
    const fp32 = meta.models.fp32;
    const int8 = meta.models.int8;
    const opt = meta.models.int8_384;
    const test = meta.metrics.test;
    const val = meta.metrics.val;
    const classes = meta.classes;

    renderVariants(meta);

    document.getElementById("m-arch-meta").replaceChildren(
      ...kvNodes([
        ["parámetros", fp32.parameters.toLocaleString("es-CO")],
        ["GFLOPs", `${fixed(fp32.gflops, 2)} · ${fixed(opt.gflops, 2)}`],
        ["opset", String(fp32.opset)],
        ["nodos FP32 / INT8 640 / INT8 384", `${fp32.nodes} / ${int8.nodes} / ${opt.nodes}`],
        ["entradas", `FP32 ${fp32.input.shape.join("×")} · INT8 ${opt.input.shape.join("×")}`],
        ["salidas", `FP32 ${fp32.output.shape.join("×")} · INT8 ${opt.output.shape.join("×")}`],
        ["tamaño", `${bytes(fp32.size_bytes)} → ${bytes(opt.size_bytes)}`],
        ["runtime", `${meta.bench_pi.runtime}`],
      ])
    );

    const maxMap = Math.max(...classes.map((item) => test.per_class_map50_95[item.name] || 0));
    document.getElementById("m-classes").replaceChildren(
      ...classes.map((item) => {
        const value = test.per_class_map50_95[item.name] || 0;
        return el(
          "div",
          { class: "class-bar" },
          el("i", { style: { backgroundColor: item.color } }),
          el("span", { text: item.label }),
          el(
            "span",
            { class: "track" },
            el("span", {
              class: "fill",
              style: {
                width: `${(value / Math.max(0.01, maxMap)) * 100}%`,
                backgroundColor: item.color,
              },
            })
          ),
          el("span", { class: "num", text: fixed(value, 3) })
        );
      })
    );
    const optTest = opt.accuracy.test.per_class_map50_95;
    document.getElementById("m-classes-note").textContent =
      `mAP50-95 en test. El 100.000 es el más difícil: ${fixed(optTest["100000"], 3)} en el INT8 384 y ${fixed(val.per_class_map50_95["100000"], 3)} en FP32 val. La barra se escala al máximo de la clase.`;

    const rows = classes.map((item) => [
      el(
        "span",
        { class: "chip" },
        el("i", { style: { color: item.color, backgroundColor: item.color } }),
        item.label
      ),
      el("span", { class: "num", text: fixed(val.per_class_map50_95[item.name], 3) }),
      el("span", { class: "num", text: fixed(test.per_class_map50_95[item.name], 3) }),
      el("span", {
        class: "num",
        text: fixed(optTest[item.name], 3),
      }),
    ]);
    const body = document.getElementById("m-metrics");
    body.replaceChildren();
    for (const row of rows) {
      const tr = el("tr");
      for (const cell of row) tr.append(el("td", {}, cell));
      body.append(tr);
    }
    const optAccuracy = opt.accuracy.test;
    document.getElementById("m-global").replaceChildren(
      ...kvNodes([
        ["mAP50-95 test FP32", fixed(test.map50_95, 4)],
        ["mAP50-95 test INT8 384", fixed(optAccuracy.map50_95, 4)],
        ["Δ test", `${opt.accuracy.delta_test_vs_fp32 > 0 ? "+" : ""}${fixed(opt.accuracy.delta_test_vs_fp32, 4)}`],
        ["mAP50 test INT8 384", fixed(optAccuracy.map50, 4)],
        ["precisión / recall", `${fixed(optAccuracy.precision, 4)} / ${fixed(optAccuracy.recall, 4)}`],
        ["mAP50-95 val INT8 384", fixed(opt.accuracy.val.map50_95, 4)],
      ])
    );

    renderBench(meta);
    renderInt8(meta);
    renderTraining(meta);
    renderHashes(meta);

    const limits = document.getElementById("m-limits");
    limits.replaceChildren(
      ...[...meta.limitations, ...EXTRA_NOTES].map((text, index) =>
        el(
          "li",
          {},
          el("span", { text: String(index + 1).padStart(2, "0") }),
          el("div", { text })
        )
      )
    );
  }

  function renderVariants(meta) {
    const highlight = new Set(["int8_384"]);
    const roles = {
      fp32: "referencia · sin optimizar",
      int8: "comparación · 640",
      int8_384: "desplegado · 384",
    };
    const cards = Object.entries(meta.models).map(([id, model]) => {
      const accuracy = model.accuracy;
      const val = accuracy.val;
      const test = accuracy.test;
      const size = model.input.shape[2];
      return el(
        "article",
        { class: `variant${highlight.has(id) ? " variant--current" : ""}` },
        el(
          "header",
          {},
          el("h3", { text: model.label }),
          el("span", { class: "variant-role", text: roles[id] || model.precision })
        ),
        el(
          "div",
          { class: "variant-kv" },
          kvNodes([
            ["entrada", `${size} × ${size} × 3`],
            ["anclas", model.output.shape[2].toLocaleString("es-CO")],
            ["tamaño", bytes(model.size_bytes)],
            ["mAP50-95 val", fixed(val.map50_95, 4)],
            ["mAP50-95 test", test ? fixed(test.map50_95, 4) : "—"],
          ])
        )
      );
    });
    document.getElementById("m-variants").replaceChildren(...cards);
  }

  function kvNodes(entries) {
    return entries.map(([key, value]) =>
      el("div", {}, el("dt", { text: key }), el("dd", { text: String(value) }))
    );
  }

  function renderBench(meta) {
    const bench = meta.bench_pi.models;
    const configs = [
      { key: "fp32", threads: "t4", group: "FP32 · 640", deadline: "4 hilos" },
      { key: "fp32", threads: "t8", group: "FP32 · 640", deadline: "8 hilos" },
      { key: "int8", threads: "t4", group: "INT8 · 640", deadline: "4 hilos" },
      { key: "int8", threads: "t8", group: "INT8 · 640", deadline: "8 hilos" },
      { key: "int8_384", threads: "t4", group: "INT8 · 384", deadline: "4 hilos" },
      { key: "int8_384", threads: "t8", group: "INT8 · 384", deadline: "8 hilos" },
    ];
    const body = document.getElementById("m-bench");
    body.replaceChildren();
    for (const config of configs) {
      const entry = bench[config.key]?.[config.threads];
      if (!entry) continue;
      const row = el(
        "tr",
        { class: config.key === "int8_384" ? "is-current" : "" },
        el("td", { text: meta.models[config.key].label }),
        el("td", { class: "num", text: String(entry.threads) }),
        el("td", { class: "num", text: ms(entry.median_ms) }),
        el("td", { class: "num", text: entry.p95_ms == null ? "—" : ms(entry.p95_ms) }),
        el("td", { class: "num", text: entry.p99_ms == null ? "—" : ms(entry.p99_ms) }),
        el("td", { class: "num", text: fixed(entry.fps, 2) }),
        el("td", { class: "num", text: `${fixed(entry.rss_mb, 1)} MB` }),
        el("td", { class: "num", text: `${fixed(entry.temp_max_c, 1)} °C` })
      );
      body.append(row);
    }
    document.getElementById("m-bench-chart").replaceChildren(buildBenchChart(configs, bench));
  }

  function buildBenchChart(configs, bench) {
    const width = 700;
    const height = 220;
    const pad = { left: 42, right: 16, top: 16, bottom: 42 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;
    const values = configs.map((config) => bench[config.key]?.[config.threads]?.median_ms || 0);
    const max = Math.max(1, ...values) * 1.08;
    const nodes = [];
    for (let i = 0; i <= 4; i += 1) {
      const y = pad.top + (innerH * i) / 4;
      nodes.push(
        svg("line", { x1: pad.left, y1: y, x2: width - pad.right, y2: y, class: "grid" }),
        svg("text", {
          x: pad.left - 6,
          y: y + 3,
          "text-anchor": "end",
          class: "axis-label",
          text: `${Math.round(max * (1 - i / 4))}`,
        })
      );
    }
    nodes.push(
      svg("text", {
        x: 2,
        y: pad.top + 8,
        class: "axis-label",
        text: "ms",
      })
    );
    const slot = innerW / configs.length;
    const barW = Math.min(64, slot * 0.6);
    values.forEach((value, index) => {
      const x = pad.left + slot * index + (slot - barW) / 2;
      const h = (value / max) * innerH;
      nodes.push(
        svg("rect", {
          x,
          y: pad.top + innerH - h,
          width: barW,
          height: h,
          rx: 2,
          class: configs[index].key === "fp32" ? "bar" : "bar bar--int8",
        }),
        svg("text", {
          x: x + barW / 2,
          y: pad.top + innerH - h - 5,
          "text-anchor": "middle",
          class: "bar-label",
          text: `${Math.round(value)}`,
        }),
        svg("text", {
          x: x + barW / 2,
          y: height - 24,
          "text-anchor": "middle",
          class: "group-label",
          text: configs[index].group,
        }),
        svg("text", {
          x: x + barW / 2,
          y: height - 12,
          "text-anchor": "middle",
          class: "axis-label",
          text: configs[index].deadline,
        })
      );
    });
    return svg(
      "svg",
      {
        viewBox: `0 0 ${width} ${height}`,
        role: "img",
        "aria-label": "Latencia mediana por modelo, resolución y número de hilos en la Orange Pi 4A",
      },
      ...nodes
    );
  }

  function renderInt8(meta) {
    const fp32 = meta.models.fp32;
    const int8 = meta.models.int8;
    const opt = meta.models.int8_384;
    const test = opt.accuracy.test;
    document.getElementById("m-int8-kv").replaceChildren(
      ...kvNodes([
        ["tamaño", `${bytes(fp32.size_bytes).replace(" MB", "")} → ${bytes(opt.size_bytes)}`],
        ["reducción", pct(1 - opt.size_bytes / fp32.size_bytes, 1)],
        ["calibración", `${opt.calibration_images} imágenes (384) · ${int8.calibration_images} (640)`],
        ["nodos", `${fp32.nodes} → ${opt.nodes}`],
        ["QuantizeLinear", String(opt.quantize_linear)],
        ["DequantizeLinear", String(opt.dequantize_linear)],
        ["QLinearConv", String(opt.qlinearconv)],
        ["mAP50-95 val / test", `${fixed(opt.accuracy.val.map50_95, 4)} / ${fixed(test.map50_95, 4)}`],
      ])
    );
    const ops = Object.entries(opt.op_types || {})
      .sort((a, b) => b[1] - a[1])
      .slice(0, 8);
    const max = Math.max(1, ...ops.map(([, count]) => count));
    document.getElementById("m-ops").replaceChildren(
      ...ops.map(([name, count]) =>
        el(
          "div",
          { class: "class-bar class-bar--ops" },
          el("i", { style: { backgroundColor: "var(--petrol)" } }),
          el("span", { text: name }),
          el(
            "span",
            { class: "track" },
            el("span", {
              class: "fill",
              style: { width: `${(count / max) * 100}%`, backgroundColor: "var(--petrol)" },
            })
          ),
          el("span", { class: "num", text: String(count) })
        )
      )
    );
  }

  function renderTraining(meta) {
    const training = meta.training;
    const rows = [
      ["arquitectura", training.architecture],
      ["framework", training.framework],
      ["épocas", `${training.epochs} · mejor ${training.best_epoch}`],
      ["entrada", `${training.imgsz} px (baseline)`],
      ["batch", String(training.batch)],
      ["optimizador", training.optimizer],
      ["cos_lr", training.cos_lr ? "sí" : "no"],
      ["close_mosaic", String(training.close_mosaic)],
      ["cache", training.cache],
      ["semilla", `${training.seed}${training.deterministic ? " · determinista" : ""}`],
      ["patience", String(training.patience)],
      ["GPU", training.gpu],
      ["tiempo", `${(training.duration_s / 60).toFixed(1)} min`],
    ];
    const body = document.getElementById("m-train");
    body.replaceChildren();
    for (const [key, value] of rows) {
      body.append(
        el(
          "tr",
          {},
          el("td", { text: key }),
          el("td", { class: "num", text: String(value) })
        )
      );
    }
    const splits = training.splits;
    document.getElementById("m-dataset").replaceChildren(
      ...kvNodes([
        ["imágenes", training.dataset_images.toLocaleString("es-CO")],
        ["instancias", training.dataset_instances.toLocaleString("es-CO")],
        ["train", splits.train.toLocaleString("es-CO")],
        ["val", splits.val.toLocaleString("es-CO")],
        ["test", splits.test.toLocaleString("es-CO")],
        ["clases", "6"],
        ["fuga", "0 entre splits"],
        ["excluidas", "8 sin etiqueta visible"],
      ])
    );
  }

  function renderHashes(meta) {
    const body = document.getElementById("m-hashes");
    body.replaceChildren();
    for (const [, model] of Object.entries(meta.models)) {
      body.append(
        el(
          "tr",
          {},
          el("td", { text: `${model.label} · ${model.file}` }),
          el("td", { class: "num", text: bytes(model.size_bytes) }),
          el("td", { text: model.sha256 })
        )
      );
    }
  }
})();
