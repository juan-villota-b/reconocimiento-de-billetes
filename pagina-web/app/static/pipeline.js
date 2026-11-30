/* Pipeline page: upload, NDJSON stream, stage cards and waterfall. */
(() => {
  "use strict";

  const { el, svg, bytes, ms, copValue, pct, fixed, size, hash, kv, table } =
    window.Billetes;

  const STAGES = [
    {
      id: "receive",
      title: "Recepción",
      note: "El servidor recibe el cuerpo crudo y calcula su huella. No hay multipart ni archivos temporales.",
    },
    {
      id: "decode",
      title: "Decodificación",
      note: "Pillow abre el archivo, aplica la orientación EXIF y compone sobre blanco si hay alfa. El resultado es un mapa RGB.",
    },
    {
      id: "letterbox",
      title: "Letterbox",
      note: "Escala uniforme al lado del modelo elegido (640 o 384) y relleno gris 114. El billete nunca se deforma: solo se agrega margen.",
    },
    {
      id: "tensor",
      title: "Tensor de entrada",
      note: "El lienzo se divide por 255 y se reordena a NCHW. No se resta media ni desviación estándar.",
    },
    {
      id: "features",
      title: "Primera convolución",
      note: "Antes de detectar, 16 filtros de 3×3×3 convierten la foto en mapas de activación. La sonda repite solo las primeras capas; no es la detección.",
    },
    {
      id: "session",
      title: "Sesión ONNX Runtime",
      note: "ORT crea o reutiliza la sesión para el modelo y el número de hilos elegido. La primera vez paga la creación.",
    },
    {
      id: "inference",
      title: "Inferencia",
      note: "Una pasada por el grafo. La salida ya trae cajas en píxeles del lienzo: el DFL y dist2bbox están dentro del ONNX.",
    },
    {
      id: "candidates",
      title: "Candidatos y clase",
      note: "Cada ancla elige su clase con argmax y se queda si supera el umbral. No hay softmax ni una segunda red.",
    },
    {
      id: "nms",
      title: "Supresión de no máximos",
      note: "NMS greedy por clase. Dos cajas del mismo billete se fusionan; denominaciones distintas no compiten entre sí.",
    },
    {
      id: "project",
      title: "Proyección y recorte",
      note: "Se resta el relleno y se divide por la escala, en el mismo orden que el CLI. Luego se recorta al tamaño real.",
    },
    {
      id: "result",
      title: "Resultado",
      note: "Se dibujan las cajas sobre la imagen original, se cuentan las denominaciones y se suma el valor.",
    },
    {
      id: "system",
      title: "Sistema",
      note: "CPU, memoria, temperatura y frecuencia del contenedor durante la corrida.",
    },
  ];
  const STAGE_INDEX = new Map(STAGES.map((stage, index) => [stage.id, index + 1]));
  const STAGE_BY_ID = new Map(STAGES.map((stage) => [stage.id, stage]));
  const SHORT = {
    receive: "recepción",
    decode: "decodificar",
    letterbox: "letterbox",
    tensor: "tensor",
    features: "primera conv",
    session: "sesión",
    inference: "inferencia",
    candidates: "candidatos",
    nms: "NMS",
    project: "proyección",
    result: "resultado",
    system: "sistema",
  };

  const state = {
    meta: null,
    file: null,
    sample: null,
    sampleObj: null,
    previewUrl: null,
    running: false,
    model: "fp32",
    threads: 4,
    events: [],
    runId: null,
    startedAt: 0,
    ttfb: null,
    clientTotal: null,
    result: null,
    done: null,
    controller: null,
    stageSeen: 0,
  };

  const $ = (id) => document.getElementById(id);
  const hilos = (n) => `${n} ${Number(n) === 1 ? "hilo" : "hilos"}`;

  document.addEventListener("DOMContentLoaded", init);

  async function init() {
    buildRail();
    bindInputs();
    try {
      state.meta = await window.Billetes.meta();
      applyMeta();
    } catch (error) {
      showError("conexión", "No se pudo leer el registro del modelo.");
    }
  }

  function applyMeta() {
    const meta = state.meta;
    state.model = meta.defaults.model;
    state.threads = meta.defaults.threads;

    const modelSeg = $("model-seg");
    modelSeg.replaceChildren();
    for (const [id, model] of Object.entries(meta.models)) {
      modelSeg.append(
        el(
          "button",
          {
            type: "button",
            "aria-pressed": id === state.model ? "true" : "false",
            dataset: { model: id },
            title: model.precision,
            onclick: () => {
              if (state.running) return;
              state.model = id;
              syncSeg(modelSeg, id, "model");
            },
          },
          model.label
        )
      );
    }

    const limit = meta.limits.cpu_limit || 4;
    const options = [...new Set([1, 2, 4, 8, limit].filter((v) => v <= limit))].sort(
      (a, b) => a - b
    );
    if (!options.includes(state.threads)) options.push(state.threads);
    options.sort((a, b) => a - b);
    const threadSeg = $("threads-seg");
    threadSeg.replaceChildren();
    for (const value of options) {
      threadSeg.append(
        el("button", {
          type: "button",
          "aria-pressed": value === state.threads ? "true" : "false",
          text: String(value),
          onclick: () => {
            if (state.running) return;
            state.threads = value;
            syncSeg(threadSeg, String(value), "threads");
            $("threads-value").textContent = String(value);
          },
        })
      );
    }
    $("threads-value").textContent = String(state.threads);

    const featuresBox = $("features");
    if (featuresBox) {
      const available = Boolean(meta.anatomy?.available);
      featuresBox.checked = available;
      featuresBox.disabled = !available;
      featuresBox.title = available
        ? "Añade una pasada corta por las primeras capas"
        : "La sonda de activaciones no está disponible";
    }

    $("conf").value = String(meta.defaults.conf);
    $("iou").value = String(meta.defaults.iou);
    $("conf-value").textContent = Number(meta.defaults.conf).toFixed(2);
    $("iou-value").textContent = Number(meta.defaults.iou).toFixed(2);

    const samples = $("samples");
    samples.replaceChildren();
    for (const sample of meta.samples) {
      const button = el(
        "button",
        {
          type: "button",
          class: "sample",
          title: sample.caption,
          "aria-pressed": "false",
          onclick: () => selectSample(sample, button),
        },
        el("img", {
          src: window.Billetes.sampleUrl(sample.file),
          alt: sample.caption,
        }),
        el("span", { text: sample.short || sample.caption })
      );
      samples.append(button);
    }

    const footer = $("footer-device");
    if (footer) {
      footer.textContent = `${meta.device.label} · página ${meta.version}`;
    }
  }

  function syncSeg(container, value, key) {
    for (const button of container.querySelectorAll("button")) {
      const pressed =
        (key === "model" && button.dataset.model === value) ||
        (key === "threads" && button.textContent === String(value));
      button.setAttribute("aria-pressed", pressed ? "true" : "false");
    }
  }

  function bindInputs() {
    const drop = $("drop");
    const input = $("file");
    const run = $("run");
    const reset = $("reset");

    drop.addEventListener("click", (event) => {
      if (event.target.closest("input")) return;
      input.click();
    });
    drop.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        input.click();
      }
    });
    input.addEventListener("change", () => {
      const file = input.files && input.files[0];
      if (file) selectFile(file);
      input.value = "";
    });

    for (const type of ["dragover", "dragenter"]) {
      drop.addEventListener(type, (event) => {
        event.preventDefault();
        drop.classList.add("is-over");
      });
    }
    for (const type of ["dragleave", "dragend"]) {
      drop.addEventListener(type, () => drop.classList.remove("is-over"));
    }
    drop.addEventListener("drop", (event) => {
      event.preventDefault();
      drop.classList.remove("is-over");
      const file = event.dataTransfer?.files?.[0];
      if (file) selectFile(file);
    });
    window.addEventListener("dragover", (event) => event.preventDefault());
    window.addEventListener("drop", (event) => event.preventDefault());

    document.addEventListener("paste", (event) => {
      const item = [...(event.clipboardData?.items || [])].find((entry) =>
        entry.type.startsWith("image/")
      );
      if (!item) return;
      const file = item.getAsFile();
      if (file) selectFile(file);
    });

    $("conf").addEventListener("input", (event) => {
      $("conf-value").textContent = Number(event.target.value).toFixed(2);
    });
    $("iou").addEventListener("input", (event) => {
      $("iou-value").textContent = Number(event.target.value).toFixed(2);
    });

    run.addEventListener("click", runAnalysis);
    reset.addEventListener("click", () => resetAll());
  }

  function validateFile(file) {
    const limit = state.meta?.limits?.max_upload_bytes || 8 * 1024 * 1024;
    const looksImage =
      (file.type && file.type.startsWith("image/")) ||
      /\.(jpe?g|png|webp|gif|bmp)$/i.test(file.name || "");
    if (!looksImage) return "El archivo no parece una imagen JPEG, PNG, WebP, GIF o BMP.";
    if (file.size > limit) return `La imagen supera el límite de ${bytes(limit)}.`;
    if (file.size === 0) return "El archivo está vacío.";
    return null;
  }

  function selectFile(file) {
    const problem = validateFile(file);
    if (problem) {
      showError("archivo", problem);
      return;
    }
    clearResults();
    revokePreview();
    state.file = file;
    state.sample = null;
    state.sampleObj = null;
    state.previewUrl = URL.createObjectURL(file);
    showPreview(state.previewUrl, `${file.name} · ${bytes(file.size)}`, file.name);
    markSample(null);
    $("error").hidden = true;
    $("status").textContent = "Listo para analizar.";
    $("status").className = "status-line";
    updateRunState();
  }

  function selectSample(sample, button) {
    clearResults();
    revokePreview();
    state.file = null;
    state.sample = sample.id;
    state.sampleObj = sample;
    state.previewUrl = null;
    showPreview(
      window.Billetes.sampleUrl(sample.file),
      `${sample.caption} · ${size(sample.size)}`,
      sample.caption
    );
    markSample(button);
    $("error").hidden = true;
    $("status").textContent = `Muestra ${sample.caption}. Lista para analizar.`;
    $("status").className = "status-line";
    updateRunState();
  }

  function showPreview(src, metaText, alt) {
    const preview = $("preview");
    preview.src = src;
    preview.alt = `Vista previa: ${alt}`;
    preview.hidden = false;
    $("drop-empty").hidden = true;
    $("drop").classList.add("has-image");
    const meta = $("drop-meta");
    meta.textContent = metaText;
    meta.hidden = false;
  }

  function markSample(active) {
    for (const button of $("samples").querySelectorAll(".sample")) {
      button.setAttribute("aria-pressed", button === active ? "true" : "false");
    }
  }

  function revokePreview() {
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }

  function updateRunState() {
    $("run").disabled = state.running || (!state.file && !state.sample);
    $("reset").hidden = state.running ? true : !(state.file || state.sample);
  }

  function resetAll() {
    if (state.controller) state.controller.abort();
    state.running = false;
    revokePreview();
    state.file = null;
    state.sample = null;
    state.sampleObj = null;
    state.result = null;
    state.done = null;
    state.events = [];
    state.runId = null;
    $("preview").hidden = true;
    $("preview").removeAttribute("src");
    $("drop-empty").hidden = false;
    $("drop").classList.remove("has-image");
    $("drop-meta").hidden = true;
    markSample(null);
    $("status").textContent = "";
    $("status").className = "status-line";
    $("error").hidden = true;
    $("run").textContent = "Analizar imagen";
    clearResults();
    updateRunState();
  }

  function clearResults() {
    $("summary").hidden = true;
    $("pipeline").hidden = true;
    $("waterfall").hidden = true;
    $("error").hidden = true;
    showEmpty(
      "Todavía no hay una corrida",
      "Suelta una imagen o elige una muestra. Las etapas aparecen a medida que el servidor las completa."
    );
  }

  function showEmpty(title, detail) {
    const empty = $("empty");
    empty.replaceChildren(el("strong", { text: title }), el("span", { text: detail }));
    empty.hidden = false;
  }

  function showError(stage, message) {
    const box = $("error");
    box.replaceChildren(
      el("strong", { text: `Etapa: ${stage}` }),
      document.createTextNode(message)
    );
    box.hidden = false;
  }

  async function runAnalysis() {
    if (state.running) return;
    if (!state.file && !state.sample) return;
    if (!state.meta) return;

    state.running = true;
    state.events = [];
    state.result = null;
    state.done = null;
    state.runId = null;
    state.ttfb = null;
    state.clientTotal = null;
    state.stageSeen = 0;
    state.startedAt = performance.now();
    state.controller = new AbortController();

    $("error").hidden = true;
    $("summary").hidden = true;
    $("pipeline").hidden = false;
    $("run").disabled = true;
    $("reset").hidden = true;
    $("run").textContent = "Analizando…";
    $("status").textContent = "Conectando con el laboratorio…";
    $("status").className = "status-line is-busy";
    showEmpty("Analizando…", "Etapa 0 de 11");
    resetRail();

    const params = new URLSearchParams({
      model: state.model,
      threads: String(state.threads),
      conf: $("conf").value,
      iou: $("iou").value,
      features: $("features")?.checked ? "1" : "0",
    });
    if (state.sample) params.set("sample", state.sample);

    const init = { method: "POST", signal: state.controller.signal, headers: {} };
    if (state.file) {
      init.body = state.file;
      init.headers["Content-Type"] = state.file.type || "application/octet-stream";
    }

    try {
      const response = await fetch(`api/analyze?${params.toString()}`, init);
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error || `El servidor respondió ${response.status}.`);
      }
      if (!response.body) throw new Error("Este navegador no soporta respuestas en stream.");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        let index = buffer.indexOf("\n");
        while (index >= 0) {
          const line = buffer.slice(0, index).trim();
          buffer = buffer.slice(index + 1);
          if (line) handleEvent(JSON.parse(line));
          index = buffer.indexOf("\n");
        }
      }
      if (buffer.trim()) handleEvent(JSON.parse(buffer));
      if (state.running) finishRun(true);
    } catch (error) {
      if (error.name === "AbortError") return;
      if (!state.running) return;
      console.error(error);
      showError("interfaz", error.message || "No se pudo completar la corrida.");
      $("status").textContent = "La corrida se detuvo.";
      $("status").className = "status-line";
      showEmpty("La corrida se detuvo", "Revisa el mensaje y vuelve a intentarlo.");
      finishRun(false);
    }
  }

  function handleEvent(event) {
    state.events.push(event);
    if (event.event === "hello") {
      state.runId = event.data.run_id;
      state.ttfb = performance.now() - state.startedAt;
      $("status").textContent = `${state.meta.models[event.data.model]?.label || event.data.model.toUpperCase()} · ${hilos(event.data.threads)} · conectado en ${ms(state.ttfb)}`;
      return;
    }
    if (event.event === "stage") {
      state.stageSeen = Math.max(state.stageSeen, STAGE_INDEX.get(event.id) || 0);
      if (event.id === "result") state.result = event.data;
      renderStage(event);
      $("empty").querySelector("span").textContent = `Etapa ${state.stageSeen} de ${STAGES.length}: ${STAGE_BY_ID.get(event.id)?.title || event.id}`;
      return;
    }
    if (event.event === "error") {
      showError(event.stage, event.message);
      const card = document.getElementById(`stage-${event.stage}`);
      if (card) {
        card.classList.remove("is-pending");
        card.classList.add("is-error");
        const head = card.querySelector(".stage-ms");
        if (head) head.textContent = "error";
      }
      $("status").textContent = "La corrida se detuvo.";
      $("status").className = "status-line";
      showEmpty("La corrida se detuvo", event.message);
      finishRun(false);
      return;
    }
    if (event.event === "done") {
      state.done = event.data;
      finishRun(true);
    }
  }

  function finishRun(ok) {
    if (!state.running) return;
    state.running = false;
    state.clientTotal = performance.now() - state.startedAt;
    state.controller = null;
    $("run").textContent = "Analizar de nuevo";
    updateRunState();
    if (ok && state.result && state.done) {
      showSummary();
      $("status").textContent = `Listo: ${state.result.detections.length} detecciones · ${ms(state.done.total_ms)}`;
      $("status").className = "status-line is-done";
      $("empty").hidden = true;
    } else {
      $("summary").hidden = true;
    }
  }

  /* ---------- rail ---------- */

  function buildRail() {
    const rail = $("rail");
    rail.replaceChildren();
    for (const stage of STAGES) {
      const card = el(
        "article",
        { class: "stage is-pending", id: `stage-${stage.id}` },
        el(
          "div",
          { class: "stage-rail" },
          el("span", {
            class: "stage-num",
            text: String(STAGE_INDEX.get(stage.id)).padStart(2, "0"),
          })
        ),
        el(
          "div",
          { class: "stage-body" },
          el(
            "div",
            { class: "stage-head" },
            el("h3", { text: stage.title }),
            el("span", { class: "stage-ms", text: "—" })
          ),
          el("p", { class: "stage-note", text: stage.note }),
          el("div", { class: "skeleton" }),
          el("div", { class: "skeleton skeleton--wide" }),
          el("div", { class: "skeleton skeleton--short" })
        )
      );
      rail.append(card);
    }
  }

  function resetRail() {
    for (const stage of STAGES) {
      const card = document.getElementById(`stage-${stage.id}`);
      if (!card) continue;
      card.className = "stage is-pending";
      const body = card.querySelector(".stage-body");
      body.replaceChildren(
        el(
          "div",
          { class: "stage-head" },
          el("h3", { text: stage.title }),
          el("span", { class: "stage-ms", text: "—" })
        ),
        el("p", { class: "stage-note", text: stage.note }),
        el("div", { class: "skeleton" }),
        el("div", { class: "skeleton skeleton--wide" }),
        el("div", { class: "skeleton skeleton--short" })
      );
    }
  }

  function renderStage(event) {
    const stage = STAGE_BY_ID.get(event.id);
    const card = document.getElementById(`stage-${event.id}`);
    if (!stage || !card) return;
    const body = card.querySelector(".stage-body");
    const [input, output] = ioFor(event.id, event.data);
    const visual = visualFor(event.id, event.data);
    const time = el("span", { class: "stage-ms" }, ms(event.ms));
    if (event.render_ms > 0) {
      time.append(el("small", { text: `+ ${ms(event.render_ms)} render` }));
    }
    const io = el(
      "div",
      { class: "io" },
      el("div", {}, el("dl", {}, el("dt", { text: "Entra" }), el("dd", { text: input }))),
      el("div", {}, el("dl", {}, el("dt", { text: "Sale" }), el("dd", { text: output })))
    );
    const details = el(
      "details",
      { class: "stage-data" },
      el("summary", { text: "Datos de la etapa" }),
      el("pre", { text: JSON.stringify(event.data, null, 2) })
    );
    body.replaceChildren(
      el("div", { class: "stage-head" }, el("h3", { text: stage.title }), time),
      el("p", { class: "stage-note", text: stage.note }),
      io
    );
    if (visual) body.append(el("div", { class: "stage-visual" }, visual));
    body.append(details);
    card.classList.remove("is-pending", "is-error");
  }

  function ioFor(id, data) {
    switch (id) {
      case "receive":
        return [bytes(data.bytes), `${data.mime} · ${hash(data.sha256)}`];
      case "decode":
        return [
          bytes(data.decoded_bytes),
          `${size(data.size)} · ${data.format} · ${data.pixels.toLocaleString("es-CO")} px`,
        ];
      case "letterbox":
        return [
          `${size(data.source_size)} · RGB`,
          `${data.canvas.join(" × ")} · escala ${fixed(data.scale, 4)} · relleno ${data.padding.join(" / ")}`,
        ];
      case "tensor":
        return [
          `${size([data.shape[2], data.shape[3]])} × ${data.shape[1]} canales`,
          `${data.shape.join(" × ")} · ${data.dtype} · ${bytes(data.bytes)}`,
        ];
      case "features":
        return data.enabled
          ? [
              `tensor ${(data.input_shape || []).join(" × ")}`,
              `${data.stages.length} etapas · 8 canales cada una`,
            ]
          : ["sonda de activaciones", "desactivada"];
      case "session":
        return [
          `${data.label} · ${hilos(data.threads)}`,
          `${data.cached ? "reutilizada" : "creada"} · ${ms(data.created_ms)} · ${data.providers.join(", ")}`,
        ];
      case "inference":
        return [
          `${data.shape.join(" × ")} float32`,
          `${data.anchors.toLocaleString("es-CO")} anclas · ${bytes(data.bytes)}`,
        ];
      case "candidates":
        return [
          `${data.anchors.toLocaleString("es-CO")} anclas · umbral ${fixed(data.threshold, 2)}`,
          `${data.above} sobre el umbral · ${data.truncated ? "truncado a 3.000" : "sin truncar"}`,
        ];
      case "nms":
        return [
          `${data.before} candidatos · IoU ${fixed(data.iou_threshold, 2)}`,
          `${data.after} conservados`,
        ];
      case "project":
        return [
          `cajas en ${data.canvas} · escala ${fixed(data.scale, 4)}`,
          `${size(data.image_size)} · padding ${data.padding.join(" / ")}`,
        ];
      case "result":
        return [
          `${data.detections.length} detecciones`,
          `${data.total_cop.toLocaleString("es-CO")} COP`,
        ];
      case "system":
        return [
          "cgroup v2 · /proc · sysfs",
          `${data.temp_c ?? "—"} °C · ${data.cpu_pct ?? "—"} % CPU`,
        ];
      default:
        return ["—", "—"];
    }
  }

  /* ---------- visuals ---------- */

  function visualFor(id, data) {
    switch (id) {
      case "receive":
        return kv([
          ["bytes", bytes(data.bytes)],
          ["MIME", data.mime],
          ["declarado", data.declared_mime || "—"],
          ["SHA-256", data.sha256],
        ]);
      case "decode":
        return decodeVisual(data);
      case "letterbox":
        return el(
          "figure",
          {},
          el("img", {
            src: data.artifact,
            alt: `Lienzo de ${data.canvas.join("×")} con el relleno del letterbox marcado`,
          }),
          el(
            "figcaption",
            {
              text: `Escala ${fixed(data.scale, 4)} · contenido ${data.resized.join(" × ")} · relleno izquierdo/superior ${data.padding.join(" / ")} · gris ${data.fill}`,
            }
          )
        );
      case "tensor":
        return tensorVisual(data);
      case "features":
        return featuresVisual(data);
      case "session":
        return kv([
          ["modelo", `${data.label} · ${data.precision}`],
          ["archivo", data.file],
          ["hilos", `${hilos(data.threads)} · ${data.cached ? "caché" : "nueva"}`],
          ["creación", ms(data.created_ms)],
          ["calentamiento", ms(data.warmup_ms)],
          ["corridas previas", data.runs_before],
          ["entrada", `${data.input.name} ${data.input.shape.join("×")}`],
          ["salida", `${data.output.name} ${data.output.shape.join("×")}`],
          ["proveedor", data.providers.join(", ")],
          ["onnxruntime", data.onnxruntime],
        ]);
      case "inference":
        return inferenceVisual(data);
      case "candidates":
        return candidatesVisual(data);
      case "nms":
        return nmsVisual(data);
      case "project":
        return projectVisual(data);
      case "result":
        return resultVisual(data);
      case "system":
        return systemVisual(data);
      default:
        return null;
    }
  }

  function featuresVisual(data) {
    const parts = [];
    parts.push(
      el(
        "div",
        { class: "probe-static" },
        el(
          "figure",
          {},
          el("img", {
            src: data.filters,
            alt: "Galería de los 16 filtros 3×3×3 de la primera convolución",
          }),
          el("figcaption", {
            text: "16 filtros de 3×3×3. Cada grupo de tres cuadros es un filtro: R, G y B. Azul = peso negativo, rojo = positivo.",
          })
        ),
        el(
          "figure",
          {},
          el("img", {
            src: data.weights,
            alt: "Matriz de pesos de la primera convolución, 16 por 27",
          }),
          el("figcaption", {
            text: "Matriz de pesos: 16 filtros × 27 pesos (3 canales × 9 posiciones). La escala es simétrica al máximo |w|.",
          })
        )
      )
    );
    if (data.enabled) {
      const maps = el("div", { class: "probe-maps" });
      for (const stage of data.stages) {
        const shape = stage.shape || [];
        const h = shape[2] ?? "—";
        const w = shape[3] ?? "—";
        maps.append(
          el(
            "figure",
            { class: "probe-figure" },
            el("img", {
              src: stage.artifact,
              alt: `Mapas de activación de ${stage.label}`,
            }),
            el("figcaption", {
              text: `${stage.label} · ${stage.channels} canales · ${h}×${w} · se muestran ${stage.shown}`,
            })
          )
        );
      }
      parts.push(maps);
      parts.push(
        el(
          "p",
          { class: "stage-note" },
          "Cada mapa se estira a su propio rango: el color no es una probabilidad. La sonda no dibuja cajas; muestra qué patrones activan las primeras capas."
        )
      );
    } else {
      parts.push(
        el(
          "p",
          { class: "callout" },
          "Sonda de activaciones desactivada. La detección y el resto de las etapas siguen igual."
        )
      );
    }
    parts.push(
      el(
        "p",
        { class: "stage-note" },
        el("a", {
          href: "anatomia",
          text: "Ver la anatomía completa: kernels, pesos, INT8 y capas",
        }),
        "."
      )
    );
    return el("div", {}, ...parts);
  }

  function decodeVisual(data) {
    const source = state.previewUrl || (state.sampleObj ? window.Billetes.sampleUrl(state.sampleObj.file) : null);
    const parts = [];
    if (source) {
      parts.push(
        el(
          "figure",
          {},
          el("img", { src: source, alt: "Imagen original decodificada" }),
          el("figcaption", {
            text: `${data.format} · modo ${data.source_mode} · EXIF ${data.exif_orientation} · ${data.frames} cuadro(s)`,
          })
        )
      );
    }
    parts.push(
      kv([
        ["tamaño", size(data.size)],
        ["píxeles", data.pixels.toLocaleString("es-CO")],
        ["bytes RGB", bytes(data.decoded_bytes)],
        ["alfa", data.alpha ? "compuesto sobre blanco" : "sin alfa"],
      ])
    );
    return el("div", {}, ...parts);
  }

  function tensorVisual(data) {
    const wrap = el("div", { class: "tensor-wrap" });
    wrap.append(
      el(
        "figure",
        {},
        el("img", {
          src: data.artifact,
          alt: "Canales rojo, verde y azul del tensor de entrada",
        }),
        el("figcaption", {
          text: "Los tres canales después del letterbox. El relleno gris 114 también entra al modelo.",
        })
      )
    );
    const right = el("div");
    const seg = el("div", { class: "seg", role: "group", "aria-label": "Canal" });
    const host = el("div", { class: "tensor-grid" });
    let channel = 0;
    const labels = ["R", "G", "B"];
    labels.forEach((label, index) => {
      const button = el("button", {
        type: "button",
        text: label,
        "aria-pressed": index === channel ? "true" : "false",
        onclick: () => {
          channel = index;
          for (const other of seg.querySelectorAll("button")) {
            other.setAttribute("aria-pressed", other === button ? "true" : "false");
          }
          paintGrid(host, data.grid, channel);
        },
      });
      seg.append(button);
    });
    right.append(
      el("div", { class: "tensor-legend" }, seg, el("span", { text: "valor float que entra" })),
      host
    );
    paintGrid(host, data.grid, channel);
    wrap.append(right);
    const stats = el(
      "div",
      { class: "kv" },
      ...data.channels.map((entry, index) =>
        el(
          "div",
          {},
          el("dt", { text: `canal ${labels[index]}` }),
          el("dd", { text: `${fixed(entry.min, 3)} … ${fixed(entry.max, 3)} · μ ${fixed(entry.mean, 3)}` })
        )
      )
    );
    return el("div", {}, wrap, stats);
  }

  function paintGrid(host, grid, channel) {
    const values = grid.values;
    const tableEl = el("table");
    const head = el("tr");
    head.append(el("th", { text: "" }));
    for (let x = 0; x < grid.size; x += 1) {
      head.append(el("th", { text: String(grid.origin[0] + x) }));
    }
    tableEl.append(head);
    for (let y = 0; y < grid.size; y += 1) {
      const row = el("tr");
      row.append(el("th", { text: String(grid.origin[1] + y) }));
      for (let x = 0; x < grid.size; x += 1) {
        const value = values[y][x][channel];
        const strength = Math.round(value * 220);
        row.append(
          el("td", {
            text: value.toFixed(2),
            title: `float32 ${value}`,
            style: {
              backgroundColor: `rgba(31, 69, 200, ${(value * 0.55).toFixed(3)})`,
              color: value > 0.55 ? "#fff" : "#15171b",
            },
          })
        );
      }
      tableEl.append(row);
    }
    host.replaceChildren(tableEl);
  }

  function inferenceVisual(data) {
    const strip = el("div", { class: "strip" });
    const labels = el("div", { class: "strip-labels" });
    const rowNames = ["cx", "cy", "w", "h", ...state.meta.classes.map((item) => item.label)];
    const colors = ["#15171b", "#15171b", "#15171b", "#15171b", ...state.meta.classes.map((item) => item.color)];
    rowNames.forEach((name, index) => {
      labels.append(
        el(
          "div",
          { class: "strip-label" },
          el("span", { text: name }),
          el("i", { style: { backgroundColor: colors[index] } })
        )
      );
    });
    const scroll = el("div", { class: "strip-scroll" });
    scroll.append(
      el("img", {
        src: data.artifact,
        class: "matrix",
        alt: `Tira de calor de la salida cruda: 10 filas por ${data.strip.anchors.toLocaleString("es-CO")} anclas`,
      })
    );
    const stripImg = scroll.querySelector("img");
    const jumpToCoarse = () => {
      const anchor = data.strip.boundaries[1]?.anchor ?? data.strip.anchors;
      scroll.scrollLeft = Math.max(
        0,
        (anchor / data.strip.group) * data.strip.cell_w
      );
    };
    if (stripImg && stripImg.complete) jumpToCoarse();
    if (stripImg) stripImg.addEventListener("load", jumpToCoarse, { once: true });
    strip.append(labels, scroll);
    requestAnimationFrame(jumpToCoarse);

    const tools = el("div", { class: "strip-tools" });
    for (const block of data.strip.boundaries) {
      tools.append(
        el("button", {
          type: "button",
          class: "badge",
          text: block.label,
          onclick: () => {
            const px = (block.anchor / data.strip.group) * data.strip.cell_w;
            if (px >= data.strip.width) {
              scroll.scrollLeft = scroll.scrollWidth;
            } else {
              scroll.scrollLeft = Math.max(0, px - 12);
            }
          },
        })
      );
    }
    const fit = el("button", {
      type: "button",
      class: "badge",
      text: "Ver completa",
      onclick: () => {
        strip.classList.toggle("is-fit");
        fit.textContent = strip.classList.contains("is-fit") ? "Tamaño real" : "Ver completa";
      },
    });
    tools.append(fit);

    const blocks = el(
      "div",
      { class: "strip-blocks" },
      ...data.strip.boundaries.map((block) =>
        el("span", { text: block.label.split(" · ")[0] })
      )
    );

    const hist = histSvg(data.score_histogram, data.threshold ?? 0.25);
    const rowTable = el(
      "table",
      { class: "table" },
      el(
        "thead",
        {},
        el(
          "tr",
          {},
          ["fila", "mín", "máx", "media", "σ"].map((h) => el("th", { text: h, scope: "col" }))
        )
      ),
      el(
        "tbody",
        {},
        ...data.rows.map((label, index) =>
          el(
            "tr",
            {},
            el("td", { text: label, class: "num" }),
            el("td", { text: fixed(data.row_stats[index].min, 3), class: "num" }),
            el("td", { text: fixed(data.row_stats[index].max, 3), class: "num" }),
            el("td", { text: fixed(data.row_stats[index].mean, 3), class: "num" }),
            el("td", { text: fixed(data.row_stats[index].std, 3), class: "num" })
          )
        )
      )
    );

    return el(
      "div",
      {},
      el(
        "p",
        { class: "stage-note" },
        "Cada columna agrupa 5 anclas y el color es el valor de esa fila. Las cuatro primeras filas son ",
        el("strong", { text: "cx, cy, w, h" }),
        ` en píxeles del lienzo ${data.canvas}; las seis siguientes son sigmoides independientes. La tira no es una imagen: es la matriz real, comprimida para verla.`
      ),
      blocks,
      strip,
      tools,
      el(
        "div",
        { class: "matrix-row" },
        el(
          "figure",
          {},
          hist,
          el("figcaption", {
            text: `Distribución de la confianza máxima de las ${data.strip.anchors.toLocaleString("es-CO")} anclas. La línea punteada es el umbral.`,
          })
        ),
        rowTable
      )
    );
  }

  function histSvg(hist, threshold) {
    const width = 520;
    const height = 96;
    const pad = { left: 26, right: 8, top: 6, bottom: 18 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;
    const counts = hist.counts || [];
    const max = Math.max(1, ...counts);
    const nodes = [];
    for (let i = 0; i <= 3; i += 1) {
      const y = pad.top + (innerH * i) / 3;
      nodes.push(
        svg("line", {
          x1: pad.left,
          y1: y,
          x2: width - pad.right,
          y2: y,
          class: "axis",
        })
      );
      nodes.push(
        svg("text", {
          x: pad.left - 5,
          y: y + 3,
          "text-anchor": "end",
          text: String(Math.round(max * (1 - i / 3))),
        })
      );
    }
    const barW = innerW / Math.max(1, counts.length);
    counts.forEach((count, index) => {
      const value = Math.sqrt(count / max);
      const h = Math.max(0, value * innerH);
      nodes.push(
        svg("rect", {
          x: pad.left + index * barW + 0.5,
          y: pad.top + innerH - h,
          width: Math.max(1, barW - 1),
          height: h,
          class: "bar",
        })
      );
    });
    const tx = pad.left + Math.min(1, Math.max(0, threshold)) * innerW;
    nodes.push(
      svg("line", {
        x1: tx,
        y1: pad.top,
        x2: tx,
        y2: pad.top + innerH,
        class: "threshold",
      })
    );
    nodes.push(
      svg("text", {
        x: pad.left,
        y: height - 4,
        text: "0",
      }),
      svg("text", {
        x: pad.left + innerW / 2,
        y: height - 4,
        "text-anchor": "middle",
        text: "0,5",
      }),
      svg("text", {
        x: width - pad.right,
        y: height - 4,
        "text-anchor": "end",
        text: "1",
      })
    );
    return svg(
      "svg",
      {
        viewBox: `0 0 ${width} ${height}`,
        class: "hist",
        role: "img",
        "aria-label": "Histograma de confianza de las anclas",
      },
      ...nodes
    );
  }

  function candidatesVisual(data) {
    const parts = [];
    parts.push(
      el(
        "div",
        { class: "kv" },
        el("div", {}, el("dt", { text: "sobre el umbral" }), el("dd", { text: String(data.above) })),
        el("div", {}, el("dt", { text: "truncado" }), el("dd", { text: data.truncated ? "sí" : "no" })),
        ...Object.entries(data.per_class).map(([label, count]) =>
          el("div", {}, el("dt", { text: label }), el("dd", { text: String(count) }))
        )
      )
    );
    if (data.top.length) {
      const rows = data.top.map((item) => [
        el("span", { class: "mono", text: String(item.anchor) }),
        el(
          "span",
          { class: "chip" },
          el("i", { style: { color: classColor(item.class_id), backgroundColor: classColor(item.class_id) } }),
          item.class_label
        ),
        el("span", { class: "mono", text: item.confidence.toFixed(3) }),
        `${item.grid}×${item.grid} · ${item.cell[0]},${item.cell[1]}`,
        item.xywh.map((value) => Math.round(value)).join(" · "),
      ]);
      parts.push(
        el(
          "div",
          {},
          el("p", { class: "stage-note" }, "Los doce candidatos con mayor confianza, antes de NMS. La grilla de anclas se dibuja en la etapa siguiente, cuando ya se conocen las cajas conservadas."),
          table(["ancla", "clase", "conf.", "celda", "cx · cy · w · h"], rows)
        )
      );
    }
    return el("div", {}, ...parts);
  }

  function nmsVisual(data) {
    const parts = [];
    if (data.iou_artifact) {
      parts.push(
        el(
          "div",
          { class: "matrix-row" },
          el(
            "figure",
            {},
            el("img", {
              src: data.iou_artifact,
              class: "matrix",
              alt: "Matriz de IoU entre los candidatos",
            }),
            el("figcaption", {
              text: `${data.iou.size}×${data.iou.size} candidatos · el borde blanco marca la caja conservada · la franja izquierda es la clase.`,
            })
          ),
          el(
            "div",
            { class: "kv" },
            el("div", {}, el("dt", { text: "antes" }), el("dd", { text: String(data.before) })),
            el("div", {}, el("dt", { text: "después" }), el("dd", { text: String(data.after) })),
            el("div", {}, el("dt", { text: "IoU" }), el("dd", { text: fixed(data.iou_threshold, 2) })),
            ...Object.entries(data.per_class).map(([label, count]) =>
              el("div", {}, el("dt", { text: label }), el("dd", { text: String(count) }))
            )
          )
        )
      );
    } else {
      parts.push(
        el(
          "p",
          { class: "callout" },
          "Hay menos de dos candidatos: no hay pares que comparar. El NMS no tuvo nada que suprimir."
        )
      );
    }
    if (data.grid_artifact) {
      parts.push(
        el(
          "figure",
          {},
          el("img", {
            src: data.grid_artifact,
            class: "matrix",
            alt: "Tres grillas de anclas coloreadas por confianza máxima, con las cajas conservadas",
          }),
          el("figcaption", {
            text: "Dónde miró el modelo: confianza máxima por ancla en las tres escalas (γ 0.6). Los puntos son las cajas que sobrevivieron al NMS.",
          })
        )
      );
    }
    if (data.grid) {
      parts.push(
        el(
          "div",
          { class: "grid-captions" },
          ...data.grid.scales.map((scale) =>
            el("span", {
              text: `${scale.label} · ${(scale.grid * scale.grid).toLocaleString("es-CO")} anclas`,
            })
          )
        )
      );
    }
    return el("div", {}, ...parts);
  }

  function projectVisual(data) {
    const parts = [
      el(
        "div",
        { class: "kv" },
        el("div", {}, el("dt", { text: "escala" }), el("dd", { text: fixed(data.scale, 5) })),
        el("div", {}, el("dt", { text: "padding" }), el("dd", { text: data.padding.join(" / ") })),
        el("div", {}, el("dt", { text: "imagen" }), el("dd", { text: size(data.image_size) })),
        el("div", {}, el("dt", { text: "orden" }), el("dd", { text: "clip antes de NMS" })),
      ),
      el("p", { class: "stage-note" }, el("code", { text: data.formula })),
    ];
    if (data.examples.length) {
      parts.push(
        table(
          ["clase", `caja en ${data.canvas}`, "caja en la imagen"],
          data.examples.map((item) => [
            item.class_label,
            item.tensor_xyxy.map((v) => Math.round(v)).join(" · "),
            item.image_xyxy.map((v) => Math.round(v)).join(" · "),
          ])
        )
      );
    }
    parts.push(
      el(
        "p",
        { class: "note note--tight" },
        "La proyección se aplica antes del NMS, igual que en ",
        el("code", { text: "predict_pi.py" }),
        ", para que las cajas recortadas no cambien el orden de supresión."
      )
    );
    return el("div", {}, ...parts);
  }

  function resultVisual(data) {
    const parts = [];
    if (data.annotated) {
      parts.push(
        el(
          "figure",
          {},
          el("img", { src: data.annotated, alt: "Resultado con las cajas dibujadas" }),
          el("figcaption", {
            text: `${size(data.annotated_size)} · ${data.detections.length} ${data.detections.length === 1 ? "detección" : "detecciones"} · ${data.total_cop.toLocaleString("es-CO")} COP`,
          })
        )
      );
    }
    const counts = data.counts || {};
    if (Object.keys(counts).length) {
      parts.push(classBars(counts));
    } else {
      parts.push(
        el(
          "div",
          { class: "empty-result" },
          el("strong", { text: "Sin detecciones sobre el umbral." }),
          " Prueba bajar la confianza o acercar la cámara: un billete que ocupa menos del 5 % del área es el caso difícil."
        )
      );
    }
    if (data.low_confidence) {
      parts.push(
        el(
          "p",
          { class: "callout" },
          `${data.low_confidence} ${data.low_confidence === 1 ? "detección quedó" : "detecciones quedaron"} por debajo de 0.50. Se ${data.low_confidence === 1 ? "muestra" : "muestran"}, pero conviene ${data.low_confidence === 1 ? "tratarla" : "tratarlas"} como ${data.low_confidence === 1 ? "una lectura frágil" : "lecturas frágiles"}.`
        )
      );
    }
    return el("div", {}, ...parts);
  }

  function systemVisual(data) {
    const quota = data.cpu_quota ? `${data.cpu_quota} CPU` : "sin límite";
    const cells = [
      ["CPU proceso", `${data.cpu_pct ?? "—"} %`, "1 núcleo = 100 %"],
      ["RSS", `${data.rss_mb ?? "—"} MB`, `pico ${data.rss_peak_mb ?? "—"} MB`],
      ["cgroup", `${data.cgroup_current_mb ?? "—"} MB`, `límite ${data.cgroup_max_mb ?? "—"} MB`],
      ["temperatura", `${data.temp_c ?? "—"} °C`, "sensor"],
      ["frecuencia", `${data.freq_mhz.big ?? "—"} MHz`, `cpu4 · ${data.freq_mhz.little ?? "—"} MHz cpu0`],
      ["hilos", `${data.process_threads ?? "—"}`, `ORT ${data.ort_threads}`],
      ["cuota", quota, `${data.cpu_count} CPUs visibles`],
      ["load", data.load ? data.load.map((v) => v.toFixed(2)).join(" · ") : "—", "1 · 5 · 15 min"],
    ];
    const strip = el(
      "div",
      { class: "stat-strip" },
      ...cells.map(([key, value, detail]) =>
        el(
          "div",
          { class: "stat-cell" },
          el("span", { class: "k", text: key }),
          el("span", { class: "v" }, value, el("small", { text: ` ${detail}` }))
        )
      )
    );
    const memMax = data.cgroup_max_mb || 1;
    const memRatio = Math.min(1, (data.cgroup_current_mb || 0) / memMax);
    const meter = el(
      "div",
      { class: "meter" },
      el("span", { style: { width: `${Math.round(memRatio * 100)}%` } })
    );
    return el(
      "div",
      {},
      strip,
      el("p", { class: "stage-note", text: "Memoria del contenedor respecto al límite:" }),
      meter,
      kv([
        ["dispositivo", data.device.label],
        ["máquina", data.device.machine],
        ["python", data.device.python],
        ["onnxruntime", data.device.onnxruntime],
        ["uptime", `${Math.round(data.uptime_s)} s`],
      ])
    );
  }

  function classColor(id) {
    return state.meta.classes.find((item) => item.id === id)?.color || "#60655c";
  }

  function classBars(counts) {
    const entries = state.meta.classes
      .map((item) => [item, counts[item.label] || 0])
      .filter(([, count]) => count > 0);
    const max = Math.max(1, ...entries.map(([, count]) => count));
    return el(
      "div",
      { class: "class-bars" },
      ...entries.map(([item, count]) =>
        el(
          "div",
          { class: "class-bar" },
          el("i", { style: { backgroundColor: item.color } }),
          el("span", { text: item.label }),
          el("span", { class: "track" }, el("span", { class: "fill", style: { width: `${(count / max) * 100}%`, backgroundColor: item.color } })),
          el("span", { class: "num", text: `${count}` })
        )
      )
    );
  }

  /* ---------- summary ---------- */

  function showSummary() {
    const result = state.result;
    const done = state.done;
    if (!result || !done) return;
    $("empty").hidden = true;
    $("summary").hidden = false;

    const total = $("summary-total");
    total.replaceChildren(
      document.createTextNode(result.total_cop.toLocaleString("es-CO")),
      el("small", { text: "COP" })
    );
    const counts = Object.entries(result.counts || {});
    $("summary-counts").textContent = counts.length
      ? counts.map(([label, count]) => `${count} × ${label}`).join(" · ")
      : "Sin denominaciones sobre el umbral.";

    const model = state.meta.models[state.model];
    const device = done?.stages ? state.meta.device.label : state.meta.device.label;
    const badges = [
      model?.label || state.model.toUpperCase(),
      `${hilos(state.threads)}`,
      ms(done.total_ms),
      `${done.fps_total} FPS`,
      device,
    ];
    $("summary-badges").replaceChildren(
      ...badges.map((text) => el("span", { class: "badge", text }))
    );

    const annotated = $("annotated");
    annotated.src = result.annotated;
    annotated.alt = `Detecciones: ${counts.map(([label, count]) => `${count} de ${label}`).join(", ") || "ninguna"}`;
    $("annotated-caption").textContent = `${size(result.annotated_size)} · ${result.detections.length} ${result.detections.length === 1 ? "detección" : "detecciones"}`;
    $("annotated-device").textContent = state.meta.device.label;

    const list = $("det-list");
    list.replaceChildren();
    if (result.detections.length) {
      list.append(
        el(
          "div",
          { class: "det-row det-head" },
          el("span"),
          el("span", { text: "clase" }),
          el("span", { text: "confianza" }),
          el("span", { text: "score" }),
          el("span", { text: "área" })
        )
      );
      for (const det of result.detections.slice(0, 20)) {
        const color = classColor(det.class_id);
        list.append(
          el(
            "div",
            { class: "det-row" },
            el("span", { class: "det-dot", style: { backgroundColor: color } }),
            el("span", { class: "det-class", text: det.class_label }),
            el(
              "span",
              { class: "det-bar" },
              el("span", { style: { width: `${det.confidence * 100}%`, backgroundColor: color } })
            ),
            el("span", { class: "det-conf", text: det.confidence.toFixed(3) }),
            el("span", { class: "det-box", text: pct(det.area_ratio, 2) })
          )
        );
      }
      if (result.detections.length > 20) {
        list.append(
          el("p", { class: "note note--tight", text: `Se muestran 20 de ${result.detections.length} detecciones; el resto está en «Datos de la etapa».` })
        );
      }
    } else {
      list.append(
        el(
          "div",
          { class: "empty-result" },
          el("strong", { text: "Cero detecciones sobre el umbral." }),
          " Baja la confianza o analiza un recorte más cercano. El modelo no verifica autenticidad."
        )
      );
    }

    const waterfall = $("waterfall");
    waterfall.hidden = false;
    $("waterfall-total").textContent = `${ms(done.total_ms)} · ${done.fps_total} FPS`;
    const rows = $("waterfall-rows");
    rows.replaceChildren();
    const stageEntries = Object.entries(done.stages).filter(([, value]) => value > 0);
    const scale = Math.max(1, ...stageEntries.map(([, value]) => value), done.render_ms || 0);
    for (const [id, value] of stageEntries) {
      const row = el(
        "div",
        { class: `wf-row${id === "inference" ? " is-top" : ""}` },
        el("span", { text: SHORT[id] || id }),
        el(
          "span",
          { class: "wf-track" },
          el("span", {
            class: `wf-fill wf-fill--${
              id === "inference"
                ? "inference"
                : id === "session"
                  ? "session"
                  : id === "system"
                    ? "system"
                    : id === "features"
                      ? "probe"
                      : "model"
            }`,
            style: { width: `${(value / scale) * 100}%` },
          })
        ),
        el("span", { class: "num", text: ms(value) })
      );
      rows.append(row);
    }
    if (done.render_ms > 0) {
      rows.append(
        el(
          "div",
          { class: "wf-row" },
          el("span", { text: "render" }),
          el(
            "span",
            { class: "wf-track" },
            el("span", { class: "wf-fill wf-fill--render", style: { width: `${(done.render_ms / scale) * 100}%` } })
          ),
          el("span", { class: "num", text: ms(done.render_ms) })
        )
      );
    }
    rows.append(
      el(
        "div",
        { class: "wf-row" },
        el("span", { text: "overhead" }),
        el(
          "span",
          { class: "wf-track" },
          el("span", { class: "wf-fill wf-fill--system", style: { width: `${(done.overhead_ms / scale) * 100}%` } })
        ),
        el("span", { class: "num", text: ms(done.overhead_ms) })
      )
    );
    $("waterfall-note").textContent = `Modelo ${ms(done.model_ms)} (pre ${ms(done.preprocess_ms)} + inferencia ${ms(done.inference_ms)} + post ${ms(done.postprocess_ms)}) · sonda ${ms(done.probe_ms)} · render ${ms(done.render_ms)} · overhead ${ms(done.overhead_ms)}.`;
    $("summary-foot-left").textContent = `${state.meta.device.label} · ${model?.label || state.model} · ${hilos(state.threads)} · ${result.detections.length} det.`;
    const right = $("summary-foot-right");
    right.replaceChildren(
      el("span", {
        text: `servidor ${ms(done.total_ms)} · navegador ${ms(state.clientTotal)}`,
      }),
      el("button", {
        type: "button",
        class: "btn btn--small btn--quiet",
        text: "Descargar corrida",
        onclick: downloadRun,
      })
    );
  }

  function downloadRun() {
    const payload = {
      run_id: state.runId,
      model: state.model,
      threads: state.threads,
      conf: Number($("conf").value),
      iou: Number($("iou").value),
      client_total_ms: state.clientTotal,
      events: state.events,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = el("a", {
      href: url,
      download: `corrida-${state.runId || "billetes"}.json`,
    });
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 2000);
  }
})();
