/* Shared helpers: formatting, DOM builders and the live indicator. */
(() => {
  "use strict";

  const cop = new Intl.NumberFormat("es-CO", { maximumFractionDigits: 0 });
  const dec1 = new Intl.NumberFormat("es-CO", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key === "style" && typeof value === "object") Object.assign(node.style, value);
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key.startsWith("on") && typeof value === "function") {
        node.addEventListener(key.slice(2), value);
      } else if (value === true) node.setAttribute(key, "");
      else node.setAttribute(key, String(value));
    }
    for (const child of children.flat(4)) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function svg(tag, attrs = {}, ...children) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "text") {
        node.textContent = String(value);
        continue;
      }
      node.setAttribute(key, String(value));
    }
    for (const child of children.flat(4)) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function bytes(value) {
    if (value === null || value === undefined) return "—";
    if (value < 1024) return `${value} B`;
    if (value < 1024 * 1024) return `${dec1.format(value / 1024)} kB`;
    return `${dec1.format(value / (1024 * 1024))} MB`;
  }

  function ms(value) {
    if (value === null || value === undefined) return "—";
    if (value < 1) return `${value.toFixed(2)} ms`;
    if (value < 100) return `${value.toFixed(1)} ms`;
    return `${Math.round(value)} ms`;
  }

  function copValue(value) {
    return `${cop.format(value || 0)} COP`;
  }

  function pct(value, digits = 1) {
    if (value === null || value === undefined) return "—";
    return `${(value * 100).toFixed(digits)} %`;
  }

  function fixed(value, digits = 2) {
    if (value === null || value === undefined) return "—";
    return Number(value).toFixed(digits);
  }

  function size(pair) {
    if (!pair) return "—";
    return `${pair[0]} × ${pair[1]}`;
  }

  function hash(value, length = 12) {
    if (!value) return "—";
    return `${value.slice(0, length)}…`;
  }

  function kv(entries) {
    const dl = el("dl", { class: "kv" });
    for (const [key, value] of entries) {
      if (value === null || value === undefined || value === "") continue;
      dl.append(el("div", {}, el("dt", { text: key }), el("dd", { text: String(value) })));
    }
    return dl;
  }

  function table(headers, rows) {
    const thead = el(
      "thead",
      {},
      el("tr", {}, headers.map((h) => el("th", { text: h, scope: "col" })))
    );
    const tbody = el("tbody");
    for (const row of rows) {
      const tr = el("tr");
      for (const cell of row) {
        if (cell instanceof Node) tr.append(el("td", {}, cell));
        else tr.append(el("td", { text: String(cell) }));
      }
      tbody.append(tr);
    }
    return el("table", { class: "table" }, thead, tbody);
  }

  function setLive(ok, label) {
    const live = document.getElementById("live");
    const text = document.getElementById("live-text");
    if (!live || !text) return;
    live.dataset.state = ok ? "up" : "down";
    text.textContent = ok ? `en línea${label ? ` · ${label}` : ""}` : "sin conexión";
  }

  let metaPromise = null;
  async function meta() {
    if (metaPromise) return metaPromise;
    metaPromise = fetch("api/meta", { cache: "no-store" })
      .then((response) => {
        if (!response.ok) throw new Error(`meta ${response.status}`);
        return response.json();
      })
      .catch((error) => {
        metaPromise = null;
        throw error;
      });
    return metaPromise;
  }

  function sampleUrl(file) {
    return `api/samples/${encodeURIComponent(file)}`;
  }

  function classById(metaData, id) {
    return (metaData.classes || []).find((item) => item.id === id) || {
      id,
      label: String(id),
      name: String(id),
      color: "#60655c",
    };
  }

  function initLive() {
    let timer = null;
    async function check() {
      try {
        const response = await fetch("health", { cache: "no-store" });
        if (!response.ok) throw new Error(String(response.status));
        const data = await response.json();
        setLive(true, data.device?.label || "");
      } catch {
        setLive(false);
      }
    }
    check();
    timer = window.setInterval(check, 20000);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) check();
    });
    window.addEventListener("beforeunload", () => window.clearInterval(timer));
  }

  window.Billetes = {
    el,
    svg,
    bytes,
    ms,
    copValue,
    pct,
    fixed,
    size,
    hash,
    kv,
    table,
    meta,
    sampleUrl,
    classById,
    initLive,
  };

  document.addEventListener("DOMContentLoaded", initLive);
})();
