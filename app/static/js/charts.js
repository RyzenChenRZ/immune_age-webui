import { t } from "./i18n.js";

const NS = "http://www.w3.org/2000/svg";

function el(tag, attributes = {}, text = null) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) {
    node.setAttribute(key, String(value));
  }
  if (text !== null) {
    node.textContent = text;
  }
  return node;
}

function html(tag, className, text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null) node.textContent = text;
  return node;
}

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

function signed(value) {
  const number = Number(value);
  if (!Number.isFinite(number) || number === 0) return "0.0";
  return `${number > 0 ? "+" : ""}${number.toFixed(1)}`;
}

export function renderGauge(svg, { age, lower, upper, ageMin, ageMax }) {
  if (!svg) return;
  svg.replaceChildren();
  const domainMin = Math.min(15, Number(ageMin) - 5, Number(lower) - 3);
  const domainMax = Math.max(80, Number(ageMax) + 5, Number(upper) + 3);
  const left = 20;
  const right = 400;
  const trackY = 94;
  const x = (value) =>
    left +
    ((clamp(Number(value), domainMin, domainMax) - domainMin) / (domainMax - domainMin)) *
      (right - left);

  svg.setAttribute(
    "aria-label",
    t("chart.gaugeLabel", {
      age: Number(age).toFixed(1),
      lower: Number(lower).toFixed(1),
      upper: Number(upper).toFixed(1),
    })
  );

  svg.append(el("line", { x1: left, y1: trackY, x2: right, y2: trackY, class: "gauge-track" }));

  const bandX = x(lower);
  const bandW = Math.max(2, x(upper) - bandX);
  svg.append(
    el("rect", { x: bandX, y: 79, width: bandW, height: 30, rx: 9, class: "gauge-band" })
  );

  const tickStart = Math.ceil(domainMin / 10) * 10;
  const tickEnd = Math.floor(domainMax / 10) * 10;
  for (let tick = tickStart; tick <= tickEnd; tick += 10) {
    const tickX = x(tick);
    svg.append(el("line", { x1: tickX, y1: 83, x2: tickX, y2: 105, class: "gauge-tick" }));
    svg.append(
      el("text", { x: tickX, y: 126, "text-anchor": "middle", class: "gauge-label" }, String(tick))
    );
  }

  const markerX = x(age);
  svg.append(el("line", { x1: markerX, y1: 64, x2: markerX, y2: 118, class: "gauge-marker" }));
  svg.append(el("circle", { cx: markerX, cy: trackY, r: 6, class: "gauge-marker-dot" }));

  const anchor = markerX < left + 42 ? "start" : markerX > right - 42 ? "end" : "middle";
  svg.append(
    el(
      "text",
      { x: markerX, y: 56, "text-anchor": anchor, class: "gauge-value" },
      `${Number(age).toFixed(1)} ${t("years")}`
    )
  );
}

export function renderWaterfall(container, contributions, baseValue, finalAge) {
  if (!container) return;
  container.replaceChildren();
  const items = Array.isArray(contributions) ? contributions.slice() : [];
  if (!items.length) {
    container.append(html("p", "chart-note", t("narrative.none")));
    return;
  }

  const maxAbs = Math.max(...items.map((item) => Math.abs(Number(item.shap) || 0)), 0.5);
  const isEn = document.documentElement.dataset.lang === "en";

  const summary = html("p", "wf-summary");
  summary.textContent = `${t("chart.baselineValue", {
    value: Number(baseValue).toFixed(1),
  })} · ${t("chart.estimateValue", { value: Number(finalAge).toFixed(1) })}`;
  container.append(summary);

  const rows = html("div", "wf-rows");
  for (const item of items) {
    const shap = Number(item.shap) || 0;
    const label = isEn ? item.label_en : item.label_zh;
    const rawValue = Number(item.value);
    const raw = `${rawValue.toFixed(Math.abs(rawValue) < 1 ? 2 : 1)} ${item.unit}`;
    const position = item.cohort_position;
    const positionText = position && position !== "typical" ? ` · ${t(`cohort.${position}`)}` : "";

    const row = html("div", "wf-row");
    const meta = html("div", "wf-meta");
    meta.append(html("span", "wf-name", label));
    meta.append(html("span", "wf-raw", `${raw}${positionText}`));
    row.append(meta);

    const track = html("div", "wf-track");
    const barSvg = el("svg", {
      viewBox: "0 0 100 14",
      role: "img",
      "aria-label": `${label}: ${signed(shap)} ${t("years")}`,
    });
    barSvg.append(el("line", { x1: 50, y1: 1, x2: 50, y2: 13, class: "wf-center" }));
    const width = Math.max(1.5, (Math.abs(shap) / maxAbs) * 46);
    barSvg.append(
      el("rect", {
        x: shap >= 0 ? 50 : 50 - width,
        y: 3,
        width,
        height: 8,
        rx: 2,
        class: shap >= 0 ? "wf-bar-pos" : "wf-bar-neg",
      })
    );
    track.append(barSvg);
    row.append(track);

    const delta = html("span", `wf-delta ${shap >= 0 ? "wf-pos" : "wf-neg"}`, `${signed(shap)} ${t("years")}`);
    row.append(delta);
    rows.append(row);
  }
  container.append(rows);
}
