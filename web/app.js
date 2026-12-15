// BhuDrishti website. Reads only the files in data/ (written by `bhudrishti web-export`).
// Real places show real data only; the simulator demo lives on a made-up square with local km.
import { Map, Marker, NavigationControl, ScaleControl, Popup } from "https://cdn.jsdelivr.net/npm/maplibre-gl@6.22.0/dist/maplibre-gl.mjs";

const CLASS_COLOURS = {
  "High": "#8f1d1e",
  "Medium": "#ec4647",
  "Low": "#f5b3ae",
  "Insufficient data": "#9c9c9c",
};
const CLASS_ORDER = ["High", "Medium", "Low", "Insufficient data"];
const RAIL = "#191919";
const ROAD = "#8a8a8a";

const tooltip = document.getElementById("tooltip");
function showTip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.hidden = false;
  const pad = 14;
  const x = Math.min(evt.clientX + pad, window.innerWidth - tooltip.offsetWidth - 8);
  const y = Math.min(evt.clientY + pad, window.innerHeight - tooltip.offsetHeight - 8);
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${y}px`;
}
function hideTip() { tooltip.hidden = true; }

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toFixed(d));

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

function chip(cls) {
  return `<span class="class-chip"><i style="background:${CLASS_COLOURS[cls] || "#ccc"}"></i>${esc(cls)}</span>`;
}

// ---------------------------------------------------------------- real map ----

// ?basemap=none draws our layers on a plain background (offline use, testing).
const NO_BASEMAP = new URLSearchParams(location.search).get("basemap") === "none";
const BLANK_STYLE = { version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": "#f2f2ef" } }] };
const map = new Map({
  container: "map",
  style: NO_BASEMAP ? BLANK_STYLE : "https://tiles.openfreemap.org/styles/positron",
  center: [77.08, 28.53],
  zoom: 11,
  // Keeping the drawing buffer lets headless browsers screenshot the plain (test) map.
  canvasContextAttributes: { preserveDrawingBuffer: NO_BASEMAP },
  attributionControl: { compact: false, customAttribution: "Lines © OpenStreetMap contributors (ODbL)" },
});
map.addControl(new NavigationControl({ showCompass: false }), "top-right");
map.addControl(new ScaleControl({ unit: "metric" }), "bottom-right");

let regions = [];
let current = null;
let benchmarkMarker = null;

function aoiFeature(r) {
  const [w, s, e, n] = r.aoi;
  return { type: "Feature", properties: { key: r.key, name: r.name },
    geometry: { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] } };
}

function legend(region) {
  const el = document.getElementById("legend");
  let html = `<h4>${esc(region.name)}</h4>
    <div class="row"><span class="swatch-line" style="border-color:${RAIL}"></span>Railway / metro</div>
    <div class="row"><span class="swatch-line" style="border-color:${ROAD}"></span>Major road</div>
    <div class="row"><span class="swatch-line dashed" style="border-color:#257de0"></span>Study area</div>`;
  if (region.benchmark) {
    html += `<div class="row"><span class="swatch-dot" style="background:#8f1d1e"></span>Published benchmark</div>`;
  }
  if (region.status === "results") {
    html += `<h4 style="margin-top:8px">Screening class (stretches)</h4>` +
      CLASS_ORDER.map((c) => `<div class="row"><span class="swatch-line${c === "Insufficient data" ? " dashed" : ""}" style="border-color:${CLASS_COLOURS[c]}"></span>${c}</div>`).join("");
  }
  el.innerHTML = html;
}

function status(region) {
  const el = document.getElementById("status");
  if (region.status === "results") {
    const src = region.risk_meta?.source || {};
    el.className = "status ok";
    el.innerHTML = `Real results from ${esc(src.sensor || "radar")} (${esc(src.method || "")}). ` +
      `Screening index for stretches and neighbourhoods, not an engineering assessment.`;
  } else {
    el.className = "status";
    el.innerHTML = `<strong>Results pending.</strong> ${esc(region.status_note)}`;
  }
}

function setLayerData(id, data) {
  const src = map.getSource(id);
  if (src) src.setData(data);
}

const EMPTY = { type: "FeatureCollection", features: [] };

// Add our layers as soon as the style is parsed; the basemap tiles may still be loading.
const mapReady = new Promise((resolve) => {
  if (map.isStyleLoaded()) resolve();
  else map.once("style.load", resolve);
});
map.on("error", (e) => console.warn("Map error:", e.error?.message || e));
let layersAdded = false;

async function selectRegion(key) {
  current = regions.find((r) => r.key === key);
  document.querySelectorAll("#region-bar button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.key === key)));
  status(current);
  legend(current);
  const ranking = document.getElementById("ranking");
  ranking.innerHTML = "";

  // Text first (works even if the map cannot start, e.g. without WebGL); map layers after.
  const [lines, stretches, hexes] = await Promise.all([
    getJSON(`data/${key}/osm_lines.geojson`).catch(() => EMPTY),
    current.status === "results" ? getJSON(`data/${key}/stretches.geojson`).catch(() => EMPTY) : EMPTY,
    current.status === "results" ? getJSON(`data/${key}/hexagons.geojson`).catch(() => EMPTY) : EMPTY,
  ]);
  if (current.status === "results") {
    const top = stretches.features.filter((f) => f.properties.rank !== null && f.properties.rank !== undefined)
      .sort((a, b) => a.properties.rank - b.properties.rank).slice(0, 15);
    ranking.innerHTML = `<h3>Top ranked stretches</h3><table class="table"><thead><tr><th class="num">Rank</th><th>Line</th><th>Class</th>
      <th class="num">Worst tenth (cm/yr)</th><th class="num">Gradient (mm/yr per 100 m)</th><th class="num">Coverage</th><th>Confidence</th></tr></thead><tbody>` +
      top.map((f) => { const p = f.properties; return `<tr><td class="num">${p.rank}</td><td>${esc(p.name || p.subtype)} ${esc(p.ref)}</td>
        <td>${chip(p.risk_class)}</td><td class="num">${fmt(p.p10_rate)}</td><td class="num">${fmt(p.gradient)}</td>
        <td class="num">${fmt(100 * p.coverage, 0)}%</td><td>${esc(p.confidence)}</td></tr>`; }).join("") + "</tbody></table>";
  } else {
    const km = lines.features.length;
    ranking.innerHTML = `<p class="note">${km} railway and road lines from OpenStreetMap are shown for orientation.
      No stretch is ranked until a real velocity map exists.</p>`;
  }

  await mapReady;
  if (!layersAdded) addLayers();
  setLayerData("lines", lines);
  setLayerData("stretches", stretches);
  setLayerData("hexagons", hexes);
  benchmarkMarker?.remove();
  benchmarkMarker = current.benchmark ? makeBenchmarkMarker(current) : null;
  const [w, s, e, n] = current.aoi;
  map.fitBounds([[w, s], [e, n]], { padding: 30, duration: 800 });
}

function addLayers() {
  layersAdded = true;
  map.addSource("aoi", { type: "geojson", data: { type: "FeatureCollection", features: regions.map(aoiFeature) } });
  map.addLayer({ id: "aoi", type: "line", source: "aoi", paint: { "line-color": "#257de0", "line-width": 2, "line-dasharray": [3, 2] } });

  map.addSource("hexagons", { type: "geojson", data: EMPTY });
  map.addLayer({ id: "hexagons", type: "fill", source: "hexagons",
    paint: { "fill-color": ["match", ["get", "risk_class"], "High", CLASS_COLOURS.High, "Medium", CLASS_COLOURS.Medium, "Low", CLASS_COLOURS.Low, CLASS_COLOURS["Insufficient data"]],
      "fill-opacity": ["match", ["get", "risk_class"], "Low", 0.15, "Insufficient data", 0.08, 0.45], "fill-outline-color": "#ffffff" } });

  map.addSource("lines", { type: "geojson", data: EMPTY });
  map.addLayer({ id: "roads", type: "line", source: "lines", filter: ["==", ["get", "asset"], "road"],
    paint: { "line-color": ROAD, "line-width": ["match", ["get", "subtype"], "motorway", 2, "trunk", 1.8, "primary", 1.4, 1] } });
  map.addLayer({ id: "rail", type: "line", source: "lines", filter: ["==", ["get", "asset"], "railway"],
    paint: { "line-color": RAIL, "line-width": 2 } });

  map.addSource("stretches", { type: "geojson", data: EMPTY });
  map.addLayer({ id: "stretch-halo", type: "line", source: "stretches", paint: { "line-color": "#ffffff", "line-width": 6 } });
  map.addLayer({ id: "stretches", type: "line", source: "stretches",
    paint: { "line-width": 4, "line-color": ["match", ["get", "risk_class"], "High", CLASS_COLOURS.High, "Medium", CLASS_COLOURS.Medium, "Low", CLASS_COLOURS.Low, CLASS_COLOURS["Insufficient data"]] } });

}

async function init() {
  const index = await getJSON("data/regions.json");
  regions = index.regions;
  const bar = document.getElementById("region-bar");
  bar.innerHTML = regions.map((r) => `<button role="tab" data-key="${esc(r.key)}" aria-selected="false">${esc(r.name)}</button>`).join("");
  bar.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => selectRegion(b.dataset.key)));
  await selectRegion(regions[0].key);
}
init().catch((err) => {
  document.getElementById("status").textContent = `Could not load the study areas (${err.message}).`;
});


function makeBenchmarkMarker(region) {
  const b = region.benchmark;
  const el = document.createElement("button");
  el.className = "bench-marker";
  el.type = "button";
  el.setAttribute("aria-label", "Published benchmark: details");
  el.innerHTML = `<span class="dot"></span><span class="label">Published: &gt;${Math.abs(b.rate_cm_per_year)} cm/yr</span>`;
  const popup = new Popup({ maxWidth: "300px", offset: 14 }).setHTML(
    `<strong>Published benchmark</strong><br>Sinking faster than ${Math.abs(b.rate_cm_per_year)} cm/yr in Kapashera,
     Sentinel-1, 2014-2020.<br>${esc(b.citation)}, doi:${esc(b.doi)}.<br>
     <em>Whether this rate is line-of-sight or vertical is not yet confirmed from the full text.
     This is the paper's result, not ours.</em>`);
  return new Marker({ element: el, anchor: "left", offset: [-8, 0] }).setLngLat(region.centre).setPopup(popup).addTo(map);
}

function stretchTip(p) {
  return `<strong>${esc(p.name || p.subtype)} ${esc(p.ref)}</strong> (${esc(p.stretch_id)})<br>
    Class: ${esc(p.risk_class)} · rank ${p.rank ?? "n/a"}<br>
    Worst tenth: ${fmt(p.p10_rate)} cm/yr · mean ${fmt(p.mean_rate)} cm/yr<br>
    Gradient: ${fmt(p.gradient)} mm/yr per 100 m<br>
    Coverage ${fmt(100 * p.coverage, 0)}% · ±${fmt(p.mean_std)} cm/yr · confidence ${esc(p.confidence)}`;
}
for (const layer of ["stretches", "rail", "roads", "hexagons"]) {
  map.on("mouseenter", layer, () => { map.getCanvas().style.cursor = "pointer"; });
  map.on("mouseleave", layer, () => { map.getCanvas().style.cursor = ""; hideTip(); });
}
map.on("mousemove", "stretches", (e) => showTip(e.originalEvent, stretchTip(e.features[0].properties)));
map.on("mousemove", "hexagons", (e) => {
  if (map.queryRenderedFeatures(e.point, { layers: ["stretches"] }).length) return;
  const p = e.features[0].properties;
  showTip(e.originalEvent, `<strong>Neighbourhood ${esc(p.hex_id)}</strong><br>Class: ${esc(p.risk_class)}<br>
    Median ${fmt(p.median_rate)} cm/yr · worst tenth ${fmt(p.p10_rate)} cm/yr<br>Coverage ${fmt(100 * p.coverage, 0)}%`);
});
map.on("mousemove", "rail", (e) => {
  if (current?.status === "results") return;
  const p = e.features[0].properties;
  showTip(e.originalEvent, `${esc(p.name || "Railway")} (${esc(p.subtype)})<br><em>No velocity data yet.</em>`);
});

// ---------------------------------------------------------- simulated demo ----

function diverging(v, vmax) {
  // #8f1d1e (sinking) .. #efefef (0) .. #0e3d7e (rising), piecewise through #ec4647 and #338ced
  const stops = [[-1, [143, 29, 30]], [-0.5, [236, 70, 71]], [0, [239, 239, 239]], [0.5, [51, 140, 237]], [1, [14, 61, 126]]];
  const t = Math.max(-1, Math.min(1, v / vmax));
  for (let i = 0; i < stops.length - 1; i++) {
    const [a, ca] = stops[i]; const [b, cb] = stops[i + 1];
    if (t >= a && t <= b) {
      const f = (t - a) / (b - a);
      return `rgb(${ca.map((c, k) => Math.round(c + f * (cb[k] - c))).join(",")})`;
    }
  }
  return "#efefef";
}

function drawSimMap(demo) {
  const svg = document.getElementById("sim-map");
  const W = 500; const k = W / demo.size_km;
  const vals = demo.field.values; const n = vals.length; const cell = W / n;
  const vmax = 12;
  let out = "";
  vals.forEach((row, i) => row.forEach((v, j) => {
    out += `<rect x="${(j * cell).toFixed(1)}" y="${(i * cell).toFixed(1)}" width="${(cell + 0.5).toFixed(1)}" height="${(cell + 0.5).toFixed(1)}" fill="${diverging(v, vmax)}"/>`;
  }));
  const order = [...demo.stretches].sort((a, b) => CLASS_ORDER.indexOf(b.risk_class) - CLASS_ORDER.indexOf(a.risk_class));
  for (const s of order) {
    const pts = s.coords.map(([x, y]) => `${(x * k).toFixed(1)},${(W - y * k).toFixed(1)}`).join(" ");
    out += `<polyline points="${pts}" fill="none" stroke="#ffffff" stroke-width="7" stroke-linecap="round"/>`;
    out += `<polyline class="sim-stretch" data-id="${esc(s.id)}" points="${pts}" fill="none" stroke="${CLASS_COLOURS[s.risk_class]}" stroke-width="4" stroke-linecap="round"/>`;
    out += `<polyline class="sim-hit" data-id="${esc(s.id)}" points="${pts}" fill="none" stroke="transparent" stroke-width="14"/>`;
  }
  out += `<text x="8" y="${W - 8}" font-size="12" fill="#191919">SIMULATED · not a real place</text>`;
  svg.innerHTML = out;
  const byId = Object.fromEntries(demo.stretches.map((s) => [s.id, s]));
  svg.querySelectorAll(".sim-hit").forEach((el) => {
    el.addEventListener("mousemove", (evt) => {
      const s = byId[el.dataset.id];
      showTip(evt, `<strong>${esc(s.name)}</strong> (${esc(s.id)}, simulated)<br>Class: ${esc(s.risk_class)} · rank ${s.rank ?? "n/a"}<br>
        Worst tenth: ${fmt(s.p10_rate)} cm/yr<br>Gradient: ${fmt(s.gradient)} mm/yr per 100 m`);
    });
    el.addEventListener("mouseleave", hideTip);
  });
  const top = demo.stretches.filter((s) => s.rank !== null).sort((a, b) => a.rank - b.rank).slice(0, 10);
  document.querySelector("#sim-table tbody").innerHTML = top.map((s) => `<tr><td class="num">${s.rank}</td>
    <td>${esc(s.name)} · ${esc(s.id)}</td><td>${chip(s.risk_class)}</td><td class="num">${fmt(s.p10_rate)}</td>
    <td class="num">${fmt(s.gradient)}</td></tr>`).join("");
  document.getElementById("sim-label").textContent = demo.label;
}

const METHOD_NAMES = { baseline: "Classical baseline", model_s1_zero_shot: "U-Net, Sentinel-1 sims only", model_nisar_ft: "U-Net, fine-tuned on NISAR sims" };

function drawExperiment(exp) {
  const rows = [];
  for (const [test, methods] of Object.entries(exp.tests)) {
    for (const [m, v] of Object.entries(methods)) {
      rows.push(`<tr><td>${esc(test)}</td><td>${esc(METHOD_NAMES[m] || m)}</td><td class="num">${fmt(v.rmse, 2)}</td>
        <td class="num">${fmt(v.rmse_deforming, 2)}</td><td class="num">${fmt(v.f1, 2)}</td><td class="num">${fmt(v.coverage_95, 2)}</td></tr>`);
    }
  }
  document.getElementById("experiment").innerHTML = `
    <div class="callout"><strong>What this run shows.</strong> The U-Net's overall error is low because it predicts almost
      zero everywhere and most simulated pixels are stable. On the pixels that actually sink, its error stays near
      3 cm/yr whatever the record length, and its F1 score for finding them is 0.0-0.2. The classical baseline is
      very noisy (18.7 cm/yr at 5 dates) but does see the sinking areas. <strong>Neither method is good enough yet</strong>;
      the next run trains longer on a GPU. See docs/results.md.</div>
    <table class="table" style="margin-top:12px"><thead><tr><th>Simulated test set</th><th>Method</th><th class="num">RMSE (cm/yr)</th>
      <th class="num">RMSE, sinking pixels</th><th class="num">F1 (sinking)</th><th class="num">95% interval coverage</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
}

getJSON("data/simulated/demo.json").then((demo) => {
  drawSimMap(demo.risk_demo);
  if (demo.experiment) drawExperiment(demo.experiment);
}).catch((err) => {
  document.getElementById("sim-label").textContent = `Simulator demo not exported (${err.message}).`;
});
