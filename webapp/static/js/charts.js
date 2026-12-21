// Small helpers shared by the dashboard / result pages (Chart.js 4).
const NV_COLORS = ["#2563eb", "#0ea5a4", "#f59e0b", "#e11d48", "#7c3aed", "#16a34a"];

function nvData(id) {
  const el = document.getElementById(id);
  return el ? JSON.parse(el.textContent) : null;
}

function nvBar(canvasId, labels, datasets, opts = {}) {
  const el = document.getElementById(canvasId);
  if (!el) return;
  new Chart(el, {
    type: "bar",
    data: { labels, datasets: datasets.map((d, i) => ({ backgroundColor: d.color || NV_COLORS[i], borderRadius: 4, ...d })) },
    options: Object.assign({
      responsive: true, maintainAspectRatio: false, indexAxis: opts.horizontal ? "y" : "x",
      plugins: { legend: { display: datasets.length > 1 } },
      scales: { [opts.horizontal ? "x" : "y"]: { beginAtZero: true, max: opts.max, title: { display: !!opts.unit, text: opts.unit } } }
    }, opts.extra || {})
  });
}

function nvDoughnut(canvasId, labels, values, colors) {
  const el = document.getElementById(canvasId);
  if (!el) return;
  new Chart(el, {
    type: "doughnut",
    data: { labels, datasets: [{ data: values, backgroundColor: colors || NV_COLORS, borderWidth: values.map(v => (v ? 2 : 0)) }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "right" } } }
  });
}

function nvLine(canvasId, labels, datasets, opts = {}) {
  const el = document.getElementById(canvasId);
  if (!el) return;
  new Chart(el, {
    type: "line",
    data: { labels, datasets: datasets.map((d, i) => ({ borderColor: d.color || NV_COLORS[i], backgroundColor: "transparent",
                                                      tension: .3, pointRadius: 2, ...d })) },
    options: { responsive: true, maintainAspectRatio: false,
      scales: { x: { title: { display: !!opts.xUnit, text: opts.xUnit } }, y: { beginAtZero: !!opts.zero, title: { display: !!opts.yUnit, text: opts.yUnit } } } }
  });
}

// ---- page wiring (no inline scripts: CSP is script-src 'self') ----
document.addEventListener("DOMContentLoaded", () => {
  const dash = nvData("dash-data");
  if (dash) {
    nvDoughnut("distChart", dash.classes, dash.dist);
    nvBar("modelChart", dash.models.map(m => m.replace(/_/g, "-")), [
      { label: "Accuracy", data: dash.model_acc }, { label: "Macro-F1", data: dash.model_f1 }], { max: 100, unit: "%" });
    nvBar("dayChart", dash.days, [{ label: "Predictions", data: dash.day_counts }],
      { extra: { scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } } });
  }
  const adm = nvData("admin-data");
  if (adm) {
    nvDoughnut("statusChart", ["Pending", "Approved", "Rejected"], adm.status, ["#f59e0b", "#16a34a", "#dc2626"]);
    nvDoughnut("distChart", adm.classes, adm.dist);
    nvBar("dayChart", adm.days, [{ label: "Predictions", data: adm.day_counts }],
      { extra: { scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } } });
  }
  const probs = nvData("probs");
  if (probs) {
    const names = Object.keys(probs);
    const best = names.reduce((a, b) => (probs[a] > probs[b] ? a : b));
    nvBar("probChart", names, [{ label: "Probability (%)", data: names.map(n => +(probs[n] * 100).toFixed(2)),
      backgroundColor: names.map(n => (n === best ? "#2563eb" : "#cbd5e1")) }], { horizontal: true, max: 100, unit: "%" });
    const erp = nvData("erp");
    if (erp) nvLine("erpChart", erp.time_ms, Object.entries(erp.channels).map(([k, v]) => ({ label: k, data: v })),
      { xUnit: "time after image onset (ms)", yUnit: "amplitude (dataset units)" });
  }
  document.querySelectorAll("form[data-confirm]").forEach(f =>
    f.addEventListener("submit", e => { if (!confirm(f.dataset.confirm)) e.preventDefault(); }));
  document.querySelectorAll("select[data-autosubmit]").forEach(s =>
    s.addEventListener("change", () => s.form.submit()));
});
