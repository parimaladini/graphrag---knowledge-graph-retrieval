"use strict";
const $ = (id) => document.getElementById(id);

const EXAMPLES = [
  "Who supervised the founder of Halden Robotics?",
  "Who owns the company that supplies the joints of the Heron arm?",
  "Who directs the research partner of Pellworth Vision?",
  "Who introduced automated sorting at the company where Ingrid Solvang worked before?",
  "Which was founded first, Halden Robotics or Verrin Foundation?",
];

/* Builds an element. Text always goes in as text, never as HTML, because it can
   come from an uploaded document. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The server did not respond. Check that it is still running.");
  }
  if (response.status === 204) return null;
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof body?.detail === "string" ? body.detail : body?.detail?.[0]?.msg;
    throw new Error(detail || `The server returned an error (${response.status}).`);
  }
  return body;
}
const post = (path, data) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

function showError(message) {
  $("error").textContent = message || "";
  $("error").hidden = !message;
}

async function busy(button, label, work) {
  const original = button.textContent;
  button.disabled = true;
  button.textContent = label;
  try { return await work(); } finally { button.disabled = false; button.textContent = original; }
}

/* ---------- documents and status ---------- */
async function refresh() {
  const [status, documents] = await Promise.all([api("/api/status"), api("/api/documents")]);
  const engine = status.llm ? `Answers by ${status.model}` : "Offline mode: answers quote the documents, no LLM";
  $("status").textContent =
    `${status.documents} documents, ${status.entities} entities, ${status.relations} facts. ${engine}.`;
  $("documents").replaceChildren(...documents.map((d) =>
    el("li", {}, el("span", {}, d.title),
      el("button", { type: "button", "aria-label": `Remove ${d.title}`, onclick: (e) => remove(d, e.target) }, "Remove"))));
  if (!documents.length) $("documents").append(el("li", { class: "muted" }, "None yet. Load the samples to try it."));
}

function documentTask(button, label, work) {
  $("doc-message").textContent = "";
  return busy(button, label, async () => {
    try {
      $("doc-message").textContent = await work();
    } catch (error) {
      $("doc-message").textContent = error.message;
    }
    await refresh().catch((error) => showError(error.message));
  });
}

const remove = (doc, button) => {
  if (!confirm(`Remove "${doc.title}" from both databases?`)) return;
  documentTask(button, "Removing", async () => {
    await api(`/api/documents/${doc.id}`, { method: "DELETE" });
    return `Removed ${doc.title}.`;
  });
};
const summary = (r) => `Added ${r.title}: ${r.entities} entities, ${r.relations} facts.`;

$("sample").addEventListener("click", (e) => documentTask(e.target, "Reading documents", async () => {
  const { added } = await api("/api/documents/sample", { method: "POST" });
  return added ? `Added ${added} documents.` : "The samples are already loaded.";
}));
$("upload").addEventListener("submit", (e) => {
  e.preventDefault();
  documentTask(e.target.querySelector("[type=submit]"), "Reading file", async () => {
    const form = new FormData();
    form.append("file", $("file").files[0]);
    const result = await api("/api/documents/upload", { method: "POST", body: form });
    e.target.reset();
    return summary(result);
  });
});
$("paste").addEventListener("submit", (e) => {
  e.preventDefault();
  documentTask(e.target.querySelector("[type=submit]"), "Reading text", async () => {
    const result = await post("/api/documents", { title: $("title").value, text: $("text").value });
    e.target.reset();
    return summary(result);
  });
});

/* ---------- asking ---------- */
$("examples").append(...EXAMPLES.map((q) =>
  el("button", { type: "button", onclick: () => { $("question").value = q; $("ask").requestSubmit(); } }, q)));

$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const button = $("ask").querySelector(".primary");
  if (button.disabled) return;
  const question = $("question").value.trim(), k = Number($("count").value);
  showError("");
  busy(button, "Searching", async () => {
    try {
      const [graph, vector] = await Promise.all([
        post("/api/query", { question, k, mode: "graph" }),
        post("/api/query", { question, k, mode: "vector" }),
      ]);
      $("results").hidden = false;
      showAnswer($("graph-result"), "GraphRAG", graph);
      showAnswer($("vector-result"), "Standard RAG", vector);
      showPlan(graph);
      drawGraph(graph);
      if (graph.llm_error) showError(`${graph.llm_error}. Showing the offline answer instead.`);
    } catch (error) {
      showError(error.message);
    }
  });
});

function showAnswer(panel, name, result) {
  const numberOf = new Map(result.hits.map((h) => [h.chunk_id, h.number]));
  const note = result.answer.mode === "extractive" && result.hits.length
    ? el("p", { class: "muted" }, "Closest sentences from the documents.") : null;
  panel.replaceChildren(
    el("h2", {}, name),
    el("p", { class: "answer" }, result.answer.text),
    ...(note ? [note] : []),
    el("h3", {}, `Sources, found in ${result.retrieval_ms} ms`),
    el("ol", { class: "sources" }, ...result.hits.map((h) => el("li", {}, el("details", {},
      el("summary", {},
        el("strong", {}, `[${h.number}] ${h.title}`),
        ...h.sources.map((s) => el("span", { class: `tag ${s}` }, s === "graph" ? "graph" : "vector")),
        numberOf.has(h.linked_from)
          ? el("span", { class: "link" }, `reached from [${numberOf.get(h.linked_from)}] through ${h.via}`) : null),
      el("p", {}, h.text))))));
}

function showPlan(result) {
  const kinds = { simple: "Direct question", comparison: "Comparison", multi_hop: "Multi-step question" };
  const { plan, steps } = result;
  const names = plan.entities.length ? plan.entities.join(", ") : "none";
  const label = { vector: "pgvector", graph: "Neo4j", rerank: "Re-rank" };
  $("plan").replaceChildren(
    el("p", {}, `${kinds[plan.kind]}, planned by ${plan.planner === "llm" ? "the LLM" : "rules"}. Names matched in the graph: ${names}.`),
    el("table", { class: "steps" },
      el("thead", {}, el("tr", {}, el("th", {}, "Where"), el("th", {}, "Step"),
        el("th", { class: "num" }, "Found"), el("th", { class: "num time" }, "Time"))),
      el("tbody", {}, ...steps.map((s) => el("tr", {},
        el("td", {}, el("span", { class: `tag ${s.kind === "vector" ? "vector" : "graph"}` }, label[s.kind])),
        el("td", {}, s.label), el("td", { class: "num" }, String(s.found)),
        el("td", { class: "num time" }, `${s.ms} ms`))))));
}

/* ---------- graph drawing: a small force layout, computed once ---------- */
const SVG = "http://www.w3.org/2000/svg";
function svg(tag, attributes = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}
const words = (type) => type.toLowerCase().replaceAll("_", " ");
const shorten = (s, n) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);

function layout(nodes, edges, width, height) {
  nodes.forEach((n, i) => {
    const angle = (i / nodes.length) * 2 * Math.PI;
    n.x = width / 2 + Math.cos(angle) * width * 0.33;
    n.y = height / 2 + Math.sin(angle) * height * 0.33;
  });
  for (let step = 0; step < 400; step++) {
    const heat = 14 * (1 - step / 400);
    for (const n of nodes) { n.fx = (width / 2 - n.x) * 0.012; n.fy = (height / 2 - n.y) * 0.03; }
    for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
      const a = nodes[i], b = nodes[j];
      const dx = a.x - b.x || 0.1, dy = (a.y - b.y || 0.1) * 1.5; // names are wide, so push harder vertically
      const d2 = Math.max(dx * dx + dy * dy, 60), force = 9000 / d2, d = Math.sqrt(d2);
      a.fx += (dx / d) * force; a.fy += (dy / d) * force;
      b.fx -= (dx / d) * force; b.fy -= (dy / d) * force;
    }
    for (const { a, b } of edges) {
      const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1, pull = (d - 130) * 0.05;
      a.fx += (dx / d) * pull; a.fy += (dy / d) * pull;
      b.fx -= (dx / d) * pull; b.fy -= (dy / d) * pull;
    }
    for (const n of nodes) {
      const size = Math.hypot(n.fx, n.fy) || 1, move = Math.min(size, heat);
      n.x += (n.fx / size) * move;
      n.y += (n.fy / size) * move;
    }
  }
  // Stretch the result to fill the box, leaving room for names at the edges.
  const fit = (axis, low, high) => {
    const values = nodes.map((n) => n[axis]), min = Math.min(...values), span = Math.max(...values) - min;
    for (const n of nodes) n[axis] = span < 1 ? (low + high) / 2 : low + ((n[axis] - min) / span) * (high - low);
  };
  fit("x", 80, width - 80);
  fit("y", 28, height - 44);
}

function drawGraph(result) {
  const { nodes: all, edges: facts } = result.graph;
  const byKey = new Map(all.map((n) => [n.key, { ...n, degree: 0 }]));
  // Several facts between the same two names share one line.
  const merged = new Map();
  for (const f of facts) {
    const a = byKey.get(f.source), b = byKey.get(f.target);
    if (!a || !b) continue;
    const id = [f.source, f.target].sort().join("|");
    if (!merged.has(id)) { merged.set(id, { a, b, types: [] }); a.degree++; b.degree++; }
    const kind = words(f.type);
    if (!merged.get(id).types.includes(kind)) merged.get(id).types.push(kind);
  }
  const nodes = [...byKey.values()].filter((n) => n.degree).sort((a, b) => b.degree - a.degree).slice(0, 26);
  const shown = new Set(nodes);
  const edges = [...merged.values()].filter((e) => shown.has(e.a) && shown.has(e.b));
  $("facts").replaceChildren(...facts.filter((f) => byKey.has(f.source) && byKey.has(f.target)).map((f) =>
    el("li", {}, `${byKey.get(f.source).name}, ${words(f.type)}, ${byKey.get(f.target).name}`)));
  if (!nodes.length) {
    $("graph").replaceChildren(el("p", { class: "muted", style: "padding:14px;margin:0" }, "No facts were extracted from these sources."));
    return;
  }

  const width = Math.max($("graph").clientWidth || 800, 340), height = Math.min(480, 200 + nodes.length * 22);
  layout(nodes, edges, width, height);
  const asked = new Set(result.plan.entities);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "Entities and the facts linking them" });
  for (const e of edges) {
    e.line = svg("line", { x1: e.a.x, y1: e.a.y, x2: e.b.x, y2: e.b.y, class: "edge" });
    e.text = svg("text", { x: (e.a.x + e.b.x) / 2, y: (e.a.y + e.b.y) / 2 - 3, class: "edge-label" },
      shorten(e.types[0], 22) + (e.types.length > 1 ? ` +${e.types.length - 1}` : ""));
    e.text.append(svg("title", {}, e.types.join(", ")));
  }
  root.append(...edges.map((e) => e.line), ...edges.map((e) => e.text));
  let selected = null;
  const select = (node) => {
    selected = selected === node ? null : node;
    const near = new Set([selected]);
    for (const e of edges) {
      const on = !selected || e.a === selected || e.b === selected;
      if (on) { near.add(e.a); near.add(e.b); }
      e.line.classList.toggle("dim", !on);
      e.text.classList.toggle("dim", !on);
    }
    for (const n of nodes) {
      n.group.classList.toggle("dim", Boolean(selected) && !near.has(n));
      n.group.setAttribute("aria-pressed", String(n === selected));
    }
  };
  for (const n of nodes) {
    n.group = svg("g", { class: `node${asked.has(n.name) ? " asked" : ""}`, tabindex: 0, role: "button",
      "aria-pressed": "false", "aria-label": n.name, transform: `translate(${n.x} ${n.y})` });
    n.group.append(svg("circle", { r: 7 + Math.min(n.degree, 6) }), svg("text", { y: 26 }, shorten(n.name, 24)));
    n.group.addEventListener("click", () => select(n));
    n.group.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(n); }
    });
    root.append(n.group);
  }
  $("graph").replaceChildren(root);
}

/* ---------- saved benchmark ---------- */
async function showBenchmark() {
  const data = await api("/api/benchmark");
  if (!data) return;
  const percent = (x) => `${(100 * x).toFixed(1)}%`;
  $("benchmark-body").replaceChildren(
    el("p", { class: "muted" }, `${data.dataset}, ${data.questions} questions. ${data.headline_metric}.`),
    ...data.systems.map((s) => {
      const fill = el("div", { class: "fill" });
      fill.style.width = percent(s.headline);
      return el("div", { class: `bar${s.graph ? " graph-bar" : ""}` },
        el("div", { class: "row" }, el("span", {}, s.name), el("strong", {}, percent(s.headline))),
        el("div", { class: "track" }, fill));
    }));
  $("benchmark").hidden = false;
}

refresh().catch((error) => showError(error.message));
showBenchmark().catch(() => {});
