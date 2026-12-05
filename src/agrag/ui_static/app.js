// Agentic RAG Console. Server data is always rendered with textContent (never innerHTML).

const NODES = ["router", "direct", "retriever", "bridge", "reranker", "generator", "critic", "rewriter"];
const NODE_LABEL = {
  router: "Router", direct: "Direct reply", retriever: "Retriever", bridge: "Multi-hop bridge",
  reranker: "MMR re-ranker", generator: "Generator", critic: "Critic", rewriter: "Rewriter",
};

// ---------- helpers ----------

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : String(c));
  }
  return el;
}
const $ = (s) => document.querySelector(s);
const pill = (text, kind = "") => h("span", { class: `pill ${kind ? "pill-" + kind : ""}` }, text);
const plain = (text) => text.replaceAll("**", "");
const spinner = (label) => h("div", { class: "card row" }, h("span", { class: "spinner", "aria-hidden": "true" }), `${label}…`);
const errorBox = (msg) => h("p", { class: "alert alert-err", role: "alert" }, msg);

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

async function busy(button, fn) {
  button.disabled = true;
  try { return await fn(); } finally { button.disabled = false; }
}

// ---------- tabs ----------

function setupTabs() {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const select = (tab, focus = true) => {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    }
    if (focus) tab.focus();
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") select(tabs[(i + 1) % tabs.length]);
      if (e.key === "ArrowLeft") select(tabs[(i - 1 + tabs.length) % tabs.length]);
    });
  });
  return select;
}

// ---------- agent graph ----------

function renderFlow(trace = []) {
  const counts = {};
  const skipped = new Set();
  for (const s of trace) {
    counts[s.node] = (counts[s.node] || 0) + 1;
    if (s.skipped) skipped.add(s.node);
  }
  $("#flow").replaceChildren(...NODES.map((n) => {
    const ran = counts[n] && !skipped.has(n);
    const cls = `node ${ran ? "ran" : ""} ${skipped.has(n) ? "skipped" : ""}`;
    return h("li", {}, h("span", { class: cls, title: ran ? "ran" : skipped.has(n) ? "skipped" : "not used" },
      NODE_LABEL[n], counts[n] > 1 ? h("span", { class: "count" }, `×${counts[n]}`) : null));
  }));
}

// ---------- trace ----------

function kv(pairs) {
  return h("dl", { class: "kv" }, pairs.filter(([, v]) => v != null && v !== "").flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
}
const list = (items) => h("ul", {}, items.map((i) => h("li", {}, i)));
const bar = (value) => h("span", {}, h("span", { class: "bar", "aria-hidden": "true" }, h("span", { style: `width:${Math.round(value * 100)}%` })), value.toFixed(2));

function stepDetails(s) {
  switch (s.node) {
    case "router":
      return [kv([["route", s.route], ["reason", s.reason]]), s.sub_questions?.length > 1 ? list(s.sub_questions) : null];
    case "retriever":
      return [kv([["mode", s.mode], ["queries", String(s.queries.length)]]), list(s.queries.map((q) => `“${q}”`)),
        kv([["top docs", s.top_docs.join(", ")]])];
    case "bridge":
      if (s.skipped) return ["Not a multi-hop question, so no second hop."];
      return s.follow_ups.length ? [kv([["follow-ups", ""]]), list(s.follow_ups.map((q) => `“${q}”`)), kv([["top docs", s.top_docs.join(", ")]])]
        : ["No dependent clause found, so no second hop."];
    case "reranker":
      return [kv([["MMR", s.mmr ? "on" : "off"], ["passages", String(s.docs.length)]])];
    case "generator":
      return [kv([["citations", s.citations.join(", ") || "none"]])];
    case "critic":
      return [kv([["coverage", bar(s.coverage)], ["groundedness", bar(s.groundedness)],
        ["verdict", pill(s.verdict, s.verdict === "accept" ? "ok" : "warn")], ["reason", s.reason]])];
    case "rewriter":
      return [kv([["new query", `“${s.query}”`]])];
    case "direct":
      return ["Chit-chat: answered without retrieval."];
    default:
      return [];
  }
}

function renderTrace(trace) {
  return h("ol", { class: "timeline" }, trace.map((s) =>
    h("li", { class: `step ${s.skipped ? "skipped" : ""}` },
      h("div", { class: "step-head" }, h("h3", {}, NODE_LABEL[s.node] || s.node), h("span", { class: "mono" }, `${s.ms} ms`)),
      h("div", { class: "step-body" }, stepDetails(s)))));
}

// ---------- answer & passages ----------

function renderAnswer(text) {
  const parts = plain(text).split(/\[([^\]]+)\]/);
  return h("p", { class: "answer" }, parts.map((part, i) =>
    i % 2 === 1
      ? h("button", { type: "button", class: "cite", title: "Show source passage", onclick: () => showPassage(part) }, part)
      : part));
}

function showPassage(docId) {
  const el = document.querySelector(`.passage[data-doc="${CSS.escape(docId)}"]`);
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.remove("flash");
  void el.offsetWidth;
  el.classList.add("flash");
}

function renderPassages(contexts, citations) {
  const cited = new Set(citations);
  return h("ol", { class: "passages" }, contexts.map((c) =>
    h("li", { class: `passage ${cited.has(c.doc_id) ? "cited" : ""}`, "data-doc": c.doc_id },
      h("div", { class: "row between" },
        h("strong", { class: "mono" }, `${c.rank}. ${c.doc_id}`),
        cited.has(c.doc_id) ? pill("cited", "primary") : null),
      h("div", { class: "meta" }, c.section || c.title, h("span", { class: "mono" }, `rrf ${c.score}`)),
      h("p", {}, plain(c.text)))));
}

// ---------- ask ----------

function currentConfig() {
  return {
    mode: document.querySelector('input[name="mode"]:checked').value,
    mmr: $("#opt-mmr").checked,
    router: $("#opt-router").checked,
    critic: $("#opt-critic").checked,
  };
}

async function ask(question) {
  const out = $("#ask-result");
  out.replaceChildren(spinner("Agents working"));
  let r;
  try {
    r = await api("/api/ask", { question, ...currentConfig() });
  } catch (e) {
    renderFlow();
    return out.replaceChildren(errorBox(e.message));
  }
  renderFlow(r.trace);
  const crit = r.critique;
  out.replaceChildren(
    h("div", { class: "card" },
      h("div", { class: "row between" }, h("h2", {}, "Answer"),
        h("div", { class: "row" }, pill(r.route.replace("_", "-")), pill(`${r.total_ms} ms`),
          r.attempts ? pill(`${r.attempts} retr${r.attempts > 1 ? "ies" : "y"}`, "warn") : null,
          crit && crit.reason !== "critic disabled" ? pill(`grounded ${crit.groundedness.toFixed(2)}`, "ok") : null)),
      renderAnswer(r.answer)),
    h("div", { class: "layout-2" },
      h("div", { class: "card" }, h("h2", {}, "Agent trace"), renderTrace(r.trace)),
      h("div", { class: "card" }, h("h2", {}, `Retrieved passages (${r.contexts.length})`),
        r.contexts.length ? renderPassages(r.contexts, r.citations) : h("p", { class: "empty" }, "No retrieval for this question."))));
}

// ---------- compare ----------

async function compare(question) {
  const out = $("#compare-result");
  out.replaceChildren(spinner("Running 6 pipelines"));
  let data;
  try { data = await api("/api/compare", { question }); } catch (e) { return out.replaceChildren(errorBox(e.message)); }
  const full = data.results.at(-1);
  const fullDocs = new Set(full.contexts.map((c) => c.doc_id));
  out.replaceChildren(h("div", { class: "card" },
    h("p", { class: "hint" }, "Green documents are also retrieved by the full agentic pipeline."),
    h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["Pipeline", "Route", "Top documents", "Answer", "Time"].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, data.results.map((r) => {
        const docs = [...new Set(r.contexts.map((c) => c.doc_id))].slice(0, 5);
        return h("tr", { class: r === full ? "best" : "" },
          h("td", {}, h("strong", {}, r.pipeline)),
          h("td", {}, r.route.replace("_", "-")),
          h("td", {}, docs.map((d) => h("span", { class: `doc-tag ${fullDocs.has(d) ? "hit" : ""}` }, d))),
          h("td", {}, plain(r.answer).replace(/\s*\[[^\]]+\]/g, "").slice(0, 220) + (r.answer.length > 220 ? "…" : "")),
          h("td", { class: "num" }, `${r.total_ms} ms`));
      }))))));
}

// ---------- evaluation ----------

async function runEval(button) {
  const out = $("#eval-result");
  out.replaceChildren(spinner("Evaluating 40 questions × 6 pipelines"));
  let d;
  try { d = await busy(button, () => api("/api/eval", {})); } catch (e) { return out.replaceChildren(errorBox(e.message)); }
  const best = Object.fromEntries(d.metrics.map((m) => [m, Math.max(...d.rows.map((r) => r.overall[m]))]));
  const cell = (r, m) => h("td", { class: "num" },
    h("span", { class: "bar", "aria-hidden": "true" }, h("span", { style: `width:${r.overall[m] * 100}%` })),
    r.overall[m] === best[m] ? h("strong", {}, r.overall[m].toFixed(3)) : r.overall[m].toFixed(3));
  out.replaceChildren(
    h("div", { class: "card" },
      h("div", { class: "row between" }, h("h2", {}, "Ablation results"), pill(`${d.questions} questions · ${d.seconds}s`)),
      h("div", { class: "table-wrap", style: "margin-top:10px" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Pipeline"), d.metrics.map((m) => h("th", { scope: "col" }, m)), h("th", { scope: "col" }, "retries"))),
        h("tbody", {}, d.rows.map((r) => h("tr", {}, h("td", {}, h("strong", {}, r.pipeline)), d.metrics.map((m) => cell(r, m)), h("td", { class: "num" }, String(r.retries)))))))),
    h("div", { class: "card" },
      h("h2", {}, "By question type"),
      h("p", { class: "hint" }, "answer accuracy / full recall@5 (every relevant document retrieved)"),
      h("div", { class: "table-wrap", style: "margin-top:10px" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Pipeline"), d.kinds.map((k) => h("th", { scope: "col" }, `${k.kind} (${k.count})`)))),
        h("tbody", {}, d.rows.map((r) => h("tr", {}, h("td", {}, h("strong", {}, r.pipeline)),
          d.kinds.map((k) => h("td", { class: "num" }, `${r.by_kind[k.kind].answer_acc.toFixed(2)} / ${r.by_kind[k.kind]["full_recall@5"].toFixed(2)}`)))))))));
}

// ---------- knowledge base ----------

async function openDoc(docId, button) {
  document.querySelectorAll("#doc-list button").forEach((b) => b.removeAttribute("aria-current"));
  button.setAttribute("aria-current", "true");
  const view = $("#doc-view");
  try {
    const d = await api(`/api/docs/${docId.split("/").map(encodeURIComponent).join("/")}`);
    view.replaceChildren(h("h2", {}, d.title), h("p", { class: "hint mono" }, d.doc_id),
      ...d.sections.map((s) => h("div", { class: "doc-section" }, s.section ? h("h3", {}, s.section) : null, h("p", {}, plain(s.text)))));
  } catch (e) { view.replaceChildren(errorBox(e.message)); }
}

// ---------- boot ----------

async function boot() {
  setupTabs();
  renderFlow();
  const meta = await api("/api/meta");
  $("#status").replaceChildren(pill(`embedder ${meta.embedder}`, "primary"), pill(`reasoner ${meta.reasoner}`),
    pill(`${meta.docs.length} docs · ${meta.chunks} chunks`));

  $("#examples").append(...meta.examples.map((ex) => h("button", {
    type: "button", class: "chip",
    onclick: () => { $("#question").value = ex.question; ask(ex.question); },
  }, h("span", { class: "kind" }, ex.kind.replace("_", "-")), ex.question)));

  $("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); busy(e.submitter, () => ask($("#question").value.trim())); });
  $("#compare-form").addEventListener("submit", (e) => { e.preventDefault(); busy(e.submitter, () => compare($("#compare-question").value.trim())); });
  $("#eval-btn").addEventListener("click", (e) => runEval(e.currentTarget));

  $("#doc-list").append(...meta.docs.map((d) => {
    const b = h("button", { type: "button" }, d);
    b.addEventListener("click", () => openDoc(d, b));
    return h("li", {}, b);
  }));
}

boot().catch((e) => $("#status").replaceChildren(pill(`Failed to load: ${e.message}`, "err")));
