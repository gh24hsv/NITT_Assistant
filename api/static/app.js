"use strict";
// Chat client. Renders server-verified sections only; all text goes through textContent,
// and links come only from server-resolved sources with an http(s) URL.

const chat = document.getElementById("chat");
const form = document.getElementById("ask");
const input = document.getElementById("q");
const send = document.getElementById("send");
const statusEl = document.getElementById("status");

const ROUTE_LABELS = {
  navigate: "Official pages and documents",
  text_generated: "Summary of the cited sources",
  text_extractive: "Quoted from the cited sources",
  abstain_high_risk: "Please check the official documents",
  insufficient_evidence: "Not found in the indexed documents",
  error: "Error",
};

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function safeUrl(url) {
  try {
    const u = new URL(url);
    return u.protocol === "https:" || u.protocol === "http:" ? u.href : null;
  } catch { return null; }
}

function citeMarks(cites, msgId) {
  const frag = document.createDocumentFragment();
  for (const c of cites || []) {
    const sup = el("sup", "cite");
    const a = el("a", null, `[${c}]`);
    a.href = `#src-${msgId}-${c}`;
    sup.appendChild(a);
    frag.appendChild(sup);
  }
  return frag;
}

function addMessage(role, text) {
  const msg = el("div", `msg ${role}`);
  const bubble = el("div", "bubble", text);
  msg.appendChild(bubble);
  chat.appendChild(msg);
  msg.scrollIntoView({ behavior: "smooth", block: "end" });
  return bubble;
}

function renderSection(bubble, s, msgId, sources) {
  if (s.kind === "prose") {
    let p = bubble.querySelector("p.prose:last-of-type");
    if (!p || p.dataset.closed) { p = el("p", "prose"); bubble.appendChild(p); }
    p.appendChild(document.createTextNode((p.textContent ? " " : "") + s.text));
    p.appendChild(citeMarks(s.cites, msgId));
  } else if (s.kind === "excerpt") {
    const q = el("blockquote", "excerpt");
    if (s.heading) q.appendChild(el("span", "heading", s.heading));
    q.appendChild(document.createTextNode(s.text));
    q.appendChild(citeMarks(s.cites, msgId));
    bubble.appendChild(q);
  } else if (s.kind === "link") {
    const row = el("div", "linkrow");
    const src = sources[s.cites[0]];
    const href = src ? safeUrl(src.url) : null;
    if (href) {
      const a = el("a", null, s.text);
      a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer";
      row.append("→ ", a);
    } else {
      row.textContent = s.text;
    }
    bubble.appendChild(row);
  } else if (s.group && bubble.dataset.group !== s.group) {
    bubble.appendChild(el("p", "group-label", s.text));  // first section of an evidence group
  } else {
    bubble.appendChild(el("p", "notice", s.text));
  }
  bubble.dataset.group = s.group || "";
}

const DEV = new URLSearchParams(location.search).has("dev");

function renderPlan(bubble, plan) {
  if (!DEV || !plan) return;
  const box = el("details", "plan");
  box.appendChild(el("summary", null, `Plan: ${plan.template} → ${plan.outcome}`));
  const rows = [
    ["planner", plan.planner], ["contract", plan.contract], ["constraints", plan.constraints],
    ["executed", plan.executed], ["operators", plan.operators.join(" → ")],
    ["unsupported", plan.unsupported.join(", ") || "none"],
    ["groups", plan.groups.join(", ") || "-"],
    ["retrieval ms", plan.retrieval_ms.join(", ")], ["rerank ms", plan.rerank_ms.join(", ")],
    ["LLM calls", plan.llm_calls], ["total ms", plan.total_ms],
  ];
  const dl = el("dl");
  for (const [k, v] of rows) { dl.appendChild(el("dt", null, k)); dl.appendChild(el("dd", null, String(v))); }
  box.appendChild(dl);
  bubble.appendChild(box);
}

function renderSources(bubble, sources, msgId) {
  const list = Object.values(sources);
  if (!list.length) return;
  const box = el("div", "sources");
  box.appendChild(el("h3", null, "Sources"));
  const ol = el("ol");
  for (const s of list) {
    const li = el("li");
    li.id = `src-${msgId}-${s.marker}`;
    li.value = s.marker;
    const href = safeUrl(s.url);
    const a = el("a", null, s.label);
    if (href) { a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer"; }
    li.appendChild(a);
    const bits = [];
    if (s.page_start) bits.push(s.page_start === s.page_end ? `p. ${s.page_start}` : `pp. ${s.page_start}–${s.page_end}`);
    if (s.years_mentioned && s.years_mentioned.length) bits.push(`mentions ${s.years_mentioned.join(", ")}`);
    bits.push(`retrieved ${String(s.first_observed_at).slice(0, 10)}`);
    if (href) bits.push(new URL(href).hostname);
    li.appendChild(el("div", "meta", bits.join(" · ")));
    ol.appendChild(li);
  }
  box.appendChild(ol);
  bubble.appendChild(box);
}

let counter = 0;

async function ask(question) {
  const msgId = ++counter;
  addMessage("user", question);
  const bubble = addMessage("bot", "");
  bubble.appendChild(el("div", "thinking", "Searching…"));
  send.disabled = true;
  input.disabled = true;
  let finished = false;
  const pending = [];
  let sources = {};
  try {
    const res = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let route = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const ev = /^event: (.*)$/m.exec(block)?.[1];
        const data = JSON.parse(/^data: (.*)$/m.exec(block)?.[1] ?? "null");
        if (ev === "status" && data.route) route = data.route;
        else if (ev === "section") pending.push(data);
        else if (ev === "citations") for (const s of data) sources[s.marker] = s;
        else if (ev === "error") throw new Error(data.message);
        else if (ev === "done") {
          bubble.textContent = "";
          finished = true;
          bubble.appendChild(el("div", "route", ROUTE_LABELS[route] || ""));
          for (const s of pending) renderSection(bubble, s, msgId, sources);
          renderSources(bubble, sources, msgId);
          renderPlan(bubble, data.plan);
        }
      }
    }
    if (!finished) throw new Error("the answer was interrupted");
  } catch (err) {
    bubble.textContent = "";
    bubble.appendChild(el("p", "error", `The question could not be answered (${err.message}). Please try again.`));
  } finally {
    send.disabled = false;
    input.disabled = false;
    input.focus();
    bubble.scrollIntoView({ behavior: "smooth", block: "end" });
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if (!q) return;
  input.value = "";
  ask(q);
});

for (const b of document.querySelectorAll(".examples button")) {
  b.addEventListener("click", () => ask(b.textContent));
}

async function health() {
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    statusEl.textContent = h.ready ? `${h.documents} documents indexed` : "Starting…";
  } catch { statusEl.textContent = "Service unavailable"; }
}
health();
