// Talks to the FastAPI backend. Renders documents, answers, citations, and retrieved chunks with scores.
// All server text goes into the page with textContent, never innerHTML, so document text cannot inject markup.
const $ = (id) => document.getElementById(id);

function show(el, text, isError = false) {
  el.textContent = text;
  el.classList.toggle("error", isError);
}

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(`${body.detail || res.statusText} (HTTP ${res.status})`);
  return body;
}

async function loadDocuments() {
  const docs = await api("/documents");
  const list = $("doc-list");
  list.replaceChildren();
  if (docs.length === 0) {
    list.append(make("li", "muted", "No documents yet."));
    return;
  }
  for (const doc of docs) {
    const item = make("li", "doc-item");
    const info = make("div");
    info.append(make("div", "doc-name", doc.file_name), make("small", "muted", `${doc.pages} page(s) · ${doc.chunks} chunks`));
    const del = make("button", "danger", "Delete");
    del.addEventListener("click", () => removeDocument(doc));
    item.append(info, del);
    list.append(item);
  }
}

async function removeDocument(doc) {
  if (!confirm(`Delete ${doc.file_name} and all its chunks?`)) return;
  try {
    await api(`/documents/${doc.doc_id}`, { method: "DELETE" });
    show($("upload-status"), `Deleted ${doc.file_name}.`);
    await loadDocuments();
  } catch (err) {
    show($("upload-status"), err.message, true);
  }
}

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("file-input").files[0];
  if (!file) {
    show($("upload-status"), "Choose a PDF or DOCX file first.", true);
    return;
  }
  show($("upload-status"), `Uploading ${file.name}…`);
  const form = new FormData();
  form.append("file", file);
  try {
    const doc = await api("/documents", { method: "POST", body: form });
    show($("upload-status"), `Added ${doc.file_name} (${doc.chunks} chunks).`);
    $("upload-form").reset();
    await loadDocuments();
  } catch (err) {
    show($("upload-status"), err.message, true);
  }
});

function renderAnswer(r) {
  $("answer").classList.remove("hidden");
  $("answer-text").textContent = r.answer;
  $("refused-badge").classList.toggle("hidden", !r.refused);

  const list = $("citations");
  list.replaceChildren();
  if (r.citations.length === 0) list.append(make("li", "muted", "No citations."));
  for (const c of r.citations) {
    const where = c.page ? `page ${c.page}` : "whole document";
    list.append(make("li", "", `[${c.ref}] ${c.file_name}, ${where}, chunk ${c.chunk_index}`));
  }
  renderChunks(r);
}

function renderChunks(r) {
  $("chunks").classList.remove("hidden");
  $("chunk-count").textContent = `${r.retrieved_count} retrieved`;
  const box = $("chunk-list");
  box.replaceChildren();
  r.retrieved.forEach((hit, i) => {
    const details = make("details", "chunk");
    const place = hit.page ? ` · p.${hit.page}` : "";
    const summary = make("summary", "", `#${i + 1} · ${hit.file_name}${place} · similarity ${hit.score.toFixed(3)}`);
    details.append(summary, make("pre", "", hit.text));
    box.append(details);
  });
}

$("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) {
    show($("ask-status"), "Type a question first.", true);
    return;
  }
  show($("ask-status"), "Searching your documents…");
  try {
    const result = await api("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    renderAnswer(result);
    show($("ask-status"), "");
  } catch (err) {
    show($("ask-status"), err.message, true);
  }
});

loadDocuments().catch((err) => show($("upload-status"), err.message, true));
