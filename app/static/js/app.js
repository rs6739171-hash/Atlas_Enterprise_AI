import React, { useCallback, useEffect, useMemo, useState } from "https://esm.sh/react@18.3.1";
import { createRoot } from "https://esm.sh/react-dom@18.3.1/client";
import htm from "https://esm.sh/htm@3.1.1";

const html = htm.bind(React.createElement);

function buildHeaders(identity, extra = {}) {
  return {
    "X-Tenant-Id": identity.tenant || "default",
    "X-User-Sub": identity.subject || "anonymous",
    "X-User-Groups": identity.groups || "all",
    "X-User-Role": identity.role || "user",
    ...extra,
  };
}

async function apiFetch(path, identity, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: buildHeaders(identity, options.headers || {}),
  });
  const contentType = res.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await res.json()
    : await res.text();
  if (!res.ok) {
    const detail = typeof payload === "object" && payload ? payload.detail : payload;
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return payload;
}

function StatusBadge({ status }) {
  const safe = String(status || "unknown").toLowerCase();
  return html`<span className=${`status-badge status-${safe}`}>${safe}</span>`;
}

function PipelineMonitor({ documents, metrics, activeChatPhase, polling }) {
  const docCounts = metrics?.database?.documents || {};
  const chatStatuses = metrics?.runtime?.chat_statuses || {};
  const pendingDocs = documents.filter((d) => d.status === "pending");
  const processingDocs = documents.filter((d) => d.status === "processing");
  const readyCount = docCounts.ready || 0;
  const failedCount = docCounts.failed || 0;
  const ingestRunning = processingDocs.length > 0 || pendingDocs.length > 0;

  const ingestStages = [
    {
      step: "01",
      name: "S3 Presign Upload",
      meta: `${pendingDocs.length} pending`,
      state: pendingDocs.length > 0 ? "active" : readyCount > 0 ? "done" : "idle",
    },
    {
      step: "02",
      name: "Extract & Chunk",
      meta: "1200 / 180",
      state: processingDocs.length > 0 ? "active" : readyCount > 0 ? "done" : "idle",
    },
    {
      step: "03",
      name: "Gemini Embed",
      meta: metrics?.config?.embedding_model || "gemini-embedding",
      state: processingDocs.length > 0 ? "active" : readyCount > 0 ? "done" : "idle",
    },
    {
      step: "04",
      name: "Pinecone Upsert",
      meta: `${readyCount} ready`,
      state: readyCount > 0 ? "done" : processingDocs.length > 0 ? "active" : "idle",
    },
    {
      step: "05",
      name: "Postgres & Rius",
      meta: failedCount > 0 ? `${failedCount} failed` : "audited",
      state: failedCount > 0 ? "warn" : readyCount > 0 ? "done" : "idle",
    },
  ];

  const totalChats = Object.values(chatStatuses).reduce((a, b) => a + b, 0);
  const ragStages = [
    {
      step: "01",
      name: "NeMo Input Rail",
      meta: `${chatStatuses.blocked || 0} blocked`,
      state: activeChatPhase === 1 ? "active" : totalChats > 0 ? "done" : "idle",
    },
    {
      step: "02",
      name: "Pinecone ACL",
      meta: `${chatStatuses.no_evidence || 0} no-ev`,
      state: activeChatPhase === 2 ? "active" : totalChats > 0 ? "done" : "idle",
    },
    {
      step: "03",
      name: "LangGraph RAG",
      meta: metrics?.config?.llm_model || "gemini",
      state: activeChatPhase === 3 ? "active" : totalChats > 0 ? "done" : "idle",
    },
    {
      step: "04",
      name: "Output & HITL",
      meta: `${chatStatuses.hitl_required || 0} hitl`,
      state: activeChatPhase === 4 ? "active" : (chatStatuses.hitl_required || 0) > 0 ? "warn" : totalChats > 0 ? "done" : "idle",
    },
    {
      step: "05",
      name: "Memory & Rius",
      meta: `${metrics?.database?.conversations?.messages_total || 0} msgs`,
      state: activeChatPhase === 5 ? "active" : totalChats > 0 ? "done" : "idle",
    },
  ];

  return html`
    <section className="glass pipeline-panel">
      <div className="section-head">
        <div>
          <h2>Live Background Pipeline Monitor</h2>
          <div className="section-sub">
            Real-time view of asynchronous document ingestion and guarded LangGraph RAG execution
          </div>
        </div>
        <div className="pill">
          <span className=${`dot ${polling ? "live" : "warn"}`}></span>
          <span>${polling ? "Auto-Sync 4s" : "Paused"}</span>
        </div>
      </div>

      <div className="pipeline-grid">
        <div className=${`glass-soft pipeline-track ${ingestRunning ? "running" : ""}`}>
          <div className="track-header">
            <div className="track-title">
              <span className=${`dot ${processingDocs.length > 0 ? "live" : pendingDocs.length > 0 ? "warn" : ""}`}></span>
              <span>Document Ingestion Pipeline</span>
            </div>
            <${StatusBadge}
              status=${processingDocs.length > 0 ? "processing" : pendingDocs.length > 0 ? "pending" : "ready"}
            />
          </div>
          <div className="stages-row">
            ${ingestStages.map(
              (st) => html`
                <div key=${st.step} className=${`stage-node ${st.state}`}>
                  <div className="stage-step">
                    <span>STAGE ${st.step}</span>
                    ${st.state === "active" ? html`<span className="dot live"></span>` : null}
                  </div>
                  <div className="stage-name">${st.name}</div>
                  <div className="stage-meta mono">${st.meta}</div>
                </div>
              `
            )}
          </div>
          <div className="bg-jobs-strip">
            <span>Background queue:</span>
            ${processingDocs.length === 0 && pendingDocs.length === 0
              ? html`<span className="mono">Idle — all queued documents processed</span>`
              : [...processingDocs, ...pendingDocs].slice(0, 4).map(
                  (d) => html`
                    <span key=${d.id} className="pill mono">
                      <span className=${`dot ${d.status === "processing" ? "live" : "warn"}`}></span>
                      ${d.title} (${d.status})
                    </span>
                  `
                )}
          </div>
        </div>

        <div className=${`glass-soft pipeline-track ${activeChatPhase > 0 ? "running" : ""}`}>
          <div className="track-header">
            <div className="track-title">
              <span className=${`dot ${activeChatPhase > 0 ? "live" : ""}`}></span>
              <span>Guarded RAG & Memory Pipeline</span>
            </div>
            <${StatusBadge} status=${activeChatPhase > 0 ? "running" : "ok"} />
          </div>
          <div className="stages-row">
            ${ragStages.map(
              (st) => html`
                <div key=${st.step} className=${`stage-node ${st.state}`}>
                  <div className="stage-step">
                    <span>STAGE ${st.step}</span>
                    ${st.state === "active" ? html`<span className="dot live"></span>` : null}
                  </div>
                  <div className="stage-name">${st.name}</div>
                  <div className="stage-meta mono">${st.meta}</div>
                </div>
              `
            )}
          </div>
          <div className="bg-jobs-strip">
            <span>Telemetry:</span>
            <span className="mono">
              answered=${chatStatuses.answered || 0} · hitl=${chatStatuses.hitl_required || 0} · blocked=${chatStatuses.blocked || 0}
            </span>
          </div>
        </div>
      </div>
    </section>
  `;
}

function ChatPanel({ identity, onChatPhase, onRefresh, onOpenApprovals, notify }) {
  const [conversations, setConversations] = useState([]);
  const [activeConvId, setActiveConvId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState(false);

  const loadConversations = useCallback(async () => {
    try {
      const list = await apiFetch("/conversations?limit=25", identity);
      setConversations(list);
    } catch (err) {
      notify(err.message);
    }
  }, [identity, notify]);

  const loadConversationMessages = useCallback(
    async (convId) => {
      if (!convId) {
        setMessages([]);
        return;
      }
      try {
        const rows = await apiFetch(`/conversations/${convId}`, identity);
        setMessages(rows);
      } catch (err) {
        notify(err.message);
      }
    },
    [identity, notify]
  );

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  useEffect(() => {
    loadConversationMessages(activeConvId);
  }, [activeConvId, loadConversationMessages]);

  async function handleSend(e) {
    e.preventDefault();
    const q = question.trim();
    if (!q || sending) return;
    setSending(true);
    setMessages((prev) => [...prev, { role: "user", content: q, pending: true }]);
    setQuestion("");

    let phaseTimer;
    let step = 1;
    onChatPhase(1);
    phaseTimer = setInterval(() => {
      step = step < 4 ? step + 1 : 4;
      onChatPhase(step);
    }, 550);

    try {
      const resp = await apiFetch("/chat", identity, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          conversation_id: activeConvId,
        }),
      });
      clearInterval(phaseTimer);
      onChatPhase(5);
      setActiveConvId(resp.conversation_id);
      setMessages((prev) => [
        ...prev.filter((m) => !m.pending),
        { role: "user", content: q },
        {
          role: "assistant",
          content: resp.answer,
          status: resp.status,
          sources: resp.sources || [],
          approval_id: resp.approval_id,
        },
      ]);
      await loadConversations();
      await onRefresh();
    } catch (err) {
      clearInterval(phaseTimer);
      setMessages((prev) => prev.filter((m) => !m.pending));
      notify(`Chat failed: ${err.message}`);
    } finally {
      setTimeout(() => onChatPhase(0), 1200);
      setSending(false);
    }
  }

  async function handleClear() {
    if (!activeConvId) return;
    try {
      await apiFetch(`/conversations/${activeConvId}`, identity, { method: "DELETE" });
      setActiveConvId(null);
      setMessages([]);
      await loadConversations();
      await onRefresh();
      notify("Conversation history cleared.");
    } catch (err) {
      notify(err.message);
    }
  }

  async function sendFeedback(rating) {
    try {
      await apiFetch("/feedback", identity, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rating, note: rating > 0 ? "Helpful UI answer" : "Needs improvement" }),
      });
      await onRefresh();
      notify(rating > 0 ? "Positive feedback recorded." : "Negative feedback recorded.");
    } catch (err) {
      notify(err.message);
    }
  }

  return html`
    <div className="two-col">
      <div className="glass card">
        <div className="section-head" style=${{ marginBottom: "12px" }}>
          <h2>Sessions</h2>
          <button
            className="btn btn-primary"
            onClick=${() => {
              setActiveConvId(null);
              setMessages([]);
            }}
          >
            + New
          </button>
        </div>
        <div className="conv-list">
          ${conversations.length === 0
            ? html`<div className="section-sub">No persisted conversations yet.</div>`
            : conversations.map(
                (c) => html`
                  <button
                    key=${c.conversation_id}
                    className=${`conv-item ${activeConvId === c.conversation_id ? "active" : ""}`}
                    onClick=${() => setActiveConvId(c.conversation_id)}
                  >
                    <div style=${{ fontSize: "12.5px", fontWeight: 600 }}>
                      ${(c.last_content || "Conversation").slice(0, 48)}
                    </div>
                    <div className="section-sub mono" style=${{ marginTop: "4px" }}>
                      ${c.message_count} msgs · ${String(c.conversation_id).slice(0, 8)}
                    </div>
                  </button>
                `
              )}
        </div>
      </div>

      <div className="glass card form-stack">
        <div className="section-head">
          <div>
            <h2>Guarded Enterprise Chat</h2>
            <div className="section-sub mono">
              ${activeConvId ? `Session ${activeConvId}` : "New PostgreSQL-backed session"}
            </div>
          </div>
          <div className="row-actions">
            ${activeConvId
              ? html`<button className="btn btn-danger" onClick=${handleClear}>Clear</button>`
              : null}
          </div>
        </div>

        <div className="chat-stream">
          ${messages.length === 0
            ? html`
                <div className="section-sub" style=${{ margin: "auto", textAlign: "center" }}>
                  Ask a question grounded in your ingested tenant documents.<br />
                  NeMo Guardrails, Pinecone ACLs, Gemini, and PostgreSQL memory run automatically.
                </div>
              `
            : messages.map(
                (msg, idx) => html`
                  <div key=${idx} className=${`msg-bubble ${msg.role === "user" ? "msg-user" : "msg-assistant"}`}>
                    <div>${msg.content}</div>
                    ${msg.status
                      ? html`
                          <div className="row-actions" style=${{ marginTop: "8px", alignItems: "center" }}>
                            <${StatusBadge} status=${msg.status} />
                            ${msg.approval_id
                              ? html`
                                  <button className="btn" onClick=${onOpenApprovals}>
                                    Review HITL (${String(msg.approval_id).slice(0, 8)})
                                  </button>
                                `
                              : null}
                            ${msg.role === "assistant"
                              ? html`
                                  <button className="btn" onClick=${() => sendFeedback(1)}>Helpful</button>
                                  <button className="btn" onClick=${() => sendFeedback(-1)}>Flag</button>
                                `
                              : null}
                          </div>
                        `
                      : null}
                    ${msg.sources && msg.sources.length > 0
                      ? html`
                          <div className="sources-row">
                            ${msg.sources.map(
                              (s) => html`
                                <span key=${s.index} className="source-chip" title=${s.excerpt || ""}>
                                  [${s.index}] ${s.title || "Doc"} · p.${s.page || 1}
                                </span>
                              `
                            )}
                          </div>
                        `
                      : null}
                  </div>
                `
              )}
        </div>

        <form onSubmit=${handleSend} className="row-actions" style=${{ alignItems: "stretch" }}>
          <input
            className="input"
            style=${{ flex: 1 }}
            placeholder="Ask Atlas Enterprise AI..."
            value=${question}
            onInput=${(e) => setQuestion(e.target.value)}
            disabled=${sending}
          />
          <button className="btn btn-primary" type="submit" disabled=${sending || !question.trim()}>
            ${sending ? "Running..." : "Send"}
          </button>
        </form>
      </div>
    </div>
  `;
}

function DocumentsPanel({ identity, documents, onRefresh, notify }) {
  const [file, setFile] = useState(null);
  const [title, setTitle] = useState("");
  const [groups, setGroups] = useState("all");
  const [uploading, setUploading] = useState(false);

  const [regTitle, setRegTitle] = useState("");
  const [regKey, setRegKey] = useState("");
  const [regGroups, setRegGroups] = useState("all");

  async function handlePresignUpload(e) {
    e.preventDefault();
    if (!file || uploading) return;
    setUploading(true);
    try {
      const presigned = await apiFetch("/uploads/presign", identity, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: file.name,
          title: title.trim() || undefined,
          content_type: file.type || undefined,
          size_bytes: file.size,
          allowed_groups: groups.split(",").map((g) => g.trim()).filter(Boolean),
        }),
      });

      const s3Resp = await fetch(presigned.upload_url, {
        method: "PUT",
        headers: presigned.headers,
        body: file,
      });
      if (!s3Resp.ok) {
        throw new Error(`S3 PUT failed (${s3Resp.status})`);
      }

      await apiFetch(`/ingest/${presigned.document_id}`, identity, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ background: true }),
      });

      setFile(null);
      setTitle("");
      await onRefresh();
      notify(`Uploaded ${file.name} and queued background ingestion.`);
    } catch (err) {
      notify(`Upload error: ${err.message}`);
    } finally {
      setUploading(false);
    }
  }

  async function handleRegister(e) {
    e.preventDefault();
    if (!regTitle.trim() || !regKey.trim()) return;
    try {
      const doc = await apiFetch("/documents", identity, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: regTitle.trim(),
          s3_key: regKey.trim(),
          allowed_groups: regGroups.split(",").map((g) => g.trim()).filter(Boolean),
        }),
      });
      setRegTitle("");
      setRegKey("");
      await onRefresh();
      notify(`Registered ${doc.title} (${doc.status}).`);
    } catch (err) {
      notify(err.message);
    }
  }

  async function triggerIngest(docId, background = true) {
    try {
      const res = await apiFetch(`/ingest/${docId}`, identity, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ background }),
      });
      await onRefresh();
      notify(`Ingestion ${res.status} for ${docId.slice(0, 8)}.`);
    } catch (err) {
      notify(err.message);
    }
  }

  async function triggerPending() {
    try {
      const res = await apiFetch("/ingest/pending", identity, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      await onRefresh();
      notify(`Processed ${res.processed} pending document(s).`);
    } catch (err) {
      notify(err.message);
    }
  }

  async function handleRetire(docId) {
    try {
      const res = await apiFetch(`/documents/${docId}`, identity, { method: "DELETE" });
      await onRefresh();
      notify(`Retired document (deleted ${res.deleted_vectors} vectors).`);
    } catch (err) {
      notify(err.message);
    }
  }

  return html`
    <div className="form-stack">
      <div className="equal-col">
        <form className="glass card form-stack" onSubmit=${handlePresignUpload}>
          <div className="section-head">
            <h2>Presigned S3 Upload & Auto-Ingest</h2>
            <span className="pill mono">PUT S3v4</span>
          </div>
          <label className="dropzone">
            <input
              type="file"
              accept=".pdf,.docx,.doc,.txt,.md"
              style=${{ display: "none" }}
              onChange=${(e) => setFile(e.target.files?.[0] || null)}
            />
            <div style=${{ fontWeight: 600, fontSize: "13px" }}>
              ${file ? `${file.name} (${Math.ceil(file.size / 1024)} KB)` : "Choose PDF, DOCX, TXT, or MD file"}
            </div>
            <div className="section-sub" style=${{ marginTop: "4px" }}>
              Requests presigned URL from FastAPI, uploads to S3, and launches background ingestion
            </div>
          </label>
          <input
            className="input"
            placeholder="Document title (optional)"
            value=${title}
            onInput=${(e) => setTitle(e.target.value)}
          />
          <input
            className="input"
            placeholder="Allowed groups (comma-separated, e.g. all,eng)"
            value=${groups}
            onInput=${(e) => setGroups(e.target.value)}
          />
          <button className="btn btn-primary" type="submit" disabled=${!file || uploading}>
            ${uploading ? "Uploading & Queueing..." : "Upload to S3 & Ingest"}
          </button>
        </form>

        <form className="glass card form-stack" onSubmit=${handleRegister}>
          <div className="section-head">
            <h2>Register Existing S3 / ATLAS_DOCS Key</h2>
            <button type="button" className="btn" onClick=${triggerPending}>
              Run Pending Batch
            </button>
          </div>
          <input
            className="input"
            placeholder="Document title"
            value=${regTitle}
            onInput=${(e) => setRegTitle(e.target.value)}
          />
          <input
            className="input mono"
            placeholder="S3 key or ATLAS_DOCS filename (e.g. policy.pdf)"
            value=${regKey}
            onInput=${(e) => setRegKey(e.target.value)}
          />
          <input
            className="input"
            placeholder="Allowed groups (e.g. all)"
            value=${regGroups}
            onInput=${(e) => setRegGroups(e.target.value)}
          />
          <button className="btn btn-primary" type="submit" disabled=${!regTitle.trim() || !regKey.trim()}>
            Register Document
          </button>
        </form>
      </div>

      <div className="glass card">
        <div className="section-head" style=${{ marginBottom: "10px" }}>
          <h2>Tenant Documents (${documents.length})</h2>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Title</th>
                <th>S3 Key</th>
                <th>Groups</th>
                <th>Status</th>
                <th>Ver</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              ${documents.length === 0
                ? html`<tr><td colSpan="6" className="section-sub">No documents found for this principal.</td></tr>`
                : documents.map(
                    (doc) => html`
                      <tr key=${doc.id}>
                        <td><strong>${doc.title}</strong></td>
                        <td className="mono">${doc.s3_key}</td>
                        <td className="mono">${(doc.allowed_groups || []).join(", ")}</td>
                        <td><${StatusBadge} status=${doc.status} /></td>
                        <td className="mono">v${doc.current_version}</td>
                        <td>
                          <div className="row-actions">
                            ${doc.status !== "retired"
                              ? html`
                                  <button className="btn" onClick=${() => triggerIngest(doc.id, true)}>
                                    Ingest (BG)
                                  </button>
                                  <button className="btn btn-danger" onClick=${() => handleRetire(doc.id)}>
                                    Retire
                                  </button>
                                `
                              : html`<span className="section-sub">Archived</span>`}
                          </div>
                        </td>
                      </tr>
                    `
                  )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;
}

function ApprovalsPanel({ identity, approvals, onRefresh, notify }) {
  const [filter, setFilter] = useState("all");
  const [notes, setNotes] = useState({});

  const visible = useMemo(
    () => (filter === "all" ? approvals : approvals.filter((a) => a.status === filter)),
    [approvals, filter]
  );

  async function decide(id, decision) {
    try {
      await apiFetch(`/approvals/${id}/decision`, identity, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision, note: notes[id] || "" }),
      });
      await onRefresh();
      notify(`Approval ${decision}.`);
    } catch (err) {
      notify(err.message);
    }
  }

  return html`
    <div className="glass card form-stack">
      <div className="section-head">
        <div>
          <h2>Human-in-the-Loop (HITL) Approvals</h2>
          <div className="section-sub">High-impact actions gated by NeMo Guardrails Colang rules</div>
        </div>
        <div className="row-actions">
          ${["all", "pending", "approved", "rejected"].map(
            (st) => html`
              <button
                key=${st}
                className=${`btn ${filter === st ? "btn-primary" : ""}`}
                onClick=${() => setFilter(st)}
              >
                ${st}
              </button>
            `
          )}
        </div>
      </div>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Requester</th>
              <th>Action / Question</th>
              <th>Status</th>
              <th>Reviewer</th>
              <th>Decision</th>
            </tr>
          </thead>
          <tbody>
            ${visible.length === 0
              ? html`<tr><td colSpan="5" className="section-sub">No approval requests match filter.</td></tr>`
              : visible.map(
                  (a) => html`
                    <tr key=${a.id}>
                      <td className="mono">${a.requester}</td>
                      <td>${a.question}</td>
                      <td><${StatusBadge} status=${a.status} /></td>
                      <td className="mono">${a.reviewer || "—"}</td>
                      <td>
                        ${a.status === "pending"
                          ? html`
                              <div className="row-actions">
                                <input
                                  className="input"
                                  style=${{ width: "160px", padding: "6px 8px" }}
                                  placeholder="Optional note"
                                  value=${notes[a.id] || ""}
                                  onInput=${(e) => setNotes({ ...notes, [a.id]: e.target.value })}
                                />
                                <button className="btn btn-success" onClick=${() => decide(a.id, "approved")}>
                                  Approve
                                </button>
                                <button className="btn btn-danger" onClick=${() => decide(a.id, "rejected")}>
                                  Reject
                                </button>
                              </div>
                            `
                          : html`<span className="section-sub">Reviewed</span>`}
                      </td>
                    </tr>
                  `
                )}
          </tbody>
        </table>
      </div>
    </div>
  `;
}

function MetricsPanel({ identity, metrics }) {
  const [promText, setPromText] = useState("");

  async function loadProm() {
    try {
      const text = await apiFetch("/metrics?format=prometheus", identity);
      setPromText(text);
    } catch (err) {
      setPromText(`Error: ${err.message}`);
    }
  }

  const rt = metrics?.runtime || {};
  const db = metrics?.database || {};
  const cfg = metrics?.config || {};

  return html`
    <div className="form-stack">
      <div className="equal-col">
        <div className="glass card form-stack">
          <h2>PostgreSQL Aggregates</h2>
          <div className="section-sub">Live counts scoped to tenant <span className="mono">${metrics?.tenant_id}</span></div>
          <pre className="prom-box">${JSON.stringify(db, null, 2)}</pre>
        </div>

        <div className="glass card form-stack">
          <h2>Runtime & Stack Configuration</h2>
          <div className="section-sub">Rius observability, Gemini models, and route counters</div>
          <pre className="prom-box">${JSON.stringify({ runtime: rt, config: cfg }, null, 2)}</pre>
        </div>
      </div>

      <div className="glass card form-stack">
        <div className="section-head">
          <h2>Prometheus Exposition (<span className="mono">/metrics?format=prometheus</span>)</h2>
          <button className="btn" onClick=${loadProm}>Fetch Text Metrics</button>
        </div>
        ${promText ? html`<pre className="prom-box">${promText}</pre>` : null}
      </div>
    </div>
  `;
}

function App() {
  const [tab, setTab] = useState("chat");
  const [identity, setIdentity] = useState({
    tenant: "default",
    subject: "analyst",
    groups: "all",
    role: "user",
  });
  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [approvals, setApprovals] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [polling, setPolling] = useState(true);
  const [activeChatPhase, setActiveChatPhase] = useState(0);
  const [toast, setToast] = useState("");

  const notify = useCallback((msg) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(""), 4200);
    return () => clearTimeout(t);
  }, [toast]);

  const refreshAll = useCallback(
    async (isPoll = true) => {
      const opts = isPoll ? { headers: { "X-Atlas-Poll": "1" } } : {};
      const [hRes, docsRes, appsRes, metRes] = await Promise.allSettled([
        apiFetch("/health?check_db=true", identity, opts),
        apiFetch("/documents", identity, opts),
        apiFetch("/approvals", identity, opts),
        apiFetch("/metrics", identity, opts),
      ]);
      if (hRes.status === "fulfilled") {
        setHealth(hRes.value);
      } else {
        try {
          const baseHealth = await apiFetch("/health", identity, opts);
          setHealth({ ...baseHealth, status: "degraded", database: "error" });
        } catch {
          setHealth((prev) => ({
            ...(prev || {}),
            status: "degraded",
            database: "error",
            error: hRes.reason?.message,
          }));
        }
      }
      if (docsRes.status === "fulfilled") setDocuments(docsRes.value);
      if (appsRes.status === "fulfilled") setApprovals(appsRes.value);
      if (metRes.status === "fulfilled") setMetrics(metRes.value);
    },
    [identity]
  );

  useEffect(() => {
    refreshAll(true);
  }, [refreshAll]);

  useEffect(() => {
    if (!polling) return;
    const hasActiveJob = documents.some((d) => d.status === "pending" || d.status === "processing");
    const id = setInterval(() => refreshAll(true), hasActiveJob ? 4000 : 12000);
    return () => clearInterval(id);
  }, [polling, documents, refreshAll]);

  const pendingApprovals = approvals.filter((a) => a.status === "pending").length;
  const rt = metrics?.runtime || {};
  const convStats = metrics?.database?.conversations || {};
  const fbStats = metrics?.database?.feedback || {};

  return html`
    <div className="app-shell">
      <header className="glass topbar">
        <div className="brand">
          <div className="brand-mark">A</div>
          <div>
            <h1>Atlas Enterprise AI</h1>
            <p>Guarded RAG, S3 Ingestion & PostgreSQL Control Plane</p>
          </div>
        </div>
        <div className="topbar-controls">
          <span className="pill">
            <span className=${`dot ${health?.database === "ok" ? "live" : "err"}`}></span>
            <span>Postgres ${health?.database === "ok" ? "Connected" : "Checking"}</span>
          </span>
          <span className="pill mono">
            S3: ${health?.s3_bucket || "not configured"}
          </span>
          <button className="btn" onClick=${() => setPolling((p) => !p)}>
            ${polling ? "Pause Live" : "Resume Live"}
          </button>
          <button className="btn btn-primary" onClick=${() => refreshAll(false)}>Refresh</button>
        </div>
      </header>

      <section className="glass identity-bar">
        <div className="identity-fields">
          <div className="field-chip">
            <label>Tenant</label>
            <input
              value=${identity.tenant}
              onInput=${(e) => setIdentity({ ...identity, tenant: e.target.value })}
            />
          </div>
          <div className="field-chip">
            <label>User</label>
            <input
              value=${identity.subject}
              onInput=${(e) => setIdentity({ ...identity, subject: e.target.value })}
            />
          </div>
          <div className="field-chip">
            <label>Groups</label>
            <input
              value=${identity.groups}
              onInput=${(e) => setIdentity({ ...identity, groups: e.target.value })}
            />
          </div>
          <div className="field-chip">
            <label>Role</label>
            <select
              value=${identity.role}
              onChange=${(e) => setIdentity({ ...identity, role: e.target.value })}
            >
              <option value="user">user</option>
              <option value="admin">admin</option>
            </select>
          </div>
        </div>

        <nav className="nav-tabs">
          <button className=${`nav-tab ${tab === "chat" ? "active" : ""}`} onClick=${() => setTab("chat")}>
            Chat & Memory
          </button>
          <button className=${`nav-tab ${tab === "documents" ? "active" : ""}`} onClick=${() => setTab("documents")}>
            Documents <span className="badge-count">${documents.length}</span>
          </button>
          <button className=${`nav-tab ${tab === "approvals" ? "active" : ""}`} onClick=${() => setTab("approvals")}>
            Approvals <span className="badge-count">${pendingApprovals}</span>
          </button>
          <button className=${`nav-tab ${tab === "metrics" ? "active" : ""}`} onClick=${() => setTab("metrics")}>
            Metrics
          </button>
        </nav>
      </section>

      <${PipelineMonitor}
        documents=${documents}
        metrics=${metrics}
        activeChatPhase=${activeChatPhase}
        polling=${polling}
      />

      <section className="kpi-grid">
        <div className="glass kpi-card">
          <span className="kpi-label">HTTP Requests</span>
          <span className="kpi-value">${rt.requests_total ?? 0}</span>
          <span className="kpi-foot">Avg ${rt.avg_latency_ms ?? 0} ms · Max ${rt.max_latency_ms ?? 0} ms</span>
        </div>
        <div className="glass kpi-card">
          <span className="kpi-label">Documents Ready</span>
          <span className="kpi-value">${metrics?.database?.documents?.ready ?? 0}</span>
          <span className="kpi-foot">${documents.length} visible to principal</span>
        </div>
        <div className="glass kpi-card">
          <span className="kpi-label">Persisted Memory</span>
          <span className="kpi-value">${convStats.messages_total ?? 0}</span>
          <span className="kpi-foot">${convStats.conversations_total ?? 0} conversation(s)</span>
        </div>
        <div className="glass kpi-card">
          <span className="kpi-label">Pending HITL</span>
          <span className="kpi-value">${pendingApprovals}</span>
          <span className="kpi-foot">${fbStats.positive ?? 0} positive / ${fbStats.total ?? 0} feedback</span>
        </div>
      </section>

      ${tab === "chat"
        ? html`<${ChatPanel}
            identity=${identity}
            onChatPhase=${setActiveChatPhase}
            onRefresh=${refreshAll}
            onOpenApprovals=${() => setTab("approvals")}
            notify=${notify}
          />`
        : null}
      ${tab === "documents"
        ? html`<${DocumentsPanel}
            identity=${identity}
            documents=${documents}
            onRefresh=${refreshAll}
            notify=${notify}
          />`
        : null}
      ${tab === "approvals"
        ? html`<${ApprovalsPanel}
            identity=${identity}
            approvals=${approvals}
            onRefresh=${refreshAll}
            notify=${notify}
          />`
        : null}
      ${tab === "metrics"
        ? html`<${MetricsPanel} identity=${identity} metrics=${metrics} />`
        : null}

      ${toast ? html`<div className="toast">${toast}</div>` : null}
    </div>
  `;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
