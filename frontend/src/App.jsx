import React, { useEffect, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

function stripInlineCitations(text) {
  if (!text) return "";
  return text
    .replace(/\s*\[[^,\[\]]+?,\s*Page\s*\d+\]/g, "")
    .replace(/\s+([.,;:])/g, "$1")
    .trim();
}

function statusDisplay(status) {
  if (status === "verified") {
    return { label: "Verified", dotCls: "dot dot-verified" };
  }
  if (status === "resolved_via_retry") {
    return { label: "Verified (retry)", dotCls: "dot dot-retry" };
  }
  if (status === "partially_grounded") {
    return { label: "Partially grounded", dotCls: "dot dot-retry" };
  }
  return { label: "Abstained", dotCls: "dot dot-abstained" };
}

function getOrCreateThreadId() {
  const existing = sessionStorage.getItem("rag_thread_id");
  if (existing) return existing;
  const created =
    typeof crypto !== "undefined" && crypto.randomUUID
      ? crypto.randomUUID()
      : `thread-${Date.now()}`;
  sessionStorage.setItem("rag_thread_id", created);
  return created;
}

export default function App() {
  const [threadId, setThreadId] = useState(getOrCreateThreadId);
  const [memoryTurns, setMemoryTurns] = useState(0);
  const [mode, setMode] = useState("hybrid_rerank");
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isIngesting, setIsIngesting] = useState(false);
  const [deletingDoc, setDeletingDoc] = useState(null);

  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [suggestions, setSuggestions] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [evalSummary, setEvalSummary] = useState(null);
  const [ingestNote, setIngestNote] = useState("");

  const [inspectedMsg, setInspectedMsg] = useState(null);
  const [showSystemStats, setShowSystemStats] = useState(false);
  const chatEndRef = useRef(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function refreshPanels(activeThread = threadId) {
    try {
      const [hRes, dRes, sRes, mRes, eRes, cRes] = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/documents`),
        fetch(`${API_BASE}/suggestions`),
        fetch(`${API_BASE}/metrics`),
        fetch(`${API_BASE}/eval/latest`),
        fetch(`${API_BASE}/conversations/${encodeURIComponent(activeThread)}`),
      ]);
      if (hRes.ok) setHealth(await hRes.json());
      if (dRes.ok) {
        const dJson = await dRes.json();
        setDocuments(dJson.documents || []);
      }
      if (sRes.ok) {
        const sJson = await sRes.json();
        setSuggestions(sJson.suggestions || []);
      }
      if (mRes.ok) setMetrics(await mRes.json());
      if (eRes.ok) setEvalSummary(await eRes.json());
      if (cRes.ok) {
        const cJson = await cRes.json();
        setMemoryTurns(cJson.turns || 0);
        if (messages.length === 0 && cJson.messages?.length > 0) {
          setMessages(
            cJson.messages.map((m, idx) => ({
              id: `restored-${idx}`,
              role: m.role,
              text: m.content,
              streaming: false,
            }))
          );
        }
      }
    } catch (err) {
      console.error("Failed refreshing diagnostics:", err);
    }
  }

  useEffect(() => {
    refreshPanels(threadId);
  }, []);

  async function handleNewChat() {
    try {
      await fetch(`${API_BASE}/conversations/${encodeURIComponent(threadId)}`, {
        method: "DELETE",
      });
    } catch (err) {
      console.error("Failed clearing thread:", err);
    }
    const nextId =
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `thread-${Date.now()}`;
    sessionStorage.setItem("rag_thread_id", nextId);
    setThreadId(nextId);
    setMemoryTurns(0);
    setMessages([]);
  }

  async function handleIngest() {
    setIsIngesting(true);
    setIngestNote("");
    try {
      const res = await fetch(`${API_BASE}/ingest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rebuild: false }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Sync failed");
      setIngestNote(`Synced ${data.documents_processed} PDFs (${data.total_chunks} chunks).`);
      await refreshPanels();
    } catch (err) {
      setIngestNote(`Error: ${err.message}`);
    } finally {
      setIsIngesting(false);
    }
  }

  async function handleUploadFiles(event) {
    const fileList = event.target.files;
    if (!fileList || fileList.length === 0) return;

    setIsIngesting(true);
    setIngestNote("");
    try {
      const formData = new FormData();
      for (const file of fileList) {
        formData.append("files", file);
      }
      const res = await fetch(`${API_BASE}/documents/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      setIngestNote(`Added/updated ${data.documents_processed} PDF(s).`);
      await refreshPanels();
    } catch (err) {
      setIngestNote(`Error: ${err.message}`);
    } finally {
      event.target.value = "";
      setIsIngesting(false);
    }
  }

  async function handleDeleteDocument(filename) {
    setDeletingDoc(filename);
    setIngestNote("");
    try {
      const res = await fetch(
        `${API_BASE}/documents/${encodeURIComponent(filename)}`,
        { method: "DELETE" }
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Delete failed");
      setIngestNote(`Deleted ${data.deleted_filename}.`);
      await refreshPanels();
    } catch (err) {
      setIngestNote(`Error: ${err.message}`);
    } finally {
      setDeletingDoc(null);
    }
  }

  async function submitQuery(promptText) {
    const trimmed = promptText.trim();
    if (!trimmed || isStreaming) return;

    setQuery("");
    const userMsgId = Date.now();
    const assistantId = userMsgId + 1;

    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: "user", text: trimmed },
      { id: assistantId, role: "assistant", text: "", streaming: true, mode },
    ]);
    setIsStreaming(true);

    try {
      const response = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: trimmed,
          mode,
          top_k: 4,
          stream: true,
          thread_id: threadId,
        }),
      });

      if (!response.ok || !response.body) {
        const errText = await response.text();
        throw new Error(errText || `HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          let eventType = "message";
          let dataStr = "";
          for (const line of lines) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);

          if (eventType === "node_step") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, activeStep: payload.node } : m
              )
            );
          } else if (eventType === "token") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, text: m.text + payload.delta } : m
              )
            );
          } else if (eventType === "replace") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, text: payload.answer } : m
              )
            );
          } else if (eventType === "done") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      query: payload.query,
                      text: payload.answer,
                      streaming: false,
                      activeStep: null,
                      status: payload.status,
                      query_route: payload.query_route,
                      rewritten_query: payload.rewritten_query,
                      node_trace: payload.node_trace || [],
                      citations: payload.citations || [],
                      retrieved_chunks: payload.retrieved_chunks || [],
                      guardrails: payload.guardrails,
                      latencies: payload.latencies_ms,
                      active_models: payload.active_models,
                    }
                  : m
              )
            );
          }
        }
      }
      await refreshPanels();
    } catch (err) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                text: `Could not complete request: ${err.message}`,
                streaming: false,
                status: "abstained",
              }
            : m
        )
      );
    } finally {
      setIsStreaming(false);
    }
  }

  return (
    <div className="app-shell">
      <div className="main-col">
        <div className="card chat-card">
          <div className="header-bar">
            <div>
              <h1 className="header-title">Document Assistant</h1>
              <div className="header-sub">
                Model: {health?.active_models?.generator_model || "Loading..."} ·{" "}
                {documents.length} document(s) · Memory: {memoryTurns}/{health?.active_models?.conversation_window_turns || 6} turns
              </div>
            </div>
            {messages.length > 0 && (
              <button
                type="button"
                className="btn btn-secondary"
                style={{ padding: "5px 10px", fontSize: 12 }}
                onClick={handleNewChat}
              >
                New chat
              </button>
            )}
          </div>

          <div className="chat-feed">
            {messages.length === 0 && (
              <div className="empty-state">
                <p style={{ marginBottom: 6, color: "#e5e7eb", fontWeight: 500 }}>
                  Ask anything about your synced documents
                </p>
                <p style={{ margin: 0, fontSize: 12.5 }}>
                  Upload new PDFs or remove existing ones anytime from the panel on the right.
                </p>
              </div>
            )}

            {messages.map((msg) => {
              if (msg.role === "user") {
                return (
                  <div key={msg.id} className="msg msg-user">
                    <div className="msg-user-label">You</div>
                    <div className="msg-body">{msg.text}</div>
                  </div>
                );
              }

              const st = msg.status ? statusDisplay(msg.status) : null;
              const cleanText = stripInlineCitations(msg.text);

              return (
                <div key={msg.id} className="msg msg-assistant">
                  <div className="msg-body">
                    {cleanText ||
                      (msg.streaming
                        ? msg.activeStep
                          ? `Thinking (${msg.activeStep.replace(/_/g, " ")})...`
                          : "Thinking..."
                        : "")}
                  </div>

                  {!msg.streaming && (msg.guardrails || msg.citations?.length > 0 || msg.node_trace?.length > 0) && (
                    <div className="msg-footer">
                      {st && (
                        <span className="status-dot">
                          <span className={st.dotCls} />
                          {st.label}
                        </span>
                      )}
                      {msg.citations?.length > 0 && (
                        <span>
                          · {msg.citations.length} source{msg.citations.length > 1 ? "s" : ""}
                        </span>
                      )}
                      <button
                        type="button"
                        className="link-btn"
                        onClick={() => setInspectedMsg(msg)}
                      >
                        View sources &amp; details
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
            <div ref={chatEndRef} />
          </div>

          <form
            className="query-form"
            onSubmit={(e) => {
              e.preventDefault();
              submitQuery(query);
            }}
          >
            <input
              className="query-input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={
                documents.length > 0
                  ? "Ask a question about your documents..."
                  : "Upload a PDF on the right to start asking questions..."
              }
            />
            <button className="btn" type="submit" disabled={isStreaming || documents.length === 0}>
              {isStreaming ? "..." : "Send"}
            </button>
          </form>

          {suggestions.length > 0 && (
            <div className="sample-prompts">
              {suggestions.map((s) => (
                <button
                  key={s}
                  type="button"
                  className="chip"
                  disabled={isStreaming}
                  onClick={() => submitQuery(s)}
                >
                  {s}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="side-col">
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h2 className="section-title" style={{ margin: 0 }}>Knowledge Base</h2>
            <button
              type="button"
              className="btn btn-secondary"
              style={{ padding: "4px 9px", fontSize: 11.5 }}
              onClick={handleIngest}
              disabled={isIngesting}
            >
              {isIngesting ? "Working..." : "Sync Folder"}
            </button>
          </div>
          <div className="upload-row">
            <label className="upload-label">
              {isIngesting ? "Uploading..." : "+ Add / Update PDFs"}
              <input
                type="file"
                accept=".pdf,application/pdf"
                multiple
                style={{ display: "none" }}
                disabled={isIngesting}
                onChange={handleUploadFiles}
              />
            </label>
            <span className="header-sub">{health?.indexed_chunks ?? 0} chunks</span>
          </div>
          {ingestNote && <div className="header-sub" style={{ marginTop: 6 }}>{ingestNote}</div>}

          <ul className="doc-list">
            {documents.length === 0 ? (
              <li className="header-sub">No documents indexed yet.</li>
            ) : (
              documents.map((doc) => (
                <li key={doc.filename} className="doc-item">
                  <div className="doc-meta">
                    <span className="doc-name" title={doc.filename}>{doc.filename}</span>
                    <span className="doc-stats">
                      {doc.pages}p · {doc.total_chunks} chunks
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn-danger-sm"
                    disabled={deletingDoc === doc.filename}
                    onClick={() => handleDeleteDocument(doc.filename)}
                  >
                    {deletingDoc === doc.filename ? "..." : "Delete"}
                  </button>
                </li>
              ))
            )}
          </ul>
        </div>

        <div className="card">
          <h2 className="section-title">Search Mode</h2>
          <div className="mode-group">
            {[
              { id: "hybrid_rerank", label: "Hybrid + Rerank" },
              { id: "hybrid_rrf", label: "Hybrid RRF" },
              { id: "dense_only", label: "Dense Only" },
            ].map((item) => (
              <button
                key={item.id}
                type="button"
                className={`mode-btn ${mode === item.id ? "active" : ""}`}
                onClick={() => setMode(item.id)}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>

        <div className="card">
          <button
            type="button"
            className="btn btn-secondary"
            style={{ width: "100%", fontSize: 12, padding: "7px 10px" }}
            onClick={() => setShowSystemStats((v) => !v)}
          >
            {showSystemStats ? "Hide System Latency & Benchmarks" : "Show System Latency & Benchmarks"}
          </button>

          {showSystemStats && (
            <div style={{ marginTop: 12 }}>
              <div className="kv-row">
                <span className="kv-label">Embedding</span>
                <span>{health?.active_models?.embedding_model || "n/a"}</span>
              </div>
              <div className="kv-row">
                <span className="kv-label">Reranker</span>
                <span>{health?.active_models?.reranker_model || "n/a"}</span>
              </div>
              <div className="kv-row">
                <span className="kv-label">LLM</span>
                <span>{health?.active_models?.generator_model || "n/a"}</span>
              </div>
              <div className="kv-row">
                <span className="kv-label">Abstain / Retry</span>
                <span>
                  {((metrics?.abstention_rate || 0) * 100).toFixed(0)}% /{" "}
                  {((metrics?.hallucination_retry_rate || 0) * 100).toFixed(0)}%
                </span>
              </div>

              <table className="stats-table" style={{ marginTop: 8 }}>
                <thead>
                  <tr>
                    <th>Stage</th>
                    <th>P50</th>
                    <th>P95</th>
                    <th>P99</th>
                  </tr>
                </thead>
                <tbody>
                  {["retrieval", "rerank", "generation", "total"].map((stage) => {
                    const st = metrics?.[stage] || { p50_ms: 0, p95_ms: 0, p99_ms: 0 };
                    return (
                      <tr key={stage}>
                        <td>{stage}</td>
                        <td>{st.p50_ms}ms</td>
                        <td>{st.p95_ms}ms</td>
                        <td>{st.p99_ms}ms</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>

              {evalSummary?.modes && Object.keys(evalSummary.modes).length > 0 && (
                <>
                  <h3 className="section-title" style={{ marginTop: 12 }}>Benchmark (/eval/latest)</h3>
                  <table className="stats-table">
                    <thead>
                      <tr>
                        <th>Mode</th>
                        <th>Recall</th>
                        <th>Ground</th>
                        <th>P95</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(evalSummary.modes).map(([mKey, mVal]) => (
                        <tr key={mKey}>
                          <td>{mKey}</td>
                          <td>{(mVal.retrieval_recall * 100).toFixed(0)}%</td>
                          <td>{(mVal.groundedness_rate * 100).toFixed(0)}%</td>
                          <td>{mVal.p95_latency_ms}ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </div>
          )}
        </div>
      </div>

      {inspectedMsg && (
        <div className="modal-backdrop" onClick={() => setInspectedMsg(null)}>
          <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <strong>Sources &amp; Verification Details</strong>
              <button
                type="button"
                className="chip"
                onClick={() => setInspectedMsg(null)}
              >
                Close
              </button>
            </div>

            {inspectedMsg.guardrails && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 10 }}>
                <span className="badge">Status: {inspectedMsg.status}</span>
                {inspectedMsg.query_route && (
                  <span className="badge">Route: {inspectedMsg.query_route}</span>
                )}
                <span className="badge">
                  Groundedness: {(inspectedMsg.guardrails.groundedness_score * 100).toFixed(0)}%
                </span>
                {inspectedMsg.guardrails.top_rerank_score != null && (
                  <span className="badge">
                    Top Rerank: {inspectedMsg.guardrails.top_rerank_score.toFixed(4)}
                  </span>
                )}
                {inspectedMsg.latencies && (
                  <span className="badge">
                    Latency: {inspectedMsg.latencies.total_ms}ms (ret{" "}
                    {inspectedMsg.latencies.retrieval_ms} / rerank{" "}
                    {inspectedMsg.latencies.rerank_ms} / gen{" "}
                    {inspectedMsg.latencies.generation_ms})
                  </span>
                )}
                {inspectedMsg.guardrails.reason && (
                  <span className="badge">Reason: {inspectedMsg.guardrails.reason}</span>
                )}
              </div>
            )}

            {inspectedMsg.rewritten_query &&
              inspectedMsg.rewritten_query !== inspectedMsg.query && (
                <div className="source-box" style={{ marginBottom: 10 }}>
                  <strong>Follow-up Resolved Query</strong>
                  <div className="header-sub" style={{ marginTop: 4 }}>
                    {inspectedMsg.rewritten_query}
                  </div>
                </div>
              )}

            {inspectedMsg.node_trace?.length > 0 && (
              <div className="source-box" style={{ marginBottom: 10 }}>
                <strong>LangGraph Execution Trace</strong>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 6 }}>
                  {inspectedMsg.node_trace.map((step, i) => (
                    <span key={`${step.node}-${i}`} className="badge">
                      {step.node} ({step.duration_ms}ms)
                    </span>
                  ))}
                </div>
              </div>
            )}

            {inspectedMsg.citations?.length > 0 ? (
              inspectedMsg.citations.map((c) => (
                <div key={c.chunk_id} className="source-box">
                  <strong>
                    {c.label} · {c.section} ({c.chunk_type})
                  </strong>
                  <pre>{c.excerpt}</pre>
                </div>
              ))
            ) : (
              <div className="header-sub">No verified citations attached to this response.</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
