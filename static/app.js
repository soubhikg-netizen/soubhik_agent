/* ==========================================================================
   BlogCraft Studio — Frontend Application Logic
   ========================================================================== */

(() => {
  const STAGES = ["research", "strategist", "architect", "writer", "critic", "editor"];
  const SETTINGS_KEY = "blogcraft_llm_settings_v1";

  const SAMPLES = {
    agentic: {
      topic: "Building Production AI Agents That Actually Ship: Architecture, Evals, and Guardrails",
      audience: "Engineering leaders, AI architects, and principal engineers",
      blog_type: "Technical Deep-Dive",
      voice_profile_id: "technical-architect",
      target_words: 1300,
      keywords: "production AI agents, agent evaluation, multi-stage workflows, LLM guardrails",
      notes: "Focus on why single-prompt demos fail in production, separating generation from rubric-based critique, and persisting agent interaction state for debugging and continuous improvement.",
    },
    cloud: {
      topic: "The Enterprise Cloud FinOps Playbook: Cutting 30% Waste Without Slowing Product Velocity",
      audience: "CTOs, VP Engineering, and Cloud Platform Leaders",
      blog_type: "Pragmatic How-To Playbook",
      voice_profile_id: "pragmatic-playbook",
      target_words: 1200,
      keywords: "cloud FinOps, unit economics, cloud cost optimization, platform engineering",
      notes: "Contrast top-down cost freezes against engineer-owned unit economics. Include a 30-day rollout checklist and concrete KPIs.",
    },
    gtm: {
      topic: "How Technical Consulting Leaders Turn One-Off Implementations Into Long-Term Executive Trust",
      audience: "Consulting leaders, enterprise architects, and GTM executives",
      blog_type: "Executive Point of View",
      voice_profile_id: "executive-thought-leader",
      target_words: 1100,
      keywords: "executive advisory, technical consulting, enterprise transformation, value realization",
      notes: "Highlight moving from ticket delivery to business-outcome framing, proactive risk calls, and repeatable executive communication habits.",
    },
  };

  const state = {
    health: null,
    voiceProfiles: [],
    sessions: [],
    batches: [],
    activeSession: null,
    selectedVersion: null,
    selectedOutlineTitle: "",
    activeTab: "preview",
    sessionEventSource: null,
    globalEventSource: null,
    settings: loadSettings(),
  };

  const $ = (id) => document.getElementById(id);

  function loadSettings() {
    try {
      const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
      return {
        provider: saved.provider || "",
        geminiModel: saved.geminiModel || "gemini-2.5-flash",
        geminiKey: saved.geminiKey || "",
        openaiBaseUrl: saved.openaiBaseUrl || "https://api.openai.com/v1",
        openaiModel: saved.openaiModel || "gpt-4o-mini",
        openaiKey: saved.openaiKey || "",
      };
    } catch {
      return {
        provider: "",
        geminiModel: "gemini-2.5-flash",
        geminiKey: "",
        openaiBaseUrl: "https://api.openai.com/v1",
        openaiModel: "gpt-4o-mini",
        openaiKey: "",
      };
    }
  }

  function saveSettings(next) {
    state.settings = next;
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
    renderProviderPill();
  }

  function effectiveProviderConfig() {
    const provider = state.settings.provider || state.health?.default_provider || "demo";
    if (provider === "gemini") {
      return {
        provider: "gemini",
        model: state.settings.geminiModel || state.health?.gemini_model || "gemini-2.5-flash",
        api_key: state.settings.geminiKey || "",
      };
    }
    if (provider === "openai") {
      return {
        provider: "openai",
        model: state.settings.openaiModel || state.health?.openai_model || "gpt-4o-mini",
        api_key: state.settings.openaiKey || "",
        base_url: state.settings.openaiBaseUrl || state.health?.openai_base_url || "https://api.openai.com/v1",
      };
    }
    return { provider: "demo", model: "gemini-2.5-flash-demo-studio" };
  }

  function llmHeaders() {
    const cfg = effectiveProviderConfig();
    const h = { "Content-Type": "application/json", "X-LLM-Provider": cfg.provider };
    if (cfg.model) h["X-LLM-Model"] = cfg.model;
    if (cfg.api_key) h["X-LLM-Api-Key"] = cfg.api_key;
    if (cfg.base_url) h["X-LLM-Base-Url"] = cfg.base_url;
    return h;
  }

  async function api(url, options = {}) {
    const resp = await fetch(url, {
      ...options,
      headers: { ...llmHeaders(), ...(options.headers || {}) },
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }

  function toast(message, type = "info") {
    const el = document.createElement("div");
    el.className = `toast ${type === "error" ? "error" : ""}`;
    el.textContent = message;
    $("toast-container").appendChild(el);
    setTimeout(() => el.remove(), 3400);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatTime(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function formatDateShort(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleDateString([], { month: "short", day: "numeric" });
  }

  /* ----------------------------------------------------------------------
     Clean Markdown Renderer (safe, zero dependencies)
     ---------------------------------------------------------------------- */
  function renderInlineMd(raw) {
    let s = escapeHtml(raw);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    return s;
  }

  function renderMarkdown(md) {
    if (!md || !md.trim()) return "";
    const lines = md.replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;
    let inCode = false;
    let codeBuf = [];
    let inTable = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };
    const closeTable = () => {
      if (inTable) { out.push("</tbody></table>"); inTable = false; }
    };

    for (const rawLine of lines) {
      if (rawLine.trim().startsWith("```")) {
        closeLists();
        closeTable();
        if (!inCode) {
          inCode = true;
          codeBuf = [];
        } else {
          out.push(`<pre><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`);
          inCode = false;
        }
        continue;
      }
      if (inCode) {
        codeBuf.push(rawLine);
        continue;
      }

      const line = rawLine.trim();
      if (!line) {
        closeLists();
        closeTable();
        continue;
      }

      if (line.startsWith("|") && line.endsWith("|")) {
        closeLists();
        const cells = line.slice(1, -1).split("|").map((c) => c.trim());
        if (cells.every((c) => /^[-:\s]+$/.test(c))) continue;
        if (!inTable) {
          out.push("<table><thead><tr>" + cells.map((c) => `<th>${renderInlineMd(c)}</th>`).join("") + "</tr></thead><tbody>");
          inTable = true;
        } else {
          out.push("<tr>" + cells.map((c) => `<td>${renderInlineMd(c)}</td>`).join("") + "</tr>");
        }
        continue;
      }
      closeTable();

      if (/^[-*]\s+/.test(line)) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        let content = line.replace(/^[-*]\s+/, "");
        content = content.replace(/^\[ \]\s*/, "☐ ").replace(/^\[x\]\s*/i, "☑ ");
        out.push(`<li>${renderInlineMd(content)}</li>`);
        continue;
      }

      if (/^\d+\.\s+/.test(line)) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${renderInlineMd(line.replace(/^\d+\.\s+/, ""))}</li>`);
        continue;
      }

      closeLists();
      if (line.startsWith("### ")) {
        out.push(`<h3>${renderInlineMd(line.slice(4))}</h3>`);
      } else if (line.startsWith("## ")) {
        out.push(`<h2>${renderInlineMd(line.slice(3))}</h2>`);
      } else if (line.startsWith("# ")) {
        out.push(`<h1>${renderInlineMd(line.slice(2))}</h1>`);
      } else if (line.startsWith("> ")) {
        out.push(`<blockquote><p>${renderInlineMd(line.slice(2))}</p></blockquote>`);
      } else {
        out.push(`<p>${renderInlineMd(line)}</p>`);
      }
    }

    if (inCode) out.push(`<pre><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`);
    closeLists();
    closeTable();
    return out.join("\n");
  }

  /* ----------------------------------------------------------------------
     Bootstrap & Data Loading
     ---------------------------------------------------------------------- */
  async function init() {
    bindEvents();
    try {
      const [health, voicesData] = await Promise.all([
        api("/api/health"),
        api("/api/voice-profiles"),
      ]);
      state.health = health;
      state.voiceProfiles = voicesData.voice_profiles || [];
      renderVoiceSelects();
      renderProviderPill();
      await refreshSessions();
      connectGlobalSSE();
    } catch (err) {
      toast(`Failed to connect to server: ${err.message}`, "error");
    }
  }

  async function refreshSessions() {
    const search = $("session-search").value.trim();
    const qs = search ? `?search=${encodeURIComponent(search)}` : "";
    const data = await api(`/api/sessions${qs}`);
    state.sessions = data.sessions || [];
    renderSessionList();
    renderStats(data.stats);
  }

  async function openSession(sessionId, { keepVersion = false } = {}) {
    try {
      const data = await api(`/api/sessions/${sessionId}`);
      state.activeSession = data.session;
      const drafts = state.activeSession.drafts || [];
      if (!keepVersion || !drafts.some((d) => d.version === state.selectedVersion)) {
        state.selectedVersion = drafts.length ? drafts[drafts.length - 1].version : null;
      }
      renderSessionList();
      renderActiveSession();
      connectSessionSSE(sessionId);
      $("sidebar").classList.remove("open");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function showNewBriefView() {
    closeSessionSSE();
    state.activeSession = null;
    state.selectedVersion = null;
    $("brief-view").hidden = false;
    $("session-view").hidden = true;
    $("pipeline-bar").hidden = true;
    $("workspace-actions").hidden = true;
    $("workspace-title").textContent = "New Blog Brief";
    $("workspace-meta").textContent = "Configure your brief and launch the 6-stage Google ADK + Google Search pipeline";
    $("chat-messages").innerHTML = `<div class="chat-empty"><p>Start a new blog post or pick a saved session from the library to view its complete interaction history and co-edit interactively.</p></div>`;
    $("chat-quick-prompts").hidden = true;
    $("chat-search-bar").hidden = true;
    $("chat-input").disabled = true;
    $("btn-send-chat").disabled = true;
    renderSessionList();
    $("sidebar").classList.remove("open");
  }

  /* ----------------------------------------------------------------------
     Rendering Functions
     ---------------------------------------------------------------------- */
  function renderStats(stats) {
    if (!stats) return;
    $("stat-posts").textContent = `${stats.total_sessions} ${stats.total_sessions === 1 ? "post" : "posts"}`;
    $("stat-interactions").textContent = `${stats.total_messages} interactions`;
  }

  function renderProviderPill() {
    const cfg = effectiveProviderConfig();
    const dot = $("provider-dot");
    const label = $("provider-label");
    if (cfg.provider === "gemini") {
      const hasKey = Boolean(cfg.api_key || state.health?.has_gemini_key || state.health?.use_vertex_ai);
      dot.classList.toggle("live", hasKey);
      label.textContent = hasKey ? `ADK Gemini · ${cfg.model}` : "ADK Gemini (key needed)";
    } else if (cfg.provider === "openai") {
      const hasKey = Boolean(cfg.api_key || state.health?.has_openai_key);
      dot.classList.toggle("live", hasKey);
      label.textContent = hasKey ? `ADK OpenAI · ${cfg.model}` : "ADK OpenAI (key needed)";
    } else {
      dot.classList.remove("live");
      label.textContent = "ADK Demo Studio (Offline)";
    }
  }

  function renderVoiceSelects() {
    const options = state.voiceProfiles
      .map((v) => `<option value="${escapeHtml(v.id)}">${escapeHtml(v.name)}</option>`)
      .join("");
    $("brief-voice").innerHTML = options;
    $("batch-voice").innerHTML = options;
  }

  function renderSessionList() {
    const container = $("session-list");
    if (!state.sessions.length) {
      container.innerHTML = `<div class="session-empty">No saved blog sessions yet.<br/>Create your first post to begin building your editorial library.</div>`;
      return;
    }
    container.innerHTML = state.sessions
      .map((s) => {
        const isActive = state.activeSession && state.activeSession.id === s.id;
        const statusLabel = s.status === "awaiting_outline" ? "review outline" : s.status;
        const scorePart = s.quality_score != null ? `<span>Score ${s.quality_score}</span>` : "";
        return `
          <div class="session-card ${isActive ? "active" : ""}" data-session-id="${escapeHtml(s.id)}" role="listitem">
            <div class="session-card-top">
              <div class="session-card-title">${escapeHtml(s.title)}</div>
              <button type="button" class="session-card-delete" data-delete-session="${escapeHtml(s.id)}" title="Delete session">✕</button>
            </div>
            <div class="session-card-meta">
              <span class="pill-mini pill-${escapeHtml(s.status)}">${escapeHtml(statusLabel)}</span>
              ${scorePart}
              <span>${s.draft_count || 0}v · ${s.message_count || 0} msgs</span>
              <span>${formatDateShort(s.updated_at)}</span>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderActiveSession() {
    const s = state.activeSession;
    if (!s) return;

    $("brief-view").hidden = true;
    $("session-view").hidden = false;
    $("pipeline-bar").hidden = false;
    $("workspace-actions").hidden = false;

    $("workspace-title").textContent = s.title;
    $("workspace-meta").textContent = `${s.blog_type} · ${s.audience} · ${s.provider}/${s.model}`;

    // Header actions
    const drafts = s.drafts || [];
    const activeDraft =
      drafts.find((d) => d.version === state.selectedVersion) || drafts[drafts.length - 1] || null;

    if (s.quality_score != null) {
      $("header-score-badge").hidden = false;
      $("header-score-value").textContent = `${s.quality_score}/100`;
    } else {
      $("header-score-badge").hidden = true;
    }

    const verSelect = $("version-select");
    if (drafts.length) {
      verSelect.hidden = false;
      verSelect.innerHTML = drafts
        .map((d) => `<option value="${d.version}" ${activeDraft && d.version === activeDraft.version ? "selected" : ""}>v${d.version} (${d.word_count}w)</option>`)
        .join("");
      $("btn-rescore").hidden = s.status === "running";
      $("export-dropdown").hidden = false;
    } else {
      verSelect.hidden = true;
      $("btn-rescore").hidden = true;
      $("export-dropdown").hidden = true;
    }

    // Error banner
    if (s.status === "error" && s.error_message) {
      $("session-error-banner").hidden = false;
      $("session-error-text").textContent = s.error_message;
    } else {
      $("session-error-banner").hidden = true;
    }

    renderPipelineSteps(s);
    renderOutlineGate(s);
    renderPreviewAndEditor(s, activeDraft);
    renderResearchAndSources(s);
    renderQualityAndSeo(s, activeDraft);
    renderTraceLog(s);
    renderChatPanel(s);
  }

  function renderPipelineSteps(s) {
    const completedStages = new Set(
      (s.agent_runs || []).filter((r) => r.status === "completed").map((r) => r.stage)
    );
    document.querySelectorAll("#pipeline-steps .pipeline-step").forEach((el) => {
      const stage = el.dataset.stage;
      el.classList.remove("done", "active", "awaiting");
      if (s.status === "awaiting_outline" && stage === "architect") {
        el.classList.add("awaiting");
      } else if (s.status === "running" && s.current_stage === stage) {
        el.classList.add("active");
      } else if (completedStages.has(stage)) {
        el.classList.add("done");
      }
    });
  }

  function renderOutlineGate(s) {
    const gate = $("outline-gate");
    if (s.status !== "awaiting_outline" || !s.outline) {
      gate.hidden = true;
      return;
    }
    gate.hidden = false;
    const outline = s.outline;
    const titles = outline.title_options?.length ? outline.title_options : [outline.selected_title || s.title];
    if (!titles.includes(state.selectedOutlineTitle)) {
      state.selectedOutlineTitle = outline.selected_title || titles[0];
    }

    $("outline-title-options").innerHTML =
      `<label style="font-size:12px;font-weight:700;color:var(--ink-secondary)">Choose Headline Direction:</label>` +
      titles
        .map(
          (t) => `
          <div class="title-option ${t === state.selectedOutlineTitle ? "selected" : ""}" data-outline-title="${escapeHtml(t)}">
            <span>${t === state.selectedOutlineTitle ? "●" : "○"}</span>
            <span>${escapeHtml(t)}</span>
          </div>`
        )
        .join("");

    $("outline-hook-box").innerHTML = `<strong>Opening Hook Strategy:</strong> ${escapeHtml(outline.hook_strategy || "")}`;

    $("outline-sections-list").innerHTML = (outline.sections || [])
      .map(
        (sec, i) => `
        <div class="outline-sec-card">
          <div class="outline-sec-head">
            <strong>${i + 1}. ${escapeHtml(sec.heading)}</strong>
            <span class="outline-sec-budget">~${sec.word_budget || 250} words</span>
          </div>
          <div class="muted-text">${escapeHtml(sec.goal || "")}</div>
          <ul>${(sec.key_points || []).map((pt) => `<li>${escapeHtml(pt)}</li>`).join("")}</ul>
        </div>`
      )
      .join("");
  }

  function renderPreviewAndEditor(s, draft) {
    const strip = $("draft-status-strip");
    const preview = $("article-preview");
    if (!draft) {
      strip.hidden = true;
      if (s.status === "running") {
        preview.innerHTML = `<div class="empty-state"><p><strong>Agent is running (${escapeHtml(s.current_stage || "starting")})...</strong><br/>Live progress updates are streaming into the pipeline tracker and interaction log.</p></div>`;
      } else if (s.status === "awaiting_outline") {
        preview.innerHTML = `<div class="empty-state"><p>Review and approve the outline above to generate your full article.</p></div>`;
      } else {
        preview.innerHTML = `<div class="empty-state"><p>No draft generated yet.</p></div>`;
      }
      $("markdown-editor").value = "";
      $("editor-title-input").value = s.title || "";
      $("editor-word-count").textContent = "0 words";
      return;
    }

    const readMin = draft.seo?.estimated_read_minutes || Math.max(2, Math.round(draft.word_count / 220));
    strip.hidden = false;
    strip.innerHTML = `
      <span><strong>Version v${draft.version}</strong> · ${draft.word_count} words · ~${readMin} min read</span>
      <span>${escapeHtml(draft.change_summary || "Saved draft")}</span>
    `;
    preview.innerHTML = renderMarkdown(draft.markdown_content);

    $("editor-title-input").value = draft.title;
    $("markdown-editor").value = draft.markdown_content;
    $("editor-word-count").textContent = `${draft.word_count} words`;
  }

  function renderResearchAndSources(s) {
    const el = $("research-panel-content");
    const research = s.research;
    if (!research || (!research.summary && !(research.sources || []).length)) {
      el.innerHTML = `<div class="empty-state"><p>Google Search queries, grounded web citations, and the ADK Research Agent brief will appear here once Stage 1 completes.</p></div>`;
      return;
    }

    const queries = research.search_queries || [];
    const sources = research.sources || [];
    el.innerHTML = `
      <div class="panel-card">
        <h3>Google Search Queries Executed (${queries.length})</h3>
        ${
          queries.length
            ? `<div class="tag-list">${queries.map((q) => `<span class="tag-pill">🔍 ${escapeHtml(q)}</span>`).join("")}</div>`
            : `<p class="muted-text" style="margin:0">No search queries recorded (enable Gemini provider for live Google Search grounding).</p>`
        }
      </div>

      <div class="panel-card">
        <h3>Grounded Web Sources &amp; Citations (${sources.length})</h3>
        ${
          sources.length
            ? `<div class="source-grid">${sources
                .map(
                  (src) => `
                  <a class="source-card" href="${escapeHtml(src.url)}" target="_blank" rel="noopener noreferrer">
                    <span class="source-card-title">${escapeHtml(src.title || src.url)}</span>
                    <span class="source-card-url">${escapeHtml(src.url)}</span>
                  </a>`
                )
                .join("")}</div>`
            : `<p class="muted-text" style="margin:0">No external web source URLs returned for this run.</p>`
        }
      </div>

      <div class="panel-card">
        <h3>ADK Web Research Brief</h3>
        <div class="research-brief-body">${renderMarkdown(research.summary || "")}</div>
      </div>
    `;
  }

  function renderQualityAndSeo(s, draft) {
    const el = $("quality-panel-content");
    if (!draft || (!draft.quality?.overall_score && !draft.seo?.meta_title)) {
      el.innerHTML = `<div class="empty-state"><p>Quality rubric and SEO/social kit will appear once Stages 4 &amp; 5 finish.</p></div>`;
      return;
    }

    const q = draft.quality || {};
    const dims = q.dimensions || {};
    const dimEntries = Object.entries(dims);
    const seo = draft.seo || {};
    const social = draft.social || {};

    const dimLabels = {
      hook_strength: "Hook & Opening Strength",
      depth_and_insight: "Depth & Original Insight",
      structure_and_scannability: "Structure & Scannability",
      clarity_and_conciseness: "Clarity & Conciseness",
      audience_and_tone_fit: "Audience & Tone Fit",
      seo_and_discoverability: "SEO & Discoverability",
    };

    el.innerHTML = `
      <div class="panel-card">
        <h3>Editorial Quality Rubric</h3>
        <div class="score-overview">
          <div class="score-big">
            <strong>${q.overall_score ?? s.quality_score ?? "—"}</strong>
            <span>/ 100</span>
          </div>
          <div>
            <strong>${(q.overall_score || 0) >= 88 ? "Publication Ready" : "Strong Draft — Refine to Elevate"}</strong>
            <p class="muted-text" style="margin:4px 0 0">Evaluated across 6 editorial dimensions. Use the Co-Editor chat or click Re-Score after manual edits.</p>
          </div>
        </div>
        <div class="dim-list">
          ${dimEntries
            .map(([key, info]) => {
              const sc = info?.score ?? 0;
              return `
                <div>
                  <div class="dim-row-head">
                    <span>${escapeHtml(dimLabels[key] || key)}</span>
                    <span>${sc}/100</span>
                  </div>
                  <div class="dim-bar-track"><div class="dim-bar-fill" style="width:${Math.min(100, sc)}%"></div></div>
                  <div class="dim-note">${escapeHtml(info?.note || "")}</div>
                </div>`;
            })
            .join("")}
        </div>
        ${
          q.strengths?.length
            ? `<div style="margin-top:16px"><strong>Strengths</strong><ul style="margin:6px 0 0 18px;font-size:13px">${q.strengths.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul></div>`
            : ""
        }
        ${
          q.revision_directives?.length
            ? `<div style="margin-top:12px"><strong>Editorial Suggestions</strong><ul style="margin:6px 0 0 18px;font-size:13px">${q.revision_directives.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul></div>`
            : ""
        }
      </div>

      <div class="panel-card">
        <h3>SEO Metadata &amp; Search Preview</h3>
        <div class="serp-preview">
          <div class="serp-url">yourblog.com/posts/${escapeHtml(seo.slug || "blog-post")}</div>
          <div class="serp-title">${escapeHtml(seo.meta_title || draft.title)}</div>
          <div class="serp-desc">${escapeHtml(seo.meta_description || "")}</div>
        </div>
        <div class="muted-text" style="margin-bottom:10px">
          Meta title: ${(seo.meta_title || "").length} chars · Meta description: ${(seo.meta_description || "").length} chars
        </div>
        <div class="tag-list">
          ${(seo.tags || []).map((t) => `<span class="tag-pill">#${escapeHtml(t)}</span>`).join("")}
        </div>
      </div>

      <div class="panel-card">
        <h3>Distribution &amp; Social Kit</h3>
        <div class="social-cards">
          ${renderSocialCard("LinkedIn Post", social.linkedin_post)}
          ${renderSocialCard("X / Twitter Thread Hook", social.x_thread_hook)}
          ${renderSocialCard("Newsletter TL;DR", social.newsletter_tldr)}
        </div>
      </div>
    `;
  }

  function renderSocialCard(title, text) {
    if (!text) return "";
    return `
      <div class="social-card">
        <div class="social-card-head">
          <strong>${escapeHtml(title)}</strong>
          <button type="button" class="btn btn-ghost btn-sm" data-copy-text="${escapeHtml(text)}">Copy</button>
        </div>
        <pre>${escapeHtml(text)}</pre>
      </div>
    `;
  }

  function renderTraceLog(s) {
    const el = $("trace-panel-content");
    const runs = s.agent_runs || [];
    const adkEvents = s.adk_events || [];
    if (!runs.length && !adkEvents.length) {
      el.innerHTML = `<div class="empty-state"><p>No Google ADK runs recorded yet for this session.</p></div>`;
      return;
    }
    const runsHtml = runs
      .map(
        (r) => `
        <div class="trace-card">
          <div class="trace-head">
            <span class="trace-stage">ADK · ${escapeHtml(r.stage)} ${r.model_tier ? `<span class="pill-mini pill-completed">${escapeHtml(r.model_tier)} tier</span>` : ""}</span>
            <span class="trace-metrics">
              ${escapeHtml(r.provider)}/${escapeHtml(r.model)} · ${r.duration_ms}ms · ${r.prompt_tokens} in / ${r.completion_tokens} out · ${formatTime(r.created_at)}
            </span>
          </div>
          <div class="trace-summary">${escapeHtml(r.input_summary)}</div>
          ${
            (r.tool_calls || []).length
              ? `<div class="tag-list" style="margin-bottom:6px">${r.tool_calls.map((t) => `<span class="tag-pill">🛠 ${escapeHtml(t)}</span>`).join("")}</div>`
              : ""
          }
          ${
            r.trace_id
              ? `<div class="muted-text" style="font-family:var(--font-mono);font-size:11px;margin-bottom:6px">OTEL trace_id: ${escapeHtml(r.trace_id)}</div>`
              : ""
          }
          ${
            (r.grounding?.search_queries || []).length
              ? `<div class="tag-list" style="margin-bottom:8px">${r.grounding.search_queries.map((q) => `<span class="tag-pill">🔍 ${escapeHtml(q)}</span>`).join("")}</div>`
              : ""
          }
          ${r.error_message ? `<div style="color:var(--danger);font-size:12px">${escapeHtml(r.error_message)}</div>` : ""}
          <details>
            <summary style="cursor:pointer;font-size:12px;color:var(--accent);font-weight:600">Inspect Stored Stage Artifact (JSON)</summary>
            <pre class="trace-json">${escapeHtml(JSON.stringify({ output: r.output, grounding: r.grounding }, null, 2))}</pre>
          </details>
        </div>`
      )
      .join("");

    const eventsHtml = adkEvents.length
      ? `
        <div class="trace-card">
          <div class="trace-head">
            <span class="trace-stage">Persisted Google ADK Runner Events (${adkEvents.length})</span>
            <span class="trace-metrics">SQLite · adk_events</span>
          </div>
          <details style="margin-top:8px">
            <summary style="cursor:pointer;font-size:12px;color:var(--accent);font-weight:600">Inspect Raw ADK Event Stream</summary>
            <pre class="trace-json">${escapeHtml(JSON.stringify(adkEvents, null, 2))}</pre>
          </details>
        </div>`
      : "";

    el.innerHTML = runsHtml + eventsHtml;
  }

  function renderChatPanel(s) {
    const box = $("chat-messages");
    const msgs = s.messages || [];
    $("chat-subtitle").textContent = `${msgs.length} saved interactions · Co-edit any draft`;
    const canChat = s.status !== "running" && (s.drafts || []).length > 0;
    $("chat-input").disabled = !canChat;
    $("btn-send-chat").disabled = !canChat;
    $("chat-quick-prompts").hidden = !canChat;
    $("chat-search-bar").hidden = !canChat;

    if (!msgs.length) {
      box.innerHTML = `<div class="chat-empty"><p>Interactions for this session will appear and persist here automatically.</p></div>`;
      return;
    }

    box.innerHTML = msgs
      .map((m) => {
        const label =
          m.role === "user"
            ? "You"
            : m.role === "system"
            ? "System"
            : m.agent_stage
            ? `Agent · ${m.agent_stage}`
            : "Blog Agent";
        return `
          <div class="chat-msg ${escapeHtml(m.role)}">
            <div class="chat-msg-head">
              <span class="chat-role-badge">${escapeHtml(label)}</span>
              <span>${formatTime(m.created_at)}</span>
            </div>
            <div class="chat-msg-body">${renderMarkdown(m.content)}</div>
          </div>
        `;
      })
      .join("");
    box.scrollTop = box.scrollHeight;
  }

  /* ----------------------------------------------------------------------
     Server-Sent Events (SSE) Live Streaming
     ---------------------------------------------------------------------- */
  function closeSessionSSE() {
    if (state.sessionEventSource) {
      state.sessionEventSource.close();
      state.sessionEventSource = null;
    }
  }

  function connectSessionSSE(sessionId) {
    closeSessionSSE();
    const es = new EventSource(`/api/sessions/${sessionId}/events`);
    state.sessionEventSource = es;

    const reload = async () => {
      if (!state.activeSession || state.activeSession.id !== sessionId) return;
      const data = await api(`/api/sessions/${sessionId}`);
      state.activeSession = data.session;
      const drafts = state.activeSession.drafts || [];
      if (drafts.length) {
        state.selectedVersion = drafts[drafts.length - 1].version;
      }
      renderActiveSession();
      refreshSessions();
    };

    es.addEventListener("stage_start", (ev) => {
      if (!state.activeSession || state.activeSession.id !== sessionId) return;
      const d = JSON.parse(ev.data);
      state.activeSession.status = "running";
      state.activeSession.current_stage = d.stage;
      renderPipelineSteps(state.activeSession);
      renderPreviewAndEditor(state.activeSession, state.activeSession.latest_draft);
    });

    es.addEventListener("stage_complete", reload);
    es.addEventListener("message", reload);
    es.addEventListener("draft_saved", reload);
    es.addEventListener("awaiting_outline", () => {
      reload();
      toast("Outline ready for your review!");
    });
    es.addEventListener("completed", () => {
      reload();
      toast("Blog post generated, audited, and packaged!");
    });
    es.addEventListener("error", (ev) => {
      if (ev.data) {
        reload();
        try {
          const d = JSON.parse(ev.data);
          toast(d.error || "Pipeline error", "error");
        } catch {}
      }
    });
  }

  function connectGlobalSSE() {
    if (state.globalEventSource) state.globalEventSource.close();
    const es = new EventSource("/api/events");
    state.globalEventSource = es;
    es.addEventListener("batch_update", () => {
      refreshSessions();
      if (!$("modal-batch").hidden) loadBatches();
    });
  }

  /* ----------------------------------------------------------------------
     Modals: Settings, Batch Queue, Voice Profiles
     ---------------------------------------------------------------------- */
  function openSettingsModal() {
    const cfg = effectiveProviderConfig();
    $("setting-provider").value = cfg.provider;
    $("setting-gemini-model").value = state.settings.geminiModel || state.health?.gemini_model || "gemini-2.5-flash";
    $("setting-gemini-key").value = state.settings.geminiKey || "";
    $("setting-openai-url").value = state.settings.openaiBaseUrl || state.health?.openai_base_url || "https://api.openai.com/v1";
    $("setting-openai-model").value = state.settings.openaiModel || state.health?.openai_model || "gpt-4o-mini";
    $("setting-openai-key").value = state.settings.openaiKey || "";

    $("server-gemini-hint").textContent = state.health?.has_gemini_key
      ? "Server .env already has GEMINI_API_KEY configured (leave blank to use server key)."
      : "Get a free API key at aistudio.google.com/apikey.";
    $("server-openai-hint").textContent = state.health?.has_openai_key
      ? "Server .env already has OPENAI_API_KEY configured."
      : "Works with OpenAI, OpenRouter, Ollama, or any OpenAI-compatible endpoint.";

    toggleProviderFields();
    $("modal-settings").hidden = false;
  }

  function toggleProviderFields() {
    const p = $("setting-provider").value;
    $("gemini-fields").hidden = p !== "gemini";
    $("openai-fields").hidden = p !== "openai";
  }

  async function loadBatches() {
    const data = await api("/api/batches");
    state.batches = data.batches || [];
    const el = $("batch-list");
    if (!state.batches.length) {
      el.innerHTML = `<div class="muted-text">No batch runs yet.</div>`;
      return;
    }
    el.innerHTML = state.batches
      .map((b) => {
        const pct = b.total_items ? Math.round(((b.completed_items + b.failed_items) / b.total_items) * 100) : 0;
        return `
          <div class="batch-card">
            <div class="batch-card-head">
              <strong>${escapeHtml(b.name)}</strong>
              <span class="pill-mini pill-${escapeHtml(b.status)}">${escapeHtml(b.status)} · ${b.completed_items}/${b.total_items}</span>
            </div>
            <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
          </div>`;
      })
      .join("");
  }

  async function loadVoiceProfilesModal() {
    const data = await api("/api/voice-profiles");
    state.voiceProfiles = data.voice_profiles || [];
    renderVoiceSelects();
    $("voice-list").innerHTML = state.voiceProfiles
      .map(
        (v) => `
        <div class="voice-card">
          <div class="voice-card-head">
            <div>
              <strong>${escapeHtml(v.name)}</strong>
              ${v.is_default ? `<span class="pill-mini pill-completed">Default</span>` : ""}
              <div class="muted-text">${escapeHtml(v.description)}</div>
            </div>
            ${
              !v.is_default
                ? `<button type="button" class="btn btn-ghost btn-sm" data-delete-voice="${escapeHtml(v.id)}">Delete</button>`
                : ""
            }
          </div>
          <p class="voice-guidelines">${escapeHtml(v.guidelines)}</p>
        </div>`
      )
      .join("");
  }

  /* ----------------------------------------------------------------------
     Event Bindings
     ---------------------------------------------------------------------- */
  function bindEvents() {
    $("btn-new-blog").addEventListener("click", showNewBriefView);
    $("btn-toggle-sidebar").addEventListener("click", () => $("sidebar").classList.toggle("open"));
    $("btn-toggle-chat").addEventListener("click", () => $("chat-panel").classList.toggle("open"));
    $("btn-close-chat").addEventListener("click", () => $("chat-panel").classList.remove("open"));

    // Search sessions
    let searchTimer = null;
    $("session-search").addEventListener("input", () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(refreshSessions, 180);
    });

    // Session list click / delete
    $("session-list").addEventListener("click", async (ev) => {
      const delBtn = ev.target.closest("[data-delete-session]");
      if (delBtn) {
        ev.stopPropagation();
        const sid = delBtn.dataset.deleteSession;
        if (!confirm("Delete this blog session and all stored interactions?")) return;
        try {
          await api(`/api/sessions/${sid}`, { method: "DELETE" });
          if (state.activeSession?.id === sid) showNewBriefView();
          await refreshSessions();
          toast("Session deleted.");
        } catch (err) {
          toast(err.message, "error");
        }
        return;
      }
      const card = ev.target.closest("[data-session-id]");
      if (card) openSession(card.dataset.sessionId);
    });

    // Sample brief chips
    document.querySelectorAll("[data-sample]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = SAMPLES[btn.dataset.sample];
        if (!s) return;
        $("brief-topic").value = s.topic;
        $("brief-audience").value = s.audience;
        $("brief-type").value = s.blog_type;
        $("brief-voice").value = s.voice_profile_id;
        $("brief-words").value = s.target_words;
        $("brief-keywords").value = s.keywords;
        $("brief-notes").value = s.notes;
      });
    });

    // Create & launch blog pipeline
    $("brief-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const btn = $("btn-generate-blog");
      btn.disabled = true;
      btn.textContent = "Launching Agent...";
      try {
        const payload = {
          topic: $("brief-topic").value.trim(),
          audience: $("brief-audience").value.trim(),
          blog_type: $("brief-type").value,
          voice_profile_id: $("brief-voice").value,
          target_words: Number($("brief-words").value) || 1200,
          keywords: $("brief-keywords").value.trim(),
          notes: $("brief-notes").value.trim(),
          pause_for_outline: $("brief-pause-outline").checked,
          auto_start: true,
        };
        const res = await api("/api/sessions", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        await refreshSessions();
        await openSession(res.session.id);
      } catch (err) {
        toast(err.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Generate Blog Post";
      }
    });

    // Retry pipeline on error
    $("btn-retry-pipeline").addEventListener("click", async () => {
      if (!state.activeSession) return;
      try {
        await api(`/api/sessions/${state.activeSession.id}/generate`, { method: "POST", body: "{}" });
        await openSession(state.activeSession.id);
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // Outline title selection & approval
    $("outline-title-options").addEventListener("click", (ev) => {
      const opt = ev.target.closest("[data-outline-title]");
      if (!opt || !state.activeSession) return;
      state.selectedOutlineTitle = opt.dataset.outlineTitle;
      renderOutlineGate(state.activeSession);
    });

    $("btn-approve-outline").addEventListener("click", async () => {
      if (!state.activeSession) return;
      const btn = $("btn-approve-outline");
      btn.disabled = true;
      try {
        const outline = { ...(state.activeSession.outline || {}), selected_title: state.selectedOutlineTitle };
        const feedback = $("outline-feedback-input").value.trim();
        await api(`/api/sessions/${state.activeSession.id}/approve-outline`, {
          method: "POST",
          body: JSON.stringify({ outline, feedback }),
        });
        $("outline-feedback-input").value = "";
        await openSession(state.activeSession.id);
      } catch (err) {
        toast(err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });

    // Tabs
    $("canvas-tabs").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".tab-btn");
      if (!btn) return;
      const tab = btn.dataset.tab;
      state.activeTab = tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const active = b.dataset.tab === tab;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      ["preview", "editor", "research", "quality", "trace"].forEach((t) => {
        $(`panel-${t}`).hidden = t !== tab;
      });
    });

    // Version switcher
    $("version-select").addEventListener("change", () => {
      state.selectedVersion = Number($("version-select").value);
      renderActiveSession();
    });

    // Live word count in Markdown editor
    $("markdown-editor").addEventListener("input", () => {
      const words = $("markdown-editor").value.trim().split(/\s+/).filter(Boolean).length;
      $("editor-word-count").textContent = `${words} words`;
    });

    // Save manual Markdown revision
    $("btn-save-manual-draft").addEventListener("click", async () => {
      if (!state.activeSession) return;
      try {
        const res = await api(`/api/sessions/${state.activeSession.id}/drafts`, {
          method: "POST",
          body: JSON.stringify({
            title: $("editor-title-input").value.trim(),
            markdown_content: $("markdown-editor").value,
            change_summary: "Manual editorial edit",
          }),
        });
        state.selectedVersion = res.draft.version;
        await openSession(state.activeSession.id, { keepVersion: true });
        await refreshSessions();
        toast(`Saved manual revision v${res.draft.version}.`);
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // Re-score quality
    $("btn-rescore").addEventListener("click", async () => {
      if (!state.activeSession) return;
      const btn = $("btn-rescore");
      btn.disabled = true;
      btn.textContent = "Scoring...";
      try {
        const res = await api(`/api/sessions/${state.activeSession.id}/audit`, { method: "POST", body: "{}" });
        state.selectedVersion = res.draft.version;
        await openSession(state.activeSession.id, { keepVersion: true });
        await refreshSessions();
        toast(`Quality re-audit complete: ${res.critique.overall_score}/100`);
      } catch (err) {
        toast(err.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Re-Score";
      }
    });

    // Export dropdown
    $("btn-export-menu").addEventListener("click", (ev) => {
      ev.stopPropagation();
      const menu = $("export-menu");
      menu.hidden = !menu.hidden;
    });
    document.addEventListener("click", () => { $("export-menu").hidden = true; });

    $("export-menu").addEventListener("click", async (ev) => {
      const item = ev.target.closest("[data-export]");
      if (!item || !state.activeSession) return;
      const kind = item.dataset.export;
      const sid = state.activeSession.id;
      const ver = state.selectedVersion ? `&version=${state.selectedVersion}` : "";
      if (kind === "copy") {
        const drafts = state.activeSession.drafts || [];
        const d = drafts.find((x) => x.version === state.selectedVersion) || drafts[drafts.length - 1];
        if (d) {
          await navigator.clipboard.writeText(d.markdown_content);
          toast("Markdown copied to clipboard.");
        }
        return;
      }
      window.location.href = `/api/sessions/${sid}/export?format=${kind}${ver}`;
    });

    // Copy social kit buttons
    $("quality-panel-content").addEventListener("click", async (ev) => {
      const btn = ev.target.closest("[data-copy-text]");
      if (!btn) return;
      await navigator.clipboard.writeText(btn.dataset.copyText);
      toast("Copied snippet to clipboard.");
    });

    // Interactive Co-Editor Chat (with optional Google Search grounding)
    async function sendChatMessage(text, overrideSearch = null) {
      if (!state.activeSession || !text.trim()) return;
      const input = $("chat-input");
      const btn = $("btn-send-chat");
      const useSearch = overrideSearch !== null ? overrideSearch : $("chat-use-search").checked;
      input.disabled = true;
      btn.disabled = true;
      btn.textContent = useSearch ? "Searching..." : "...";
      try {
        const res = await api(`/api/sessions/${state.activeSession.id}/chat`, {
          method: "POST",
          body: JSON.stringify({ message: text.trim(), use_search: useSearch }),
        });
        input.value = "";
        $("chat-use-search").checked = false;
        if (res.draft) {
          state.selectedVersion = res.draft.version;
          toast(
            res.used_google_search
              ? `Google Search grounded draft updated to v${res.draft.version}`
              : `Draft updated to v${res.draft.version}`
          );
        }
        await openSession(state.activeSession.id, { keepVersion: Boolean(res.draft) });
        await refreshSessions();
      } catch (err) {
        toast(err.message, "error");
      } finally {
        btn.textContent = "Send";
        renderChatPanel(state.activeSession);
      }
    }

    $("chat-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      sendChatMessage($("chat-input").value);
    });

    $("chat-input").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        sendChatMessage($("chat-input").value);
      }
    });

    $("chat-quick-prompts").addEventListener("click", (ev) => {
      const chip = ev.target.closest("[data-prompt]");
      if (!chip) return;
      sendChatMessage(chip.dataset.prompt, chip.dataset.useSearch === "true");
    });

    // Settings modal
    $("btn-open-settings").addEventListener("click", openSettingsModal);
    $("setting-provider").addEventListener("change", toggleProviderFields);
    $("settings-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      saveSettings({
        provider: $("setting-provider").value,
        geminiModel: $("setting-gemini-model").value,
        geminiKey: $("setting-gemini-key").value.trim(),
        openaiBaseUrl: $("setting-openai-url").value.trim(),
        openaiModel: $("setting-openai-model").value.trim(),
        openaiKey: $("setting-openai-key").value.trim(),
      });
      $("modal-settings").hidden = true;
      toast("Model settings saved locally.");
    });

    // Batch modal
    $("btn-open-batch").addEventListener("click", async () => {
      $("modal-batch").hidden = false;
      await loadBatches();
    });
    $("batch-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const btn = $("btn-launch-batch");
      btn.disabled = true;
      try {
        const topics = $("batch-topics").value.split("\n").map((t) => t.trim()).filter(Boolean);
        await api("/api/batches", {
          method: "POST",
          body: JSON.stringify({
            name: $("batch-name").value.trim() || `Batch (${topics.length} posts)`,
            topics,
            audience: $("batch-audience").value.trim(),
            voice_profile_id: $("batch-voice").value,
            target_words: Number($("batch-words").value) || 1000,
          }),
        });
        $("batch-topics").value = "";
        await loadBatches();
        await refreshSessions();
        toast(`Queued ${topics.length} blog posts for automated production!`);
      } catch (err) {
        toast(err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });

    // Voice profiles modal
    $("btn-open-voices").addEventListener("click", async () => {
      $("modal-voices").hidden = false;
      await loadVoiceProfilesModal();
    });
    $("voice-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        await api("/api/voice-profiles", {
          method: "POST",
          body: JSON.stringify({
            name: $("voice-name").value.trim(),
            description: $("voice-desc").value.trim(),
            guidelines: $("voice-guidelines").value.trim(),
          }),
        });
        $("voice-name").value = "";
        $("voice-desc").value = "";
        $("voice-guidelines").value = "";
        await loadVoiceProfilesModal();
        toast("Custom voice profile saved.");
      } catch (err) {
        toast(err.message, "error");
      }
    });
    $("voice-list").addEventListener("click", async (ev) => {
      const del = ev.target.closest("[data-delete-voice]");
      if (!del) return;
      try {
        await api(`/api/voice-profiles/${del.dataset.deleteVoice}`, { method: "DELETE" });
        await loadVoiceProfilesModal();
        toast("Voice profile deleted.");
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // Close modals
    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $(btn.dataset.closeModal).hidden = true;
      });
    });
    document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
      backdrop.addEventListener("click", (ev) => {
        if (ev.target === backdrop) backdrop.hidden = true;
      });
    });
  }

  init();
})();
