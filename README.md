# BlogCraft — Automated Blog Writer Agent (`soubhik_agent`)

An end-to-end **Automated Blog Writer Agent** with an interactive web studio and persistent SQLite interaction storage—built to scale both **blog production velocity** and **editorial quality**.

## Key Capabilities

- **5-Stage Autonomous Editorial Pipeline**
  1. **Editorial Strategist**: Converts a rough topic brief into a differentiated thesis, reader pain points, primary/secondary SEO keywords, and core takeaways.
  2. **Outline Architect**: Generates 3 headline options, an opening hook strategy, and section-by-section word budgets. Supports an optional **Human-in-the-Loop Outline Checkpoint** so you can steer the structure before full drafting.
  3. **Long-Form Writer**: Drafts a structured, scannable Markdown post following your selected **Author Voice Profile** and strict anti-cliché craft rules.
  4. **Editorial Quality Critic**: Scores the draft (0–100) across 6 explicit dimensions (*Hook Strength*, *Depth & Insight*, *Structure & Scannability*, *Clarity & Conciseness*, *Audience & Tone Fit*, *SEO & Discoverability*) and issues concrete revision directives.
  5. **Managing Editor & Distribution Packager**: Applies every critic directive automatically to produce a polished revision plus an SEO meta preview and ready-to-post **LinkedIn**, **X/Twitter**, and **Newsletter TL;DR** snippets.
- **Persistent Interaction & Revision Storage (SQLite)**
  - Every session, user prompt, agent stage message, execution trace (latency, provider, model, token counts, structured JSON output), draft revision (`v1`, `v2`, `v3`, ...), custom voice profile, and batch run is persisted locally in `data/blog_agent.db`.
- **Interactive Co-Editing & Version History**
  - Chat interactively with the agent on any saved blog post (*"Sharpen the hook"*, *"Add real-world metrics"*, *"Shorten by 15%"*) to create tracked revisions, or hand-edit Markdown directly and run **Re-Score** anytime.
- **Batch Production Queue (Scale Mode)**
  - Queue multiple blog topics at once with shared audience, voice profile, and length settings to generate a full content calendar sequentially with live progress tracking.
- **Flexible LLM Providers + Zero-Dependency Runtime**
  - Runs on Python 3.10+ standard library with **zero mandatory third-party packages**.
  - Works with **Google Gemini API** (`gemini-2.5-flash` / `gemini-2.5-pro`), any **OpenAI-compatible API**, or **Demo Studio Mode** (built-in offline engine for immediate testing without an API key).
- **One-Click Exports**
  - Export any revision as frontmatter-ready **Markdown (`.md`)**, standalone **HTML (`.html`)**, or a complete **JSON interaction archive (`.json`)**.

## Quick Start

```bash
git clone https://github.com/soubhikg-netizen/soubhik_agent.git
cd soubhik_agent

# Optional: configure your Gemini or OpenAI API key in .env
cp .env.example .env

# Launch the interactive Editorial Studio (zero pip installs required!)
python3 run.py
```

Open `http://localhost:8090` in your browser.

You can also configure your **Google Gemini API key** or **OpenAI-compatible key** directly in the UI via **Settings** (bottom-left sidebar). Keys entered in the UI are stored strictly in browser `localStorage` and never written to Git.

## Architecture

```
soubhik_agent/
├── run.py                    # CLI server entrypoint (--host, --port, --db)
├── blog_agent/
│   ├── config.py             # Environment & .env loader
│   ├── storage.py            # Thread-safe SQLite persistence (sessions, messages, runs, drafts, voice profiles, batches)
│   ├── prompts.py            # Structured prompts & editorial craft rules for all 5 stages + chat refiner
│   ├── llm.py                # Gemini REST API, OpenAI-compatible REST API, and Demo Studio Engine
│   ├── pipeline.py           # 5-stage orchestration, SSE EventBus, outline gate, chat co-editor, batch runner & exports
│   └── server.py             # ThreadingHTTPServer REST API + Server-Sent Events (SSE) + static frontend
├── static/
│   ├── index.html            # 3-column Editorial Studio workspace
│   ├── styles.css            # Warm editorial design system
│   └── app.js                # Live SSE streaming, Markdown preview/editor, rubric charts, chat & batch UI
└── tests/
    ├── test_storage.py       # SQLite schema & persistence tests
    ├── test_pipeline.py      # Pipeline, outline checkpoint, chat refinement & export tests
    └── test_api.py           # End-to-end HTTP API integration tests
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
