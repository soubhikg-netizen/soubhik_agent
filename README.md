# BlogCraft — Automated Blog Writer Agent (`soubhik_agent`)

An end-to-end **Automated Blog Writer Agent** built with the **Google Agent Development Kit (ADK)** and Google ADK's built-in **`google_search`** tool, paired with an interactive Editorial Studio web frontend and persistent SQLite interaction storage.

## Google ADK Multi-Agent Architecture

BlogCraft orchestrates specialized `google.adk.agents.LlmAgent` stages inside composable `google.adk.Workflow` graphs executed by `google.adk.Runner`:

1. **Stage 1 — `research_agent` (`tools=[google_search]`)**: Uses ADK's built-in `google_search` grounding tool to search the live web for recent trends, benchmarks, statistics, and authoritative sources. Captures `Event.grounding_metadata` (search queries + clickable source URLs) into SQLite.
2. **Stage 2 — `strategist_agent`**: Synthesizes the blog brief and `{research_brief}` into a differentiated thesis, audience pain points, and SEO strategy.
3. **Stage 3 — `architect_agent`**: Designs 3 headline candidates, opening hook strategy, and section-by-section word budgets. Supports an optional **Human-in-the-Loop Outline Checkpoint** to steer structure before drafting.
4. **Stage 4 — `writer_agent`**: Drafts a structured, scannable Markdown post grounded in live web research and your selected **Voice Profile**.
5. **Stage 5 — `critic_agent`**: Audits the draft across 6 editorial dimensions (*Hook*, *Depth*, *Structure*, *Clarity*, *Audience/Tone Fit*, *SEO*) and issues concrete revision directives.
6. **Stage 6 — `editor_agent`**: Applies every critic directive automatically to produce a polished revision plus SEO meta preview and copy-ready **LinkedIn**, **X/Twitter**, and **Newsletter TL;DR** snippets.

### Conditionally Routed Co-Editor Workflow (`build_chat_refinement_workflow`)
- Interactive follow-up chat uses an ADK `Workflow` with conditional routing:
  - When you toggle **Force Google Search** (or ask for fresh stats, benchmarks, trends, or citations), ADK routes through `chat_search_agent` (`tools=[google_search]`) → `chat_editor_agent`, capturing new citations into SQLite and weaving them into a new draft revision.
  - Otherwise, it routes directly to `chat_editor_agent` for fast stylistic/structural edits.

## Persistent Interaction Storage (SQLite)

Every interaction is durably stored in `data/blog_agent.db`:
- `sessions`: Briefs, grounded research briefs + search queries + web source citations (`research_json`), strategies, outlines, and quality scores.
- `messages`: Complete user & agent conversation history per blog session.
- `agent_runs`: Per-stage execution audit log (provider, model, tokens, latency, structured outputs, and grounding metadata).
- `adk_events`: Persisted raw Google ADK `Runner` event stream (`node_path`, `author`, `invocation_id`, `grounding`, `usage`).
- `drafts`: Full versioned revision history (`v1`, `v2`, `v3`, ...) including manual edits.
- `voice_profiles` & `batch_jobs`: Custom author voices and batch content-calendar production runs.

## Quick Start

```bash
git clone https://github.com/soubhikg-netizen/soubhik_agent.git
cd soubhik_agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure your Google AI Studio or Vertex AI credentials (optional — Demo Studio works offline too)
cp .env.example .env
```

### Option 1: Launch the Full Interactive Editorial Studio (Recommended)

```bash
python3 run.py
```

Open `http://localhost:8090` in your browser. Click **Settings** (bottom-left) to enter your `GOOGLE_API_KEY` for live Gemini + `google_search` grounding (or test immediately in **ADK Demo Studio** mode).

### Option 2: Run Directly with Google ADK CLI (`adk web` / `adk run`)

Because `blog_agent/agent.py` exports a canonical `root_agent` (`Workflow`), you can also use standard Google ADK developer tooling directly:

```bash
# Google ADK Dev Web UI
adk web .

# Interactive CLI session
adk run blog_agent
```

## Project Layout

```
soubhik_agent/
├── run.py                    # Editorial Studio server entrypoint (--host, --port, --db)
├── blog_agent/
│   ├── __init__.py           # Exports `agent` for `adk web` / `adk run` discovery
│   ├── agent.py              # Google ADK LlmAgents (with google_search), Workflow graphs, and `root_agent`
│   ├── config.py             # Environment & .env loader (GOOGLE_API_KEY / GEMINI_API_KEY / Vertex AI)
│   ├── prompts.py            # ADK state-templated instructions & editorial craft rules
│   ├── llm.py                # ADK model builders: native Gemini, OpenAI BaseLlm, and DemoStudioAdkLlm
│   ├── pipeline.py           # Google ADK Runner execution, SSE EventBus, grounding capture, batch & exports
│   ├── storage.py            # SQLite store for sessions, ADK events, search sources, runs, drafts & voices
│   └── server.py             # ThreadingHTTPServer REST API + SSE live streaming + static frontend
├── static/
│   ├── index.html            # 3-column Editorial Studio UI (6-stage ADK tracker + Research & Sources tab)
│   ├── styles.css            # Warm editorial design system
│   └── app.js                # Live SSE updates, Markdown preview/editor, citations, rubric charts & chat
└── tests/
    ├── test_adk_agents.py    # Google ADK Workflow, google_search tool & conditional routing tests
    ├── test_storage.py       # SQLite persistence & ADK event store tests
    ├── test_pipeline.py      # 6-stage ADK Runner pipeline, outline gate, search chat & export tests
    └── test_api.py           # End-to-end HTTP API integration tests
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
