# BlogCraft — Automated Blog Writer Agent (`soubhik_agent`)

A production-grade **Automated Blog Writer Agent** built on **Google Agent Development Kit (ADK)** with built-in **`google_search`** grounding, custom ADK tools with guided error handling, strict **Pydantic v2 `output_schema`** enforcement, **strategic tiered model routing**, **OpenTelemetry distributed tracing**, **structured PII-redacted JSON logging**, **Google Cloud Secret Manager** integration, **Terraform IaC**, a **Golden Dataset Evaluation Suite**, and an interactive Editorial Studio web UI backed by SQLite.

## Architecture Highlights

### 1. Google ADK Multi-Agent Workflow + Strategic Tiered Model Routing
BlogCraft orchestrates specialized `LlmAgent` stages inside composable `google.adk.Workflow` graphs executed via `google.adk.Runner`, routing each agent to the optimal model tier based on task complexity (`blog_agent/llm.py`, `blog_agent/agent.py`):

| Stage | ADK Agent | Model Tier | Default Gemini Model | Tools / Schema Contract |
| :--- | :--- | :--- | :--- | :--- |
| **1. Web Research** | `research_agent` | `fast` | `gemini-2.5-flash` | Built-in `google_search` grounding tool |
| **2. Editorial Strategy** | `strategist_agent` | `fast` | `gemini-2.5-flash` | Strict `EditorialStrategyOutput` (`output_schema`) |
| **3. Outline Architect** | `architect_agent` | `fast` *(escalates to `reasoning` for Deep-Dives / ≥1800 words)* | `gemini-2.5-flash` / `gemini-2.5-pro` | Strict `BlogOutlineOutput` (`output_schema`) + optional HITL approval gate |
| **4. Long-Form Writer** | `writer_agent` | `reasoning` | `gemini-2.5-pro` | Custom tools: `get_voice_profile_guidelines`, `search_past_blog_sessions`, `analyze_blog_draft_metrics`, `save_editorial_artifact` |
| **5. Quality Critic** | `critic_agent` | `reasoning` | `gemini-2.5-pro` | Strict `QualityCritiqueOutput` (`output_schema`) |
| **6. Managing Editor & SEO** | `editor_agent` + `verify_seo_compliance_node` | `reasoning` | `gemini-2.5-pro` | Strict `PolishedBlogBundleOutput` (`output_schema`) + `check_seo_metadata_compliance` |
| **Interactive Co-Editor** | `blog_chat_refinement_workflow` | `fast` | `gemini-2.5-flash` | Conditional routing: `chat_search_agent` (`google_search`) → `chat_editor_agent` (`ChatRefinementOutput`) |

### 2. Custom Tool Design & Guided Error Handling (`blog_agent/tools.py`, `blog_agent/schemas.py`)
Every custom tool provides rich Google-style docstrings (`Args` / `Returns`), strict type annotations, and structured recoverable errors (`{"status": "error", "error_code": "...", "message": "...", "recovery_hint": "..."}`) so agents self-correct deterministically:
- `get_voice_profile_guidelines`: Loads author voice guidelines from SQLite/defaults and lists `available_profiles` on lookup misses.
- `analyze_blog_draft_metrics`: Deterministic word count, reading time, heading hierarchy, keyword placement, readability, and cliché detection.
- `check_seo_metadata_compliance`: Validates SERP title/description lengths, kebab-case slugs, and keyword coverage.
- `search_past_blog_sessions`: Queries SQLite history to prevent topic cannibalization and surface internal links.
- `save_editorial_artifact`: Validates Markdown H1/length requirements and scrubs PII before staging.

### 3. Observability, Distributed Tracing & PII Redaction (`blog_agent/observability.py`)
- **Structured JSON Logging**: All runtime, server, agent, and tool logs emit single-line JSON correlated with active OpenTelemetry `trace_id` and `span_id` (zero raw `print` statements).
- **OpenTelemetry Distributed Tracing**: Real `TracerProvider` emitting spans across HTTP endpoints (`http.*`), pipeline runs (`blog.pipeline.run`), each ADK stage (`adk.stage.*`), custom tools (`adk.tool.*`), and Secret Manager lookups, with OTLP HTTP export support (`OTEL_EXPORTER_OTLP_ENDPOINT`) and live inspection via `GET /api/telemetry/spans`.
- **Automatic PII & Secret Redaction**: Scrubs emails, phone numbers, SSNs, card numbers, API keys, and GitHub/OAuth tokens across logs, OpenTelemetry span attributes, and persisted trace artifacts.

### 4. Secret Manager, Terraform IaC, Golden Evals & CI/CD
- **Secret Manager Injection (`blog_agent/secrets.py`)**: Resolves `GOOGLE_API_KEY` / `OPENAI_API_KEY` via Google Cloud Secret Manager (SDK or ADC-authenticated REST API), mounted secret files (`*_FILE`), or local dev environment fallback without ever logging secret values.
- **Terraform IaC (`infra/terraform/`) + `Dockerfile`**: Provisions Artifact Registry, least-privilege runtime Service Account, Google Cloud Secret Manager secrets with scoped IAM bindings, and Cloud Run v2 with `secret_key_ref` injection and `/api/health` probes.
- **Golden Dataset Evaluation Suite (`evals/`)**: Runs 5 end-to-end golden scenarios verifying Pydantic schemas, 6-dimension quality scores, Google Search citations, custom tools, strategic model routing, HITL checkpoints, and PII redaction.
- **CI/CD Pipelines (`cloudbuild.yaml` & `ci/github-actions-ci-cd.yml`)**: Native Google Cloud Build CI/CD pipeline (`cloudbuild.yaml`) plus a GitHub Actions workflow template (`ci/github-actions-ci-cd.yml`, ready to copy to `.github/workflows/ci-cd.yml`) running unit/integration tests, the strict golden dataset evaluation gate, `terraform fmt`/`validate`, container build, and Cloud Run deployment with Secret Manager bindings.

## Quick Start

```bash
git clone https://github.com/soubhikg-netizen/soubhik_agent.git
cd soubhik_agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: configure Secret Manager or local dev credentials
cp .env.example .env

# Launch the Editorial Studio web interface
python3 run.py
```

Open `http://localhost:8090` in your browser, or run directly via the Google ADK CLI:

```bash
adk web .
# or
adk run blog_agent
```

## Running Tests & Golden Dataset Evaluations

```bash
# Full unit & integration test suite
python3 -m unittest discover -s tests -v

# Golden dataset evaluation harness (CI quality gate)
python3 evals/run_eval.py --strict --output eval_report.json
```

## Deploying to Google Cloud Run (Terraform)

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# Populate project_id and container_image in terraform.tfvars
terraform init
terraform plan
terraform apply
```

Add your API key version out-of-band into Google Cloud Secret Manager (never into Terraform state or Git):

```bash
printf '%s' "$GOOGLE_API_KEY" | gcloud secrets versions add soubhik-blog-agent-google-api-key --data-file=-
```
