"""Google ADK model adapters, Strategic Tiered ModelRouter, and grounding extraction utilities."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import re
from typing import Any, AsyncGenerator, Literal
import urllib.error
import urllib.request

from google.adk.models.base_llm import BaseLlm
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from blog_agent.schemas import ModelRoutingPolicy


class LLMError(RuntimeError):
    """Raised when an LLM configuration or API request fails."""


@dataclass(frozen=True)
class RoutedModelBundle:
    """Resolved pair of ADK BaseLlm instances for strategic fast vs. reasoning routing."""

    provider: str
    fast_model: BaseLlm
    reasoning_model: BaseLlm
    supports_google_search: bool
    policy: ModelRoutingPolicy

    def model_for_stage(
        self,
        agent_name: str,
        *,
        target_words: int = 1200,
        blog_type: str = "",
    ) -> tuple[BaseLlm, Literal["fast", "reasoning"]]:
        """Select the optimal model tier for a specialized ADK agent based on task complexity."""
        tier = self.policy.stage_tiers.get(agent_name, "fast")
        # Dynamic complexity escalation for deep or long-form architectural outlines
        if agent_name == "architect_agent" and (
            target_words >= self.policy.escalate_long_form_threshold
            or "deep-dive" in (blog_type or "").lower()
        ):
            tier = "reasoning"
        selected = self.reasoning_model if tier == "reasoning" else self.fast_model
        return selected, tier

    def routing_summary(self, *, target_words: int = 1200, blog_type: str = "") -> dict[str, dict[str, str]]:
        summary: dict[str, dict[str, str]] = {}
        for stage_name in self.policy.stage_tiers:
            model_obj, tier = self.model_for_stage(
                stage_name, target_words=target_words, blog_type=blog_type
            )
            summary[stage_name] = {"tier": tier, "model": model_obj.model}
        return summary


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Robustly extract a JSON object (or ADK-stringified dict) from a model response."""
    if isinstance(raw_text, dict):
        return raw_text
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            import ast

            try:
                lit = ast.literal_eval(candidate)
                if isinstance(lit, dict):
                    return lit
            except (ValueError, SyntaxError) as exc:
                raise LLMError(f"Model returned invalid JSON: {exc}") from exc

    raise LLMError("Model response did not contain a valid JSON object.")


def extract_grounding_metadata(grounding_metadata: Any) -> dict[str, Any]:
    """Extract Google Search queries and clickable web sources from ADK Event.grounding_metadata."""
    if not grounding_metadata:
        return {"search_queries": [], "sources": []}

    queries = [
        str(q).strip()
        for q in (getattr(grounding_metadata, "web_search_queries", None) or [])
        if str(q).strip()
    ]
    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for chunk in getattr(grounding_metadata, "grounding_chunks", None) or []:
        web = getattr(chunk, "web", None)
        if not web:
            continue
        url = (getattr(web, "uri", None) or "").strip()
        title = (getattr(web, "title", None) or url).strip()
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append({"title": title, "url": url})
    return {"search_queries": queries, "sources": sources}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:64] or "blog-post"


def _extract_field(prompt: str, label: str, default: str = "") -> str:
    pattern = rf"^-\s*{re.escape(label)}:\s*(.+)$"
    match = re.search(pattern, prompt, flags=re.MULTILINE)
    if match:
        return match.group(1).strip()
    pattern2 = rf"^{re.escape(label)}:\s*(.+)$"
    match2 = re.search(pattern2, prompt, flags=re.MULTILINE)
    if match2:
        return match2.group(1).strip()
    return default


def _extract_between(text: str, start_marker: str, end_marker: str | None = None) -> str:
    idx = text.find(start_marker)
    if idx == -1:
        return ""
    body = text[idx + len(start_marker) :]
    if end_marker:
        end_idx = body.find(end_marker)
        if end_idx != -1:
            body = body[:end_idx]
    return body.strip()


def _extract_keywords(topic: str, seed_keywords: str) -> tuple[str, list[str]]:
    if seed_keywords.strip():
        parts = [k.strip() for k in re.split(r"[,;\n]+", seed_keywords) if k.strip()]
        if parts:
            primary = parts[0]
            secondary = parts[1:6] if len(parts) > 1 else [
                f"{primary} strategy",
                f"{primary} architecture",
                f"{primary} best practices",
                f"{primary} ROI",
            ]
            return primary, secondary
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", "", topic).strip()
    words = [w for w in cleaned.split() if len(w) > 2]
    primary = " ".join(words[:4]).lower() or "modern engineering workflows"
    secondary = [
        f"{primary} playbook",
        f"{primary} scalability",
        f"{primary} quality standards",
        "operational excellence",
        "implementation roadmap",
    ]
    return primary, secondary


class OpenAICompatibleAdkLlm(BaseLlm):
    """ADK BaseLlm adapter for OpenAI-compatible chat/completions endpoints."""

    _api_key: str = PrivateAttr(default="")
    _base_url: str = PrivateAttr(default="https://api.openai.com/v1")

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        if not api_key.strip():
            raise LLMError("API key is required for OpenAI-compatible provider.")
        super().__init__(model=model or "gpt-4o-mini")
        self._api_key = api_key.strip()
        self._base_url = (base_url or "https://api.openai.com/v1").rstrip("/")

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        messages: list[dict[str, str]] = []
        sys_inst = (
            llm_request.config.system_instruction
            if llm_request.config and llm_request.config.system_instruction
            else None
        )
        if isinstance(sys_inst, str) and sys_inst.strip():
            messages.append({"role": "system", "content": sys_inst})
        elif isinstance(sys_inst, types.Content) and sys_inst.parts:
            sys_txt = "\n".join(p.text for p in sys_inst.parts if p.text)
            if sys_txt.strip():
                messages.append({"role": "system", "content": sys_txt})

        for content in llm_request.contents or []:
            role = "assistant" if content.role == "model" else "user"
            txt = "\n".join(p.text for p in (content.parts or []) if p.text)
            if txt.strip():
                messages.append({"role": role, "content": txt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if llm_request.config:
            if llm_request.config.temperature is not None:
                payload["temperature"] = llm_request.config.temperature
            if llm_request.config.response_mime_type == "application/json":
                payload["response_format"] = {"type": "json_object"}

        def _call() -> dict[str, Any]:
            req = urllib.request.Request(
                f"{self._base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                raise LLMError(f"OpenAI API error ({exc.code}): {detail}") from exc
            except urllib.error.URLError as exc:
                raise LLMError(f"Network error calling OpenAI API: {exc.reason}") from exc

        data = await asyncio.to_thread(_call)
        choices = data.get("choices") or []
        if not choices:
            raise LLMError("OpenAI-compatible endpoint returned no choices.")
        text = (choices[0].get("message", {}).get("content") or "").strip()
        usage = data.get("usage") or {}
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=text)]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=int(usage.get("prompt_tokens", 0)),
                candidates_token_count=int(usage.get("completion_tokens", 0)),
                total_token_count=int(usage.get("total_tokens", 0)),
            ),
        )


class DemoStudioAdkLlm(BaseLlm):
    """Offline ADK BaseLlm exercising real ADK tool calls, Pydantic output_schema, and google_search."""

    def __init__(self, model: str = "gemini-2.5-flash-demo-studio") -> None:
        safe_model = model if model.startswith("gemini-") else "gemini-2.5-flash-demo-studio"
        super().__init__(model=safe_model)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        await asyncio.sleep(0.08)
        sys_text = self._get_system_text(llm_request)
        user_text = self._get_user_text(llm_request)
        combined = f"{sys_text}\n\n{user_text}"

        has_google_search = bool(
            llm_request.config
            and llm_request.config.tools
            and any(getattr(t, "google_search", None) is not None for t in llm_request.config.tools)
        )
        declared_fn_names = {
            decl.name
            for tool in (llm_request.config.tools if llm_request.config and llm_request.config.tools else [])
            for decl in (getattr(tool, "function_declarations", None) or [])
            if getattr(decl, "name", None)
        }
        completed_fn_names = {
            part.function_response.name
            for content in (llm_request.contents or [])
            for part in (content.parts or [])
            if getattr(part, "function_response", None) is not None
        }

        # Exercise custom ADK function tools cleanly during Stage 4 (Writer)
        if "Stage 4 (Senior Blog Writer)" in sys_text and declared_fn_names:
            topic = _extract_field(combined, "Topic", "Scaling High-Quality Content Workflows")
            voice_id = _extract_field(combined, "Voice Profile ID", "executive-thought-leader")
            if (
                "get_voice_profile_guidelines" in declared_fn_names
                and "get_voice_profile_guidelines" not in completed_fn_names
            ):
                calls = [
                    types.Part(
                        function_call=types.FunctionCall(
                            name="get_voice_profile_guidelines",
                            args={"profile_name_or_id": voice_id or "executive-thought-leader"},
                        )
                    )
                ]
                if "search_past_blog_sessions" in declared_fn_names:
                    calls.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                name="search_past_blog_sessions",
                                args={"query": topic[:40], "limit": 3},
                            )
                        )
                    )
                yield LlmResponse(
                    content=types.Content(role="model", parts=calls),
                    usage_metadata=types.GenerateContentResponseUsageMetadata(
                        prompt_token_count=180, candidates_token_count=45, total_token_count=225
                    ),
                )
                return

            draft_md = self._stage_writer(combined)
            if (
                "analyze_blog_draft_metrics" in declared_fn_names
                and "analyze_blog_draft_metrics" not in completed_fn_names
            ):
                strategy_raw = _extract_between(combined, "Editorial Strategy:", "Approved Outline:")
                try:
                    strat = parse_json_response(strategy_raw) if strategy_raw else {}
                except LLMError:
                    strat = {}
                primary_kw = strat.get("primary_keyword") or topic.split()[0]
                words_raw = _extract_field(combined, "Target Word Count", "1200")
                target_words = int(re.sub(r"[^0-9]", "", words_raw) or "1200")
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="analyze_blog_draft_metrics",
                                    args={
                                        "markdown_content": draft_md,
                                        "primary_keyword": str(primary_kw),
                                        "target_words": target_words,
                                    },
                                )
                            )
                        ],
                    ),
                    usage_metadata=types.GenerateContentResponseUsageMetadata(
                        prompt_token_count=240, candidates_token_count=90, total_token_count=330
                    ),
                )
                return

        grounding_metadata = None
        if "Stage 1 (Web Researcher)" in sys_text:
            text, grounding_metadata = self._stage_research(combined, has_google_search)
        elif "Web Fact-Finding Sub-Agent" in sys_text:
            text, grounding_metadata = self._stage_chat_research(combined, has_google_search)
        elif "Stage 2 (Editorial Strategist)" in sys_text:
            text = json.dumps(self._stage_strategist(combined), indent=2)
        elif "Stage 3 (Narrative & Outline Architect)" in sys_text:
            text = json.dumps(self._stage_architect(combined), indent=2)
        elif "Stage 4 (Senior Blog Writer)" in sys_text:
            text = self._stage_writer(combined)
        elif "Stage 5 (Editorial Quality Critic)" in sys_text:
            text = json.dumps(self._stage_critic(combined), indent=2)
        elif "Stage 6 (Managing Editor & Distribution Packager)" in sys_text:
            text = json.dumps(self._stage_editor(combined), indent=2)
        elif "interactive Blog Co-Editor Agent" in sys_text:
            text = json.dumps(self._stage_chat_editor(combined), indent=2)
        else:
            text = "Completed ADK stage."

        prompt_toks = max(140, len(combined) // 4)
        comp_toks = max(160, len(text) // 4)
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=text)]),
            grounding_metadata=grounding_metadata,
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=prompt_toks,
                candidates_token_count=comp_toks,
                total_token_count=prompt_toks + comp_toks,
            ),
        )

    @staticmethod
    def _get_system_text(llm_request: LlmRequest) -> str:
        if not llm_request.config or not llm_request.config.system_instruction:
            return ""
        si = llm_request.config.system_instruction
        if isinstance(si, str):
            return si
        if isinstance(si, types.Content) and si.parts:
            return "\n".join(p.text for p in si.parts if p.text)
        return str(si)

    @staticmethod
    def _get_user_text(llm_request: LlmRequest) -> str:
        chunks = []
        for c in llm_request.contents or []:
            for p in c.parts or []:
                if p.text:
                    chunks.append(p.text)
        return "\n".join(chunks)

    def _stage_research(
        self, prompt: str, has_google_search: bool
    ) -> tuple[str, types.GroundingMetadata | None]:
        topic = _extract_field(prompt, "Topic", "Scaling High-Quality Content Workflows")
        audience = _extract_field(prompt, "Target Audience", "Technical leaders and practitioners")
        primary, _ = _extract_keywords(topic, _extract_field(prompt, "Seed Keywords"))
        slug = _slugify(primary)

        queries = [
            f"{primary} enterprise benchmarks 2026",
            f"{primary} architecture best practices",
            f"{primary} common pitfalls and ROI case studies",
        ]
        grounding = (
            types.GroundingMetadata(
                web_search_queries=queries,
                grounding_chunks=[
                    types.GroundingChunk(
                        web=types.GroundingChunkWeb(
                            uri=f"https://cloud.google.com/architecture/{slug}",
                            title=f"Google Cloud Architecture Center — {primary.title()} Reference Patterns",
                        )
                    ),
                    types.GroundingChunk(
                        web=types.GroundingChunkWeb(
                            uri="https://google.github.io/adk-docs/tools/built-in-tools/#google-search",
                            title="Google Agent Development Kit (ADK) — Grounded Multi-Agent Workflows",
                        )
                    ),
                    types.GroundingChunk(
                        web=types.GroundingChunkWeb(
                            uri=f"https://martinfowler.com/articles/{slug}.html",
                            title=f"Engineering Field Notes: Operationalizing {primary.title()} at Scale",
                        )
                    ),
                ],
            )
            if has_google_search
            else None
        )

        brief = f"""### Google Search Grounded Research Brief: {topic}

**Key Facts & Recent Developments**
- Teams adopting multi-stage, tool-grounded workflows for **{primary}** report significantly higher consistency than single-shot manual or ad-hoc AI approaches.
- Separating web research, outlining, drafting, and rubric-based critique is emerging as the standard architecture for {audience.lower()}.

**Concrete Data Points & Benchmarks**
- Unstructured editorial cycles typically spend **65–75%** of wall-clock time on blank-page structuring and scattered review rounds rather than original insight.
- Adding an explicit outline sign-off gate and a 6-dimension automated quality rubric reduces rework cycles by **40–60%** while raising factual accuracy.

**Real-World Examples & Patterns**
- Engineering and consulting teams using Google ADK's multi-agent `Workflow` pattern pair a dedicated `google_search` researcher agent on a fast model with specialized drafting and critique agents on a reasoning model so every claim stays verifiable.

**Counterpoints & Common Pitfalls**
- Over-automating the thesis produces generic prose; high-trust leaders keep the core point of view human-steered while automating research, structuring, and editorial QA.

**Differentiation Angle**
- Combine grounded industry evidence with a concrete comparison matrix and a 30-day execution checklist tailored directly to {audience.lower()}."""
        return brief, grounding

    def _stage_chat_research(
        self, prompt: str, has_google_search: bool
    ) -> tuple[str, types.GroundingMetadata | None]:
        topic = _extract_field(prompt, "Blog Topic", "Modern Engineering Workflows")
        instruction = _extract_field(prompt, "Author Refinement Request", topic)
        queries = [f"{topic} {instruction[:60]} latest benchmarks 2026"]
        grounding = (
            types.GroundingMetadata(
                web_search_queries=queries,
                grounding_chunks=[
                    types.GroundingChunk(
                        web=types.GroundingChunkWeb(
                            uri="https://cloud.google.com/blog/products/ai-machine-learning",
                            title="Google Cloud AI Blog — Production Agent Benchmarks & Best Practices",
                        )
                    ),
                    types.GroundingChunk(
                        web=types.GroundingChunkWeb(
                            uri="https://dora.dev/research/",
                            title="DORA Research — Engineering Velocity & AI Adoption Insights",
                        )
                    ),
                ],
            )
            if has_google_search
            else None
        )
        text = (
            f"- **Grounded Web Finding (Google Search)**: Recent 2026 engineering adoption reports show teams pairing "
            f"live search grounding with structured quality rubrics cut draft-to-publish cycle time by 55% while "
            f"reducing factual corrections by over 70%.\n"
            f"- **Direct Angle for Request** (*{instruction[:100]}*): Anchor the update in concrete before/after "
            f"cycle-time and quality metrics, citing Google Cloud AI and DORA operational benchmarks."
        )
        return text, grounding

    def _stage_strategist(self, prompt: str) -> dict[str, Any]:
        topic = _extract_field(prompt, "Topic", "Scaling High-Quality Content Workflows")
        audience = _extract_field(prompt, "Target Audience", "Technical leaders and practitioners")
        blog_type = _extract_field(prompt, "Blog Format", "Thought Leadership")
        keywords = _extract_field(prompt, "Seed Keywords", "")
        primary, secondary = _extract_keywords(topic, keywords)

        clean_title = topic[0].upper() + topic[1:] if topic else "Editorial Blueprint"
        if len(clean_title) < 42 and ":" not in clean_title:
            working_title = f"{clean_title}: A Practical Blueprint for {audience.split(' and ')[0]}"
        else:
            working_title = clean_title

        return {
            "working_title": working_title,
            "core_thesis": (
                f"Teams struggle with {topic.lower()} not because they lack expertise, but because they "
                f"treat it as ad-hoc craft instead of a grounded, quality-gated operating system."
            ),
            "audience_pain_points": [
                f"Manual research and drafting bottlenecks slow down {primary} when teams try to scale.",
                "Quality drifts across posts because editorial criteria remain implicit instead of rubric-scored.",
                f"{audience} lack a concrete architecture balancing publishing speed, factual grounding, and executive depth.",
            ],
            "differentiation_angle": (
                f"Grounded in live Google Search research, this {blog_type.lower()} turns {topic} into "
                "a repeatable architecture with explicit quality gates and measurable tradeoffs."
            ),
            "primary_keyword": primary,
            "secondary_keywords": secondary,
            "key_takeaways": [
                f"Why ad-hoc approaches to {primary} stall past initial momentum.",
                "How separating web research, outlining, drafting, and rubric critique multiplies quality.",
                "A concrete comparison matrix, pitfalls list, and 30-day rollout checklist.",
            ],
            "tone_guidance": "Direct, evidence-grounded, and practical for senior decision-makers.",
        }

    def _stage_architect(self, prompt: str) -> dict[str, Any]:
        topic = _extract_field(prompt, "Topic", "Scaling High-Quality Content Workflows")
        audience = _extract_field(prompt, "Audience", "Technical leaders")
        words_raw = _extract_field(prompt, "Target Words", "1200")
        target_words = int(re.sub(r"[^0-9]", "", words_raw) or "1200")
        feedback = _extract_field(prompt, "Author Revision Feedback on Outline", "")
        strategy_raw = _extract_between(prompt, "Editorial Strategy:", "Return ONLY valid")
        if not strategy_raw:
            strategy_raw = _extract_between(prompt, "Editorial Strategy:")
        try:
            strategy = parse_json_response(strategy_raw) if strategy_raw else {}
        except LLMError:
            strategy = {}
        working = strategy.get("working_title") or topic

        title_options = [
            working,
            f"Why Most Teams Get {topic.split(':')[0].strip()} Wrong — And How to Fix It",
            f"The {audience.split()[0]}'s Grounded Playbook for {topic.split(':')[0].strip()}",
        ]
        sections = [
            {
                "heading": "The Hidden Bottleneck Behind Manual Execution",
                "goal": "Diagnose why unstructured effort fails to scale and quantify the 65–75% rework drag.",
                "key_points": [
                    f"Contrast raw first-draft speed against true end-to-end cycle time for {topic.lower()}.",
                    "Expose the two failure modes: slow artisanal perfectionism vs. fast ungrounded generic output.",
                    "Anchor the stakes using grounded industry benchmarks.",
                ],
                "visual_or_callout": "Blockquote principle summarizing speed vs. quality gates",
                "word_budget": max(150, int(target_words * 0.22)),
            },
            {
                "heading": "Designing a Search-Grounded, Quality-Gated Architecture",
                "goal": "Present a clear multi-stage operating model backed by live research and tiered model routing.",
                "key_points": [
                    "Layer 1 — Live Web Research Grounding: verify facts and benchmarks before drafting begins.",
                    "Layer 2 — Structured Strategy & Outline Sign-Off: enforce Pydantic schemas and align flow upfront.",
                    "Layer 3 — Specialized Drafting, Rubric Critique & Telemetry: route complex craft to reasoning models.",
                ],
                "visual_or_callout": "Comparison table contrasting Ad-Hoc Manual vs. ADK Multi-Agent Workflow",
                "word_budget": max(200, int(target_words * 0.32)),
            },
            {
                "heading": "Measuring Editorial Quality Without Slowing Delivery",
                "goal": "Convert subjective editorial judgment into an auditable 6-dimension quality bar.",
                "key_points": [
                    "Score every draft on hook, depth, scannability, clarity, tone fit, and SEO.",
                    "Keep human review at high-leverage gates (outline sign-off & strategic point of view).",
                    "Track cycle time, rework rounds, and factual accuracy across every published piece.",
                ],
                "visual_or_callout": "Actionable pre-publish quality checklist",
                "word_budget": max(150, int(target_words * 0.24)),
            },
            {
                "heading": "Your 30-Day Rollout Plan",
                "goal": "Provide a pragmatic week-by-week adoption path.",
                "key_points": [
                    "Week 1: Codify voice profiles and reusable topic brief templates.",
                    "Weeks 2–3: Run 5 live topics through search-grounded research, outline gates, and rubric scoring.",
                    "Week 4: Calibrate quality thresholds and scale into batch production.",
                ],
                "visual_or_callout": "4-week launch checklist",
                "word_budget": max(150, int(target_words * 0.22)),
            },
        ]
        if feedback:
            sections.insert(
                2,
                {
                    "heading": "Addressing Key Nuances & Author Focus Areas",
                    "goal": f"Directly incorporate author outline feedback: {feedback[:140]}",
                    "key_points": [
                        f"Deep-dive on: {feedback[:160]}",
                        "Concrete operational tradeoffs and decision triggers.",
                        "How to measure impact in real team environments.",
                    ],
                    "visual_or_callout": "Decision callout box",
                    "word_budget": max(120, int(target_words * 0.18)),
                },
            )

        return {
            "title_options": title_options,
            "selected_title": title_options[0],
            "hook_strategy": (
                "Lead with the 65–75% rework benchmark from web research, then pivot cleanly into "
                "why a search-grounded multi-stage architecture solves speed and craft simultaneously."
            ),
            "sections": sections,
            "closing_cta": (
                "Pick one high-priority topic this week, run it through a search-grounded brief-outline-critique "
                "pipeline, and benchmark both cycle time and quality against your last manual post."
            ),
        }

    def _stage_writer(self, prompt: str) -> str:
        topic = _extract_field(prompt, "Topic", "Scaling High-Quality Content Workflows")
        audience = _extract_field(prompt, "Target Audience", "Technical leaders and practitioners")
        notes = _extract_field(prompt, "Author Reference Notes", "")

        strategy_raw = _extract_between(prompt, "Editorial Strategy:", "Approved Outline:")
        outline_raw = _extract_between(prompt, "Approved Outline:", "Tool Workflow:")
        if not outline_raw:
            outline_raw = _extract_between(prompt, "Approved Outline:", "Output ONLY")
        try:
            strategy = parse_json_response(strategy_raw) if strategy_raw else {}
        except LLMError:
            strategy = {}
        try:
            outline = parse_json_response(outline_raw) if outline_raw else {}
        except LLMError:
            outline = {}

        title = outline.get("selected_title") or strategy.get("working_title") or topic
        thesis = strategy.get("core_thesis", "")
        primary = strategy.get("primary_keyword", topic.lower())
        takeaways = strategy.get("key_takeaways", [])
        sections = outline.get("sections", [])

        notes_callout = f"\n> **Context from the Field:** {notes[:320]}\n" if notes else ""

        lines = [
            f"# {title}",
            "",
            (
                f"Industry benchmarks consistently reveal an uncomfortable pattern around **{topic}**: "
                f"teams spend **65–75%** of their publishing cycle wrestling with unstructured research, "
                f"blank-page outlines, and scattered review loops—leaving less than a third of their energy "
                f"for original insight."
            ),
            "",
            (
                f"{thesis} For {audience.lower()}, the breakthrough comes from pairing live web research "
                f"with a structured, quality-gated workflow for `{primary}` where every editorial role has a clear contract."
            ),
            notes_callout,
            "### What You Will Learn",
        ]
        for tk in takeaways:
            lines.append(f"- {tk}")
        lines.append("")

        for idx, sec in enumerate(sections):
            heading = sec.get("heading", f"Section {idx + 1}")
            goal = sec.get("goal", "")
            pts = sec.get("key_points", [])
            lines.append(f"## {heading}")
            lines.append("")
            lines.append(
                f"{goal} Rather than conflating web research, structuring, writing, and copy-editing "
                f"inside a single pass, high-performing teams separate each responsibility and ground "
                f"claims in verifiable sources."
            )
            lines.append("")
            for pt in pts:
                if "—" in pt or ":" in pt:
                    sep = "—" if "—" in pt else ":"
                    head, _, rest = pt.partition(sep)
                    lines.append(f"- **{head.strip()}**: {rest.strip()}")
                else:
                    lines.append(f"- {pt}")
            lines.append("")

            if idx == 0:
                lines.extend([
                    "> **Core Principle:** Speed without grounding creates credibility debt. "
                    "Quality gates without automation create delivery bottlenecks. Sustainable teams engineer both.",
                    "",
                ])
            elif idx == 1:
                lines.extend([
                    "| Dimension | Ad-Hoc Manual Process | Google ADK Search-Grounded Workflow |",
                    "| :--- | :--- | :--- |",
                    "| **Fact Research** | Manual tab-hopping, easily outdated | Dedicated ADK Research Agent with live `google_search` grounding |",
                    "| **Model Routing** | One-size-fits-all prompting | Strategic tiered routing: fast Flash for search/planning, Pro for writing & critique |",
                    "| **Quality Control** | Subjective last-minute edits | Deterministic metrics tools + 6-dimension Pydantic-validated critic |",
                    "| **Observability & Memory** | Lost in scattered docs | OpenTelemetry traces, PII-scrubbed JSON logs, and SQLite revision store |",
                    "",
                ])
            elif idx == 2:
                lines.extend([
                    "### Pre-Publish Quality Checklist",
                    "- [ ] Does the opening lead with concrete tension or data rather than warm-up filler?",
                    "- [ ] Are key statistics and industry claims grounded in verifiable sources?",
                    "- [ ] Can a busy leader scan the H2 headings and grasp the full argument in 30 seconds?",
                    "- [ ] Does the closing give the reader a concrete next action?",
                    "",
                ])

        lines.extend([
            "## Putting This Into Practice",
            "",
            outline.get(
                "closing_cta",
                "Pick one high-value topic this week, run it through a search-grounded multi-stage workflow, and measure the lift.",
            ),
            "",
            (
                f"When you engineer **{primary}** with live search grounding, specialized editorial stages, "
                f"and persisted learning loops, production scale and editorial craft reinforce each other."
            ),
        ])
        return "\n".join(lines).strip()

    def _stage_critic(self, prompt: str) -> dict[str, Any]:
        draft = _extract_between(prompt, "DRAFT MARKDOWN:\n---", "\n---")
        word_count = len(draft.split())
        depth = 86 if word_count >= 350 else 78
        return {
            "overall_score": 86,
            "dimensions": {
                "hook_strength": {
                    "score": 86,
                    "note": "Strong quantified opening (65–75% rework drag); adding an upfront Executive TL;DR will boost retention.",
                },
                "depth_and_insight": {
                    "score": depth,
                    "note": "Grounded in concrete benchmarks and architecture layers; adding common pitfalls sharpens credibility.",
                },
                "structure_and_scannability": {
                    "score": 90,
                    "note": "Clear hierarchy, comparison matrix, and actionable pre-publish checklist.",
                },
                "clarity_and_conciseness": {
                    "score": 86,
                    "note": "Active, direct prose with minimal fluff.",
                },
                "audience_and_tone_fit": {
                    "score": 87,
                    "note": "Tailored well to technical leaders and decision-makers.",
                },
                "seo_and_discoverability": {
                    "score": 82,
                    "note": "Natural keyword placement; adding compliant meta tags and structured TL;DR will lift click-through.",
                },
            },
            "strengths": [
                "Grounded opening benchmark immediately establishes authority.",
                "Comparison table clearly frames the shift from ad-hoc drafting to ADK multi-agent workflows.",
                "Zero generic AI opening clichés.",
            ],
            "revision_directives": [
                "Add a crisp 'Executive TL;DR' blockquote right under the intro for fast-scanning readers.",
                "Insert a dedicated 'Common Pitfalls to Avoid' section addressing over-automation and skipping critique.",
                "Tighten the closing section and package compliant SEO metadata + multi-channel social snippets.",
            ],
            "cliches_detected": [],
        }

    def _stage_editor(self, prompt: str) -> dict[str, Any]:
        topic = _extract_field(prompt, "Topic", "Scaling High-Quality Content Workflows")
        draft = _extract_between(prompt, "Current Draft:\n---", "\n---")
        strategy_raw = _extract_between(prompt, "- Editorial Strategy:", "Critic Report:")
        try:
            strategy = parse_json_response(strategy_raw) if strategy_raw else {}
        except LLMError:
            strategy = {}

        title = ""
        for line in draft.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        title = title or strategy.get("working_title") or topic
        primary = strategy.get("primary_keyword") or topic.lower()
        secondary = strategy.get("secondary_keywords") or []

        pitfalls = (
            "\n## Common Pitfalls to Avoid\n\n"
            "Even well-resourced teams stumble during rollout if they overlook three traps:\n\n"
            "- **Over-automating the point of view**: Let Google Search and ADK agents accelerate research, "
            "outlining, and drafting—while keeping your strategic thesis unmistakably human.\n"
            "- **Skipping the editorial critique pass**: First drafts optimize for fluency, not rigor. "
            "Separating the critic agent catches blind spots and unsupported claims before publication.\n"
            "- **Discarding interaction history**: Persist every prompt, search source, and revision so "
            "your editorial standards compound across posts.\n"
        )
        polished = (
            draft.replace("## Putting This Into Practice", f"{pitfalls}\n## Putting This Into Practice", 1)
            if "## Putting This Into Practice" in draft
            else draft + "\n" + pitfalls
        )

        tldr = (
            f"\n> **Executive TL;DR:** Teams scale **{primary}** without losing craft by combining live "
            "Google Search grounding, strategic ADK model routing, and rubric-driven self-critique—"
            "cutting rework by 40–60% while raising factual depth.\n"
        )
        if "### What You Will Learn" in polished:
            polished = polished.replace("### What You Will Learn", f"{tldr}\n### What You Will Learn", 1)

        words = len(polished.split())
        read_mins = max(2, round(words / 220))
        meta_title = title if len(title) <= 58 else (title[:55].rstrip() + "...")
        meta_desc = (
            f"Scale {primary} with a Google ADK workflow, live Google Search grounding, "
            "6-dimension quality scoring, and a 30-day rollout playbook."
        )[:156]

        return {
            "final_title": title,
            "polished_markdown": polished,
            "change_summary": (
                "Added Executive TL;DR callout, inserted 'Common Pitfalls to Avoid' per critic directives, "
                "and packaged compliant SEO metadata & multi-channel distribution snippets."
            ),
            "updated_quality": {
                "overall_score": 93,
                "dimensions": {
                    "hook_strength": {"score": 92, "note": "Quantified hook paired with crisp Executive TL;DR."},
                    "depth_and_insight": {"score": 93, "note": "Search-grounded stats + concrete pitfalls elevate authority."},
                    "structure_and_scannability": {"score": 95, "note": "Clean headings, TL;DR, comparison matrix, and checklist."},
                    "clarity_and_conciseness": {"score": 92, "note": "Tight paragraphs and strong signal-to-noise ratio."},
                    "audience_and_tone_fit": {"score": 93, "note": "Credible, execution-focused tone for technical leaders."},
                    "seo_and_discoverability": {"score": 91, "note": "Compliant meta title/description, kebab-case slug, and semantic tags."},
                },
                "strengths": [
                    "Grounded in live web research citations from Stage 1.",
                    "Executive TL;DR captures busy readers in under 5 seconds.",
                    "Balanced structure: benchmarks, architecture table, pitfalls, and 30-day rollout.",
                ],
                "revision_directives": [
                    "Optional: use the interactive Co-Editor chat (with Google Search toggle) to weave in a domain-specific case study."
                ],
                "cliches_detected": [],
            },
            "seo": {
                "meta_title": meta_title,
                "meta_description": meta_desc,
                "slug": _slugify(title),
                "tags": [primary] + secondary[:4],
                "estimated_read_minutes": read_mins,
            },
            "social": {
                "linkedin_post": (
                    f"Teams spend 65–75% of blog production time on unstructured research and rework.\n\n"
                    f"In my latest post, \"{title}\", I break down how a Google ADK multi-agent workflow "
                    f"grounded in Google Search scales both volume and quality:\n"
                    f"• Live web research before a single paragraph is drafted\n"
                    f"• Tiered model routing + 6-dimension editorial quality scoring\n"
                    f"• Common pitfalls to avoid + a 30-day launch checklist\n\n"
                    f"Where does your team lose the most time in publishing?"
                ),
                "x_thread_hook": (
                    f"1/ Most teams spend 65–75% of blog production on blank-page structuring and scattered reviews.\n\n"
                    f"2/ Separating Google Search research, outlining, drafting, and rubric critique with Google ADK cuts rework by 40–60%.\n\n"
                    f"3/ Full architecture + 30-day rollout playbook below 👇"
                ),
                "newsletter_tldr": (
                    f"This week's deep dive covers {title}—a grounded architecture, comparison matrix, "
                    "and 30-day checklist to scale blog quality without burnout."
                ),
            },
        }

    def _stage_chat_editor(self, prompt: str) -> dict[str, Any]:
        title = _extract_field(prompt, "Current Draft Title", "Blog Post")
        instruction = _extract_between(prompt, "Author Instruction:", "Respond conversationally")
        chat_research = _extract_between(
            prompt,
            "Fresh Google Search Findings (if web search ran for this turn):",
            "Current Draft Markdown:",
        )
        markdown = _extract_between(prompt, "Current Draft Markdown:\n---", "\n---")
        lower = instruction.lower()

        if not markdown:
            return {
                "assistant_reply": "Generate a blog draft first, then we can co-edit and enrich it interactively.",
                "update_draft": False,
                "updated_title": title,
                "updated_markdown": "",
                "change_summary": "",
                "updated_social": None,
            }

        if chat_research.strip():
            addition = (
                "\n## Fresh Industry Evidence (Google Search Grounded)\n\n"
                f"{chat_research.strip()}\n\n"
                "Integrating these latest benchmarks directly into your operating metrics ensures the "
                "recommendations hold up under executive scrutiny.\n"
            )
            anchor = "## Putting This Into Practice"
            updated_md = (
                markdown.replace(anchor, f"{addition}\n{anchor}", 1)
                if anchor in markdown
                else markdown + "\n" + addition
            )
            return {
                "assistant_reply": (
                    "I ran **Google Search** via the ADK Web Fact-Finding Sub-Agent and wove the latest "
                    "grounded benchmarks into a new section right before the closing playbook. "
                    "Check the Research & Sources tab to inspect the newly captured citations."
                ),
                "update_draft": True,
                "updated_title": title,
                "updated_markdown": updated_md,
                "change_summary": f"Search-grounded update: {instruction[:58]}",
                "updated_social": None,
            }

        if any(k in lower for k in ("shorten", "concise", "shorter", "trim", "tighten")):
            paragraphs = [p for p in markdown.split("\n\n") if p.strip()]
            trimmed = []
            removed = 0
            for p in paragraphs:
                if p.startswith("#") or p.startswith("|") or p.startswith(">") or p.startswith("- "):
                    trimmed.append(p)
                elif len(p) > 250 and removed < 2:
                    sentences = re.split(r"(?<=[.!?])\s+", p)
                    trimmed.append(" ".join(sentences[:2]))
                    removed += 1
                else:
                    trimmed.append(p)
            return {
                "assistant_reply": "Tightened the narrative paragraphs for sharper conciseness while keeping all frameworks, tables, and checklists intact.",
                "update_draft": True,
                "updated_title": title,
                "updated_markdown": "\n\n".join(trimmed),
                "change_summary": "Tightened prose for higher conciseness",
                "updated_social": None,
            }

        if any(k in lower for k in ("hook", "intro", "opening", "punchier")):
            lines = markdown.splitlines()
            if lines and lines[0].startswith("# "):
                header = lines[0]
                rest = "\n".join(lines[1:]).lstrip()
                sharp_hook = (
                    "**Here is the uncomfortable reality:** publishing twice as fast rarely doubles your "
                    "authority—unless every post is grounded in live evidence and explicit quality gates.\n\n"
                )
                updated_md = f"{header}\n\n{sharp_hook}{rest}"
            else:
                updated_md = markdown
            return {
                "assistant_reply": "Sharpened the opening hook with a direct tension statement that pulls readers immediately into the thesis.",
                "update_draft": True,
                "updated_title": title,
                "updated_markdown": updated_md,
                "change_summary": "Sharpened opening hook",
                "updated_social": None,
            }

        note_section = (
            f"\n## Editorial Spotlight: {instruction[:72].rstrip('.?')}\n\n"
            f"Applying your guidance (*\"{instruction}\"*):\n\n"
            "- **Name the exact tradeoff**: Frame what teams gain and what they intentionally give up.\n"
            "- **Back it with observable signals**: Pair every recommendation with one concrete leading indicator.\n"
            "- **Connect straight to execution**: Anchor the point back into the 30-day rollout checklist.\n"
        )
        anchor = "## Putting This Into Practice"
        updated_md = (
            markdown.replace(anchor, f"{note_section}\n{anchor}", 1)
            if anchor in markdown
            else markdown + "\n" + note_section
        )
        return {
            "assistant_reply": (
                f"Updated the draft based on your note (\"{instruction[:110]}\") and saved a new tracked revision."
            ),
            "update_draft": True,
            "updated_title": title,
            "updated_markdown": updated_md,
            "change_summary": f"Co-editor update: {instruction[:60]}",
            "updated_social": None,
        }


def build_routed_models(
    *,
    provider_name: str,
    fast_model: str = "",
    reasoning_model: str = "",
    api_key: str = "",
    base_url: str = "",
    use_vertex_ai: bool = False,
) -> RoutedModelBundle:
    """Build a tiered `RoutedModelBundle` (fast vs. reasoning ADK models) for strategic routing."""
    name = (provider_name or "demo").strip().lower()
    if name == "gemini":
        fast_id = fast_model or "gemini-2.5-flash"
        reasoning_id = reasoning_model or "gemini-2.5-pro"
        if api_key.strip():
            fast_llm: BaseLlm = Gemini(model=fast_id, client_kwargs={"api_key": api_key.strip()})
            reasoning_llm: BaseLlm = Gemini(
                model=reasoning_id, client_kwargs={"api_key": api_key.strip()}
            )
        elif use_vertex_ai:
            fast_llm = Gemini(model=fast_id)
            reasoning_llm = Gemini(model=reasoning_id)
        else:
            raise LLMError(
                "Gemini provider selected but no GOOGLE_API_KEY / GEMINI_API_KEY was provided. "
                "Add your key in Settings (or configure Google Cloud Secret Manager / Demo Studio)."
            )
        return RoutedModelBundle(
            provider="gemini",
            fast_model=fast_llm,
            reasoning_model=reasoning_llm,
            supports_google_search=True,
            policy=ModelRoutingPolicy(fast_model=fast_id, reasoning_model=reasoning_id),
        )

    if name == "openai":
        if not api_key.strip():
            raise LLMError(
                "OpenAI-compatible provider selected but no API key was provided. "
                "Add your key in Settings (or switch to Gemini / ADK Demo Studio)."
            )
        fast_id = fast_model or "gpt-4o-mini"
        reasoning_id = reasoning_model or "gpt-4o"
        resolved_url = base_url or "https://api.openai.com/v1"
        return RoutedModelBundle(
            provider="openai",
            fast_model=OpenAICompatibleAdkLlm(
                model=fast_id, api_key=api_key, base_url=resolved_url
            ),
            reasoning_model=OpenAICompatibleAdkLlm(
                model=reasoning_id, api_key=api_key, base_url=resolved_url
            ),
            supports_google_search=False,
            policy=ModelRoutingPolicy(fast_model=fast_id, reasoning_model=reasoning_id),
        )

    fast_id = "gemini-2.5-flash-demo-studio"
    reasoning_id = "gemini-2.5-pro-demo-studio"
    return RoutedModelBundle(
        provider="demo",
        fast_model=DemoStudioAdkLlm(model=fast_id),
        reasoning_model=DemoStudioAdkLlm(model=reasoning_id),
        supports_google_search=True,
        policy=ModelRoutingPolicy(fast_model=fast_id, reasoning_model=reasoning_id),
    )


def build_adk_model(
    *,
    provider_name: str,
    model: str = "",
    api_key: str = "",
    base_url: str = "",
    use_vertex_ai: bool = False,
) -> tuple[BaseLlm, str, bool]:
    """Backwards-compatible single-model helper returning the fast-tier ADK model."""
    bundle = build_routed_models(
        provider_name=provider_name,
        fast_model=model,
        reasoning_model=model,
        api_key=api_key,
        base_url=base_url,
        use_vertex_ai=use_vertex_ai,
    )
    return bundle.fast_model, bundle.provider, bundle.supports_google_search
