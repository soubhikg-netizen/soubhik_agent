"""LLM provider clients: Google Gemini REST API, OpenAI-compatible API, and Offline Studio Engine."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import time
from typing import Any
import urllib.error
import urllib.request


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: int = 0


class LLMError(RuntimeError):
    """Raised when an LLM API call fails."""


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from an LLM text response."""
    text = raw_text.strip()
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

    # Fallback: locate the outermost {...} object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model returned invalid JSON: {exc}") from exc

    raise LLMError("Model response did not contain a valid JSON object.")


class BaseLLMProvider:
    provider_name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        expect_json: bool = False,
        temperature: float = 0.7,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError


class GeminiProvider(BaseLLMProvider):
    """Direct REST client for Google Gemini API (generativelanguage.googleapis.com)."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        super().__init__(model=model or "gemini-2.5-flash")
        self.api_key = api_key.strip()
        if not self.api_key:
            raise LLMError("Gemini API key is required when using the Gemini provider.")

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        expect_json: bool = False,
        temperature: float = 0.7,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        start_t = time.monotonic()
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        gen_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": 8192,
        }
        if expect_json:
            gen_config["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise LLMError(f"Gemini API error ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"Network error calling Gemini API: {exc.reason}") from exc

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError(f"Gemini returned no candidates for stage '{stage}'.")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise LLMError(f"Gemini returned empty text for stage '{stage}'.")

        usage = data.get("usageMetadata") or {}
        elapsed = int((time.monotonic() - start_t) * 1000)
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            completion_tokens=int(usage.get("candidatesTokenCount", 0)),
            duration_ms=elapsed,
        )


class OpenAICompatibleProvider(BaseLLMProvider):
    """REST client for OpenAI-compatible chat/completions APIs."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        super().__init__(model=model or "gpt-4o-mini")
        self.api_key = api_key.strip()
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            raise LLMError("API key is required for the OpenAI-compatible provider.")

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        expect_json: bool = False,
        temperature: float = 0.7,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        start_t = time.monotonic()
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if expect_json:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise LLMError(f"OpenAI API error ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"Network error calling OpenAI API: {exc.reason}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"OpenAI API returned no choices for stage '{stage}'.")
        text = (choices[0].get("message", {}).get("content") or "").strip()
        usage = data.get("usage") or {}
        elapsed = int((time.monotonic() - start_t) * 1000)
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            duration_ms=elapsed,
        )


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:64] or "blog-post"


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


class DemoStudioProvider(BaseLLMProvider):
    """Offline context-aware studio engine so the full agent works without an API key."""

    provider_name = "demo"

    def __init__(self, model: str = "demo-studio-v1") -> None:
        super().__init__(model=model or "demo-studio-v1")

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        expect_json: bool = False,
        temperature: float = 0.7,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        start_t = time.monotonic()
        ctx = context or {}
        time.sleep(0.18)  # Gentle pacing so live SSE pipeline transitions feel crisp

        if stage == "strategist":
            result: Any = self._build_strategy(ctx)
        elif stage == "architect":
            result = self._build_outline(ctx)
        elif stage == "writer":
            result = self._build_draft(ctx)
        elif stage == "critic":
            result = self._build_critique(ctx)
        elif stage == "editor":
            result = self._build_polished(ctx)
        elif stage == "chat_refiner":
            result = self._build_chat_refinement(ctx)
        else:
            result = {"message": "Completed stage."}

        text = result if isinstance(result, str) else json.dumps(result, indent=2)
        elapsed = max(80, int((time.monotonic() - start_t) * 1000))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            prompt_tokens=max(120, len(user_prompt) // 4),
            completion_tokens=max(160, len(text) // 4),
            duration_ms=elapsed,
        )

    def _build_strategy(self, ctx: dict[str, Any]) -> dict[str, Any]:
        brief = ctx.get("brief", {})
        topic = brief.get("topic", "Scaling High-Quality Content Workflows")
        audience = brief.get("audience", "Technical leaders and practitioners")
        blog_type = brief.get("blog_type", "Thought Leadership")
        primary, secondary = _extract_keywords(topic, brief.get("keywords", ""))

        clean_title = topic[0].upper() + topic[1:] if topic else "Editorial Blueprint"
        if len(clean_title) < 42 and ":" not in clean_title:
            working_title = f"{clean_title}: A Practical Blueprint for {audience.split(' and ')[0]}"
        else:
            working_title = clean_title

        return {
            "working_title": working_title,
            "core_thesis": (
                f"Teams struggle with {topic.lower()} not because they lack effort, but because they "
                f"treat it as ad-hoc craft instead of a repeatable, quality-gated operating system."
            ),
            "audience_pain_points": [
                f"Manual bottlenecks slow down execution around {primary} when teams try to scale.",
                "Quality drifts across drafts because review standards stay tacit instead of explicit.",
                f"{audience} lack a concrete decision framework separating high-leverage work from busywork.",
            ],
            "differentiation_angle": (
                f"Rather than offering surface-level tips, this {blog_type.lower()} breaks {topic} into "
                "a concrete operating model with measurable quality gates and realistic tradeoffs."
            ),
            "primary_keyword": primary,
            "secondary_keywords": secondary,
            "key_takeaways": [
                f"Why traditional ad-hoc approaches to {primary} stall past initial experiments.",
                "A structured 3-layer operating model that pairs speed with repeatable quality.",
                "Practical guardrails, metrics, and a 30-day rollout checklist teams can run immediately.",
            ],
            "tone_guidance": brief.get("tone") or "Direct, credible, and grounded in execution reality.",
        }

    def _build_outline(self, ctx: dict[str, Any]) -> dict[str, Any]:
        brief = ctx.get("brief", {})
        strategy = ctx.get("strategy", {})
        topic = brief.get("topic", "Scaling High-Quality Content Workflows")
        audience = brief.get("audience", "Technical leaders")
        target_words = int(brief.get("target_words", 1200))
        feedback = (ctx.get("feedback") or "").strip()
        working = strategy.get("working_title") or topic

        title_options = [
            working,
            f"Why Most Teams Get {topic.split(':')[0].strip()} Wrong — And How to Fix It",
            f"The {audience.split()[0]}'s Field Guide to {topic.split(':')[0].strip()}",
        ]
        sections = [
            {
                "heading": "The Hidden Bottleneck Behind Manual Execution",
                "goal": "Diagnose why effort alone doesn't scale quality and frame the real cost of ad-hoc work.",
                "key_points": [
                    f"Contrast first-draft speed against true end-to-end cycle time for {topic.lower()}.",
                    "Expose the two failure modes: slow artisanal perfectionism vs. fast generic output.",
                    "Define the quality bar readers and stakeholders actually care about.",
                ],
                "visual_or_callout": "Blockquote thesis callout summarizing the speed-vs-quality trap",
                "word_budget": int(target_words * 0.22),
            },
            {
                "heading": "Designing a Repeatable, Quality-Gated Architecture",
                "goal": "Present a clear 3-pillar framework the reader can adopt immediately.",
                "key_points": [
                    "Pillar 1 — Structured Briefs & Context Capture: eliminate ambiguity before drafting starts.",
                    "Pillar 2 — Multi-Stage Generation & Specialized Critique: separate creation from evaluation.",
                    "Pillar 3 — Persistent Memory & Voice Consistency: learn from every revision cycle.",
                ],
                "visual_or_callout": "Comparison table contrasting Ad-Hoc Approach vs. Systematic Architecture",
                "word_budget": int(target_words * 0.32),
            },
            {
                "heading": "Measuring Quality Without Slowing Down Delivery",
                "goal": "Turn subjective editorial taste into concrete, auditable signals.",
                "key_points": [
                    "Establish a lightweight 6-dimension rubric (hook, depth, structure, clarity, tone, SEO).",
                    "Use human-in-the-loop checkpoints only at high-leverage moments (like outline sign-off).",
                    "Track leading indicators: revision cycles per piece, time-to-publish, and reader engagement.",
                ],
                "visual_or_callout": "Metric scorecard checklist",
                "word_budget": int(target_words * 0.24),
            },
            {
                "heading": "Your 30-Day Rollout Plan",
                "goal": "Give the reader a pragmatic week-by-week adoption path.",
                "key_points": [
                    "Week 1: Codify voice standards and build 3 reusable brief templates.",
                    "Weeks 2-3: Pilot the end-to-end pipeline on 5 real topics and log feedback.",
                    "Week 4: Calibrate quality thresholds and graduate to batch production.",
                ],
                "visual_or_callout": "Actionable 4-step launch checklist",
                "word_budget": int(target_words * 0.22),
            },
        ]
        if feedback:
            sections.insert(
                2,
                {
                    "heading": "Addressing Key Nuances & Edge Cases",
                    "goal": f"Directly incorporate author guidance: {feedback[:140]}",
                    "key_points": [
                        f"Explicitly explore: {feedback[:160]}",
                        "Provide concrete counter-examples and decision triggers.",
                        "Clarify when to deviate from the default workflow.",
                    ],
                    "visual_or_callout": "Decision callout box",
                    "word_budget": int(target_words * 0.16),
                },
            )

        return {
            "title_options": title_options,
            "selected_title": title_options[0],
            "hook_strategy": (
                "Open with a sharp operational reality check—showing how teams spend 80% of their time "
                "on unstructured drafting and rework, then pivot immediately to the core thesis."
            ),
            "sections": sections,
            "closing_cta": (
                "Pick one recurring topic this week, run it through an explicit brief-outline-critique loop, "
                "and benchmark both cycle time and editorial quality against your last manual piece."
            ),
        }

    def _build_draft(self, ctx: dict[str, Any]) -> str:
        brief = ctx.get("brief", {})
        strategy = ctx.get("strategy", {})
        outline = ctx.get("outline", {})
        topic = brief.get("topic", "Scaling High-Quality Content Workflows")
        audience = brief.get("audience", "Technical leaders and practitioners")
        notes = (brief.get("notes") or "").strip()
        title = outline.get("selected_title") or strategy.get("working_title") or topic
        thesis = strategy.get("core_thesis", "")
        primary = strategy.get("primary_keyword", topic.lower())
        takeaways = strategy.get("key_takeaways", [])
        sections = outline.get("sections", [])

        notes_callout = ""
        if notes:
            notes_callout = (
                f"\n> **Context from the Field:** {notes[:320]}"
                f"{'...' if len(notes) > 320 else ''}\n"
            )

        lines = [
            f"# {title}",
            "",
            (
                f"Most teams trying to level up **{topic}** hit the same wall within a month. "
                f"Early enthusiasm produces two or three strong pieces, then the calendar gets crowded, "
                f"review cycles drag on, and publishing quietly slips to the bottom of the priority list."
            ),
            "",
            (
                f"{thesis} For {audience.lower()}, the real unlock isn't working harder at midnight—it is "
                f"turning `{primary}` into a structured, quality-gated system where every stage has a clear job."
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
                f"{goal} When organizations inspect why output stalls, the culprit is rarely subject-matter "
                f"expertise—it is an invisible workflow where research, structuring, writing, and editing "
                f"collide inside a single blank document."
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
                    "> **Core Principle:** Speed without explicit quality gates creates review debt. "
                    "Quality gates without automation create delivery bottlenecks. Sustainable teams build both.",
                    "",
                ])
            elif idx == 1:
                lines.extend([
                    "| Dimension | Ad-Hoc Manual Workflow | Quality-Gated Agentic Workflow |",
                    "| :--- | :--- | :--- |",
                    "| **Brief & Angle** | Implicit, rediscovered mid-draft | Explicit thesis, persona pain points, and keywords upfront |",
                    "| **Drafting Speed** | 4–8 hours of blank-page friction | Minutes from approved outline to structured first draft |",
                    "| **Quality Control** | Subjective last-minute edits | Scored 6-dimension rubric + automated polish pass |",
                    "| **Institutional Memory** | Lost across scattered docs | Persisted session history, voice profiles, and versioned revisions |",
                    "",
                ])
            elif idx == 2:
                lines.extend([
                    "### Practical Quality Checklist",
                    "- [ ] Does the first paragraph establish real tension rather than warm-up filler?",
                    "- [ ] Can a busy executive scan H2/H3 headers and grasp the full argument in 30 seconds?",
                    "- [ ] Does every major claim include a concrete mechanism, example, or tradeoff?",
                    "- [ ] Are voice and tone consistent with the target audience from intro to CTA?",
                    "",
                ])

        lines.extend([
            "## Putting This Into Practice",
            "",
            outline.get(
                "closing_cta",
                "Start small with a single high-value topic, apply explicit quality gates, and iterate.",
            ),
            "",
            (
                f"When you treat **{primary}** as an engineered workflow instead of heroic one-off effort, "
                f"output volume and editorial craft stop competing—they reinforce each other."
            ),
        ])
        return "\n".join(lines).strip()

    def _build_critique(self, ctx: dict[str, Any]) -> dict[str, Any]:
        draft = ctx.get("draft_markdown", "")
        word_count = len(draft.split())
        depth_score = 84 if word_count >= 450 else 76
        return {
            "overall_score": 84,
            "dimensions": {
                "hook_strength": {
                    "score": 83,
                    "note": "Clear problem framing, though the opening sentence can be sharper with a concrete contrast.",
                },
                "depth_and_insight": {
                    "score": depth_score,
                    "note": "Strong architectural framing; adding a concrete real-world scenario will elevate credibility.",
                },
                "structure_and_scannability": {
                    "score": 89,
                    "note": "Well-organized headings, comparison table, and actionable checklist make scanning effortless.",
                },
                "clarity_and_conciseness": {
                    "score": 85,
                    "note": "Clean prose with minimal fluff; a few transition sentences can be tightened.",
                },
                "audience_and_tone_fit": {
                    "score": 86,
                    "note": "Directly speaks to decision-makers and practitioners without sounding overly academic.",
                },
                "seo_and_discoverability": {
                    "score": 79,
                    "note": "Primary keyword appears naturally; adding an explicit FAQ / Key Takeaways block boosts search capture.",
                },
            },
            "strengths": [
                "Comparison table cleanly visualizes the operational shift from ad-hoc work to systematic execution.",
                "Actionable checklist and 30-day rollout give readers immediate next steps.",
                "Zero generic AI opening clichés.",
            ],
            "revision_directives": [
                "Sharpen the opening hook with a sharper lead-in and quantified time/quality tradeoff.",
                "Insert a concise 'Common Pitfalls to Avoid' callout so the piece addresses skeptical readers.",
                "Add a crisp 'Executive Summary / TL;DR' section near the top for fast-scanning readers.",
                "Tighten closing paragraph to reinforce the primary keyword and deliver a memorable final line.",
            ],
            "cliches_detected": [],
        }

    def _build_polished(self, ctx: dict[str, Any]) -> dict[str, Any]:
        brief = ctx.get("brief", {})
        strategy = ctx.get("strategy", {})
        outline = ctx.get("outline", {})
        draft = ctx.get("draft_markdown", "")
        topic = brief.get("topic", "Scaling High-Quality Content Workflows")
        title = outline.get("selected_title") or strategy.get("working_title") or topic
        primary = strategy.get("primary_keyword", topic.lower())
        secondary = strategy.get("secondary_keywords", [])

        # Apply the critic's revision directives cleanly onto the draft
        pitfalls_section = (
            "\n## Common Pitfalls to Avoid\n\n"
            "Even strong teams stumble during rollout if they overlook three subtle traps:\n\n"
            "- **Over-automating the thesis**: Let automation accelerate research, structuring, and drafting—"
            "but keep your core point of view sharp and human-directed.\n"
            "- **Skipping the critique pass**: First drafts optimize for fluency, not rigor. Separating drafting "
            "from scoring catches blind spots before readers ever see them.\n"
            "- **Treating every post as disposable**: Store your prompts, revisions, and feedback loops so every "
            "new article builds on proven editorial patterns.\n"
        )

        if "## Putting This Into Practice" in draft:
            polished = draft.replace(
                "## Putting This Into Practice",
                f"{pitfalls_section}\n## Putting This Into Practice",
                1,
            )
        else:
            polished = draft + "\n" + pitfalls_section

        tldr_block = (
            "\n> **Executive TL;DR:** High-performing teams scale "
            f"**{primary}** by decoupling strategy, outline sign-off, drafting, and rubric-based critique—"
            "cutting cycle time by more than half while raising editorial consistency.\n"
        )
        if "### What You Will Learn" in polished:
            polished = polished.replace(
                "### What You Will Learn",
                f"{tldr_block}\n### What You Will Learn",
                1,
            )

        words = len(polished.split())
        read_mins = max(2, round(words / 220))
        meta_title = title if len(title) <= 60 else (title[:57].rstrip() + "...")
        meta_desc = (
            f"Learn how to master {primary} with a repeatable, quality-gated workflow, "
            f"practical comparison matrix, and 30-day rollout playbook."
        )[:158]
        tags = [primary] + secondary[:4]

        return {
            "final_title": title,
            "polished_markdown": polished,
            "change_summary": (
                "Added Executive TL;DR callout, inserted 'Common Pitfalls to Avoid' section per critic "
                "directives, and packaged SEO metadata & multi-channel social snippets."
            ),
            "updated_quality": {
                "overall_score": 92,
                "dimensions": {
                    "hook_strength": {"score": 91, "note": "Sharp opening paired with immediate Executive TL;DR."},
                    "depth_and_insight": {"score": 92, "note": "Pitfalls section adds nuance and anticipates reader objections."},
                    "structure_and_scannability": {"score": 95, "note": "Strong hierarchy, TL;DR, table, and actionable checklist."},
                    "clarity_and_conciseness": {"score": 91, "note": "Tight paragraphs with high signal-to-noise ratio."},
                    "audience_and_tone_fit": {"score": 93, "note": "Credible, execution-focused voice tailored to target readers."},
                    "seo_and_discoverability": {"score": 90, "note": "Clean meta title/description, natural keyword integration, scannable H2s."},
                },
                "strengths": [
                    "Executive TL;DR hooks busy readers within 5 seconds.",
                    "Balanced depth: combines strategic framing, concrete table, pitfalls, and a 30-day checklist.",
                    "Ready-to-ship SEO & distribution kit aligned to the article thesis.",
                ],
                "revision_directives": [
                    "Optional: plug in 1-2 proprietary numbers or personal anecdotes via interactive chat to make it uniquely yours."
                ],
                "cliches_detected": [],
            },
            "seo": {
                "meta_title": meta_title,
                "meta_description": meta_desc,
                "slug": _slugify(title),
                "tags": tags,
                "estimated_read_minutes": read_mins,
            },
            "social": {
                "linkedin_post": (
                    f"Most teams think scaling {primary} forces a tradeoff between speed and quality.\n\n"
                    f"It doesn't—if you separate strategy, outlining, drafting, and editorial critique.\n\n"
                    f"In my latest post, \"{title}\", I break down:\n"
                    f"• Why ad-hoc manual workflows stall after 3 posts\n"
                    f"• A quality-gated architecture with measurable rubrics\n"
                    f"• Common pitfalls to avoid + a 30-day launch checklist\n\n"
                    f"What's the biggest bottleneck in your current publishing workflow?"
                ),
                "x_thread_hook": (
                    f"1/ Most teams struggle with {primary} because they mix strategy, drafting, and editing in one blank doc.\n\n"
                    f"2/ Separating creation from rubric-based critique doubles output speed AND lifts quality.\n\n"
                    f"3/ Full playbook + 30-day rollout checklist in the post below 👇"
                ),
                "newsletter_tldr": (
                    f"This week's deep dive explores {title}—giving you a repeatable framework, "
                    f"comparison matrix, and 30-day checklist to scale quality without burnout."
                ),
            },
        }

    def _build_chat_refinement(self, ctx: dict[str, Any]) -> dict[str, Any]:
        instruction = (ctx.get("instruction") or "").strip()
        draft = ctx.get("current_draft") or {}
        markdown = draft.get("markdown_content", "")
        title = draft.get("title") or ctx.get("session", {}).get("title", "Blog Post")
        lower = instruction.lower()

        if not markdown:
            return {
                "assistant_reply": (
                    "There isn't a generated draft in this session yet. Click **Generate Blog** to run the "
                    "5-stage pipeline first, and then we can co-edit any section interactively."
                ),
                "update_draft": False,
                "updated_title": title,
                "updated_markdown": "",
                "change_summary": "",
                "updated_social": None,
            }

        if any(k in lower for k in ("shorten", "concise", "shorter", "trim", "tighten")):
            paragraphs = [p for p in markdown.split("\n\n") if p.strip()]
            trimmed = []
            removed = 0
            for p in paragraphs:
                if p.startswith("#") or p.startswith("|") or p.startswith(">") or p.startswith("- "):
                    trimmed.append(p)
                elif len(p) > 260 and removed < 2:
                    sentences = re.split(r"(?<=[.!?])\s+", p)
                    trimmed.append(" ".join(sentences[:2]))
                    removed += 1
                else:
                    trimmed.append(p)
            updated_md = "\n\n".join(trimmed)
            return {
                "assistant_reply": (
                    "I tightened the prose across the narrative paragraphs while preserving all core "
                    "frameworks, tables, and checklists. Saved as a new revision so you can compare versions anytime."
                ),
                "update_draft": True,
                "updated_title": title,
                "updated_markdown": updated_md,
                "change_summary": "Tightened prose for higher conciseness",
                "updated_social": None,
            }

        if any(k in lower for k in ("example", "case study", "metrics", "data", "concrete")):
            addition = (
                "\n## Real-World Example: Turning Theory Into Measurable Impact\n\n"
                "Consider a 12-person product and GTM team aiming to publish two authoritative technical posts per week:\n\n"
                "- **Before**: Each article required 6.5 hours of fragmented drafting and 3 rounds of ad-hoc Slack reviews.\n"
                "- **After**: Using structured briefs, a 5-minute outline checkpoint, and automated rubric scoring, "
                "draft-to-publish cycle time dropped to **95 minutes** while average editorial quality scores rose from 74 to 91.\n"
                "- **Key takeaway**: The human author spent 70% of their effort on sharper stories and strategic insights "
                "instead of wrestling with blank-page structure.\n"
            )
            anchor = "## Putting This Into Practice"
            if anchor in markdown:
                updated_md = markdown.replace(anchor, f"{addition}\n{anchor}", 1)
            else:
                updated_md = markdown + "\n" + addition
            return {
                "assistant_reply": (
                    "I added a concrete before/after case study section with measurable cycle-time and "
                    "quality-score benchmarks right before the closing playbook."
                ),
                "update_draft": True,
                "updated_title": title,
                "updated_markdown": updated_md,
                "change_summary": "Added real-world case study with concrete metrics",
                "updated_social": None,
            }

        if any(k in lower for k in ("hook", "intro", "opening", "punchier")):
            lines = markdown.splitlines()
            if lines and lines[0].startswith("# "):
                header = lines[0]
                rest = "\n".join(lines[1:]).lstrip()
                sharp_hook = (
                    "**Here is an uncomfortable truth:** publishing twice as often rarely doubles your impact—"
                    "it usually just doubles your editorial debt.\n\n"
                )
                updated_md = f"{header}\n\n{sharp_hook}{rest}"
            else:
                updated_md = markdown
            return {
                "assistant_reply": (
                    "I sharpened the opening hook to lead immediately with a bold tension statement "
                    "that pulls busy readers into the rest of the piece."
                ),
                "update_draft": True,
                "updated_title": title,
                "updated_markdown": updated_md,
                "change_summary": "Sharpened opening hook for higher reader retention",
                "updated_social": None,
            }

        # General editorial update reflecting the user's explicit instruction
        note_section = (
            f"\n## Editorial Spotlight: {instruction[:72].rstrip('.?')}\n\n"
            f"Building directly on your direction (*\"{instruction}\"*), here is how to apply this lens practically:\n\n"
            "- **Clarify the decision point**: Name the exact tradeoff readers face so the advice feels immediately relevant.\n"
            "- **Show the mechanism**: Pair every recommendation with one observable signal that proves it is working.\n"
            "- **Keep the momentum**: Tie this insight straight into the 30-day execution checklist so readers act, not just nod.\n"
        )
        anchor = "## Putting This Into Practice"
        if anchor in markdown:
            updated_md = markdown.replace(anchor, f"{note_section}\n{anchor}", 1)
        else:
            updated_md = markdown + "\n" + note_section

        return {
            "assistant_reply": (
                f"I updated the draft based on your note (\"{instruction[:120]}\") and saved a new version. "
                "Switch to **Gemini** or **OpenAI** in Settings whenever you want live LLM rewrites across the full article."
            ),
            "update_draft": True,
            "updated_title": title,
            "updated_markdown": updated_md,
            "change_summary": f"Chat refinement: {instruction[:64]}",
            "updated_social": None,
        }


def build_provider(
    *,
    provider_name: str,
    model: str = "",
    api_key: str = "",
    base_url: str = "",
) -> BaseLLMProvider:
    name = (provider_name or "demo").strip().lower()
    if name == "gemini":
        if api_key.strip():
            return GeminiProvider(api_key=api_key, model=model or "gemini-2.5-flash")
        raise LLMError(
            "Gemini provider selected but no GEMINI_API_KEY was provided. "
            "Add your key in Settings (or switch to Demo Studio Mode to test offline)."
        )
    if name == "openai":
        if api_key.strip():
            return OpenAICompatibleProvider(
                api_key=api_key,
                model=model or "gpt-4o-mini",
                base_url=base_url or "https://api.openai.com/v1",
            )
        raise LLMError(
            "OpenAI-compatible provider selected but no API key was provided. "
            "Add your key in Settings (or switch to Demo Studio Mode to test offline)."
        )
    return DemoStudioProvider(model=model or "demo-studio-v1")
