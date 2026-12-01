"""Google ADK multi-agent definitions & Workflow graphs with Pydantic schemas, custom tools & tiered routing.

Architecture highlights:
- Strict Pydantic v2 `output_schema` enforcement on all structured ADK agents.
- Built-in `google_search` grounding tool on dedicated web research agents.
- Custom domain ADK tools (`get_voice_profile_guidelines`, `search_past_blog_sessions`,
  `analyze_blog_draft_metrics`, `save_editorial_artifact`, `check_seo_metadata_compliance`)
  with guided error handling.
- Strategic tiered model routing (`fast` tier for search/planning/chat; `reasoning` tier
  for long-form writing, analytical critique, and editorial polish, with dynamic escalation).
- Canonical `root_agent` discoverable by `adk web` and `adk run`.
"""

from __future__ import annotations

import os
from typing import Any, Callable

from google.adk import Event, Workflow
from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import google_search
from google.genai import types

from blog_agent.llm import RoutedModelBundle
from blog_agent.observability import get_logger, redact_pii
from blog_agent.prompts import (
    ARCHITECT_AGENT_INSTRUCTION,
    CHAT_EDITOR_AGENT_INSTRUCTION,
    CHAT_SEARCH_AGENT_INSTRUCTION,
    CRITIC_AGENT_INSTRUCTION,
    EDITOR_AGENT_INSTRUCTION,
    RESEARCH_AGENT_INSTRUCTION,
    STRATEGIST_AGENT_INSTRUCTION,
    WRITER_AGENT_INSTRUCTION,
)
from blog_agent.schemas import (
    BlogOutlineOutput,
    ChatRefinementOutput,
    EditorialStrategyOutput,
    PolishedBlogBundleOutput,
    QualityCritiqueOutput,
)
from blog_agent.tools import (
    analyze_blog_draft_metrics,
    check_seo_metadata_compliance,
    get_voice_profile_guidelines,
    save_editorial_artifact,
    search_past_blog_sessions,
)

logger = get_logger(__name__)

CUSTOM_WRITER_TOOLS = [
    get_voice_profile_guidelines,
    search_past_blog_sessions,
    analyze_blog_draft_metrics,
    save_editorial_artifact,
]

ALL_CUSTOM_TOOLS = [
    get_voice_profile_guidelines,
    search_past_blog_sessions,
    analyze_blog_draft_metrics,
    check_seo_metadata_compliance,
    save_editorial_artifact,
]

SEARCH_TRIGGER_KEYWORDS = (
    "search",
    "google",
    "latest",
    "recent",
    "2025",
    "2026",
    "current",
    "statistic",
    "stats",
    "benchmark",
    "research",
    "cite",
    "source",
    "trend",
    "news",
    "fact check",
    "fact-check",
    "verify",
    "real-world data",
)


def _select_model(
    model_or_bundle: str | BaseLlm | RoutedModelBundle,
    agent_name: str,
    *,
    target_words: int = 1200,
    blog_type: str = "",
) -> str | BaseLlm:
    if isinstance(model_or_bundle, RoutedModelBundle):
        selected, tier = model_or_bundle.model_for_stage(
            agent_name, target_words=target_words, blog_type=blog_type
        )
        logger.debug(
            "Routed ADK agent to model tier",
            extra={"agent": agent_name, "tier": tier, "model": selected.model},
        )
        return selected
    return model_or_bundle


def _pii_safe_after_tool_callback(
    tool: Any, args: dict[str, Any], tool_context: Any, tool_response: dict[str, Any]
) -> dict[str, Any] | None:
    """Log structured PII-redacted telemetry for every custom ADK tool execution."""
    tool_name = getattr(tool, "name", str(tool))
    status = tool_response.get("status", "ok") if isinstance(tool_response, dict) else "ok"
    logger.info(
        "Custom ADK tool completed",
        extra={
            "tool": tool_name,
            "tool_status": status,
            "error_code": tool_response.get("error_code") if isinstance(tool_response, dict) else None,
        },
    )
    return None


def create_research_agent(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    enable_google_search: bool = True,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 1 ADK Agent (fast tier) equipped with Google ADK's built-in `google_search` tool."""
    resolved_model = _select_model(model, "research_agent")
    return LlmAgent(
        name="research_agent",
        model=resolved_model,
        description="Researches up-to-date facts, trends, benchmarks, and sources using Google Search.",
        instruction=RESEARCH_AGENT_INSTRUCTION,
        tools=[google_search] if enable_google_search else [],
        generate_content_config=types.GenerateContentConfig(temperature=0.4),
        output_key="research_brief",
        before_agent_callback=before_callback,
    )


def create_strategist_agent(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 2 ADK Agent (fast tier) with strict `EditorialStrategyOutput` Pydantic schema."""
    resolved_model = _select_model(model, "strategist_agent")
    return LlmAgent(
        name="strategist_agent",
        model=resolved_model,
        description="Synthesizes research into a schema-validated blog thesis, angle, and SEO strategy.",
        instruction=STRATEGIST_AGENT_INSTRUCTION,
        output_schema=EditorialStrategyOutput,
        generate_content_config=types.GenerateContentConfig(temperature=0.65),
        output_key="strategy",
        before_agent_callback=before_callback,
    )


def create_architect_agent(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    target_words: int = 1200,
    blog_type: str = "",
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 3 ADK Agent (fast tier, escalating to reasoning for deep/long-form posts) with `BlogOutlineOutput`."""
    resolved_model = _select_model(
        model, "architect_agent", target_words=target_words, blog_type=blog_type
    )
    return LlmAgent(
        name="architect_agent",
        model=resolved_model,
        description="Designs a schema-validated blog outline with headline options and section word budgets.",
        instruction=ARCHITECT_AGENT_INSTRUCTION,
        output_schema=BlogOutlineOutput,
        generate_content_config=types.GenerateContentConfig(temperature=0.65),
        output_key="outline",
        before_agent_callback=before_callback,
    )


def create_writer_agent(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 4 ADK Agent (reasoning tier) equipped with custom editorial analysis & library tools."""
    resolved_model = _select_model(model, "writer_agent")
    return LlmAgent(
        name="writer_agent",
        model=resolved_model,
        description="Writes a structured, grounded Markdown blog post using custom editorial & metrics tools.",
        instruction=WRITER_AGENT_INSTRUCTION,
        tools=list(CUSTOM_WRITER_TOOLS),
        generate_content_config=types.GenerateContentConfig(temperature=0.72),
        output_key="draft_markdown",
        before_agent_callback=before_callback,
        after_tool_callback=_pii_safe_after_tool_callback,
    )


def create_critic_agent(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 5 ADK Agent (reasoning tier) with strict `QualityCritiqueOutput` Pydantic schema."""
    resolved_model = _select_model(model, "critic_agent")
    return LlmAgent(
        name="critic_agent",
        model=resolved_model,
        description="Audits draft quality on a schema-validated 6-dimension rubric with revision directives.",
        instruction=CRITIC_AGENT_INSTRUCTION,
        output_schema=QualityCritiqueOutput,
        generate_content_config=types.GenerateContentConfig(temperature=0.3),
        output_key="critique",
        before_agent_callback=before_callback,
    )


def create_editor_agent(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 6 ADK Agent (reasoning tier) with strict `PolishedBlogBundleOutput` Pydantic schema."""
    resolved_model = _select_model(model, "editor_agent")
    return LlmAgent(
        name="editor_agent",
        model=resolved_model,
        description="Polishes the draft applying critic directives and produces schema-validated SEO/social kit.",
        instruction=EDITOR_AGENT_INSTRUCTION,
        output_schema=PolishedBlogBundleOutput,
        generate_content_config=types.GenerateContentConfig(temperature=0.55),
        output_key="polished_bundle",
        before_agent_callback=before_callback,
    )


def create_chat_search_agent(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    enable_google_search: bool = True,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Interactive Co-Editor sub-agent (fast tier) that queries Google Search for fresh facts."""
    resolved_model = _select_model(model, "chat_search_agent")
    return LlmAgent(
        name="chat_search_agent",
        model=resolved_model,
        description="Runs targeted Google Search lookups to support interactive blog revisions.",
        instruction=CHAT_SEARCH_AGENT_INSTRUCTION,
        tools=[google_search] if enable_google_search else [],
        generate_content_config=types.GenerateContentConfig(temperature=0.35),
        output_key="chat_research",
        before_agent_callback=before_callback,
    )


def create_chat_editor_agent(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Interactive Co-Editor agent (fast tier) with strict `ChatRefinementOutput` Pydantic schema."""
    resolved_model = _select_model(model, "chat_editor_agent")
    return LlmAgent(
        name="chat_editor_agent",
        model=resolved_model,
        description="Refines and co-edits the blog draft conversationally with strict schema output.",
        instruction=CHAT_EDITOR_AGENT_INSTRUCTION,
        output_schema=ChatRefinementOutput,
        generate_content_config=types.GenerateContentConfig(temperature=0.6),
        output_key="chat_result",
        before_agent_callback=before_callback,
    )


def verify_seo_compliance_node(ctx: Any, node_input: Any) -> Event:
    """Deterministic ADK FunctionNode invoking `check_seo_metadata_compliance` on Stage 6 output."""
    bundle = ctx.state.get("polished_bundle") or {}
    if isinstance(bundle, str):
        return Event(output=bundle)
    seo = bundle.get("seo") or {}
    strategy = ctx.state.get("strategy") or {}
    primary_kw = (
        strategy.get("primary_keyword", "") if isinstance(strategy, dict) else ""
    ) or str(ctx.state.get("topic", ""))
    compliance = check_seo_metadata_compliance(
        meta_title=str(seo.get("meta_title", "")),
        meta_description=str(seo.get("meta_description", "")),
        slug=str(seo.get("slug", "")),
        primary_keyword=primary_kw,
    )
    return Event(output=bundle, state={"seo_compliance": compliance})


def build_planning_workflow(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    enable_google_search: bool = True,
    target_words: int = 1200,
    blog_type: str = "",
    before_callback: Callable[..., Any] | None = None,
) -> Workflow:
    """ADK Workflow for Stages 1-3: Web Research (Google Search) -> Strategist -> Outline Architect."""
    research = create_research_agent(
        model, enable_google_search=enable_google_search, before_callback=before_callback
    )
    strategist = create_strategist_agent(model, before_callback=before_callback)
    architect = create_architect_agent(
        model,
        target_words=target_words,
        blog_type=blog_type,
        before_callback=before_callback,
    )
    return Workflow(
        name="blog_planning_workflow",
        description="Researches the topic with Google Search, crafts strategy, and designs the blog outline.",
        edges=[("START", research, strategist, architect)],
    )


def build_production_workflow(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    include_outline_revision: bool = False,
    target_words: int = 1200,
    blog_type: str = "",
    before_callback: Callable[..., Any] | None = None,
) -> Workflow:
    """ADK Workflow for Stages 4-6: (Optional Outline Revision ->) Writer -> Critic -> Editor -> SEO Check."""
    writer = create_writer_agent(model, before_callback=before_callback)
    critic = create_critic_agent(model, before_callback=before_callback)
    editor = create_editor_agent(model, before_callback=before_callback)
    if include_outline_revision:
        architect = create_architect_agent(
            model,
            target_words=target_words,
            blog_type=blog_type,
            before_callback=before_callback,
        )
        edges = [("START", architect, writer, critic, editor, verify_seo_compliance_node)]
    else:
        edges = [("START", writer, critic, editor, verify_seo_compliance_node)]
    return Workflow(
        name="blog_production_workflow",
        description="Drafts the full blog post with custom tools, runs 6-dimension critique, polishes & validates SEO.",
        edges=edges,
    )


def build_full_blog_workflow(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    enable_google_search: bool = True,
    target_words: int = 1200,
    blog_type: str = "",
    before_callback: Callable[..., Any] | None = None,
) -> Workflow:
    """Complete 6-stage ADK Workflow from Google Search research to schema-validated polished blog."""
    research = create_research_agent(
        model, enable_google_search=enable_google_search, before_callback=before_callback
    )
    strategist = create_strategist_agent(model, before_callback=before_callback)
    architect = create_architect_agent(
        model,
        target_words=target_words,
        blog_type=blog_type,
        before_callback=before_callback,
    )
    writer = create_writer_agent(model, before_callback=before_callback)
    critic = create_critic_agent(model, before_callback=before_callback)
    editor = create_editor_agent(model, before_callback=before_callback)
    return Workflow(
        name="automated_blog_writer_workflow",
        description=(
            "End-to-end 6-stage Automated Blog Writer workflow powered by Google ADK "
            "with Google Search grounding, custom tools, Pydantic schemas, and strategic model routing."
        ),
        edges=[
            (
                "START",
                research,
                strategist,
                architect,
                writer,
                critic,
                editor,
                verify_seo_compliance_node,
            )
        ],
    )


def should_use_chat_search(instruction: str, force_search: bool = False) -> bool:
    """Decide whether an interactive chat turn should invoke the Google Search sub-agent."""
    if force_search:
        return True
    lower = (instruction or "").lower()
    return any(kw in lower for kw in SEARCH_TRIGGER_KEYWORDS)


def build_chat_refinement_workflow(
    model: str | BaseLlm | RoutedModelBundle,
    *,
    enable_google_search: bool = True,
    before_callback: Callable[..., Any] | None = None,
) -> Workflow:
    """Conditionally routed ADK Workflow for interactive co-editing with optional Google Search."""

    def route_chat_request(ctx: Any, node_input: str) -> Event:
        use_search = enable_google_search and should_use_chat_search(
            str(ctx.state.get("user_instruction") or node_input),
            force_search=bool(ctx.state.get("force_web_search", False)),
        )
        return Event(output=node_input, route="search" if use_search else "direct")

    chat_search = create_chat_search_agent(
        model, enable_google_search=enable_google_search, before_callback=before_callback
    )
    chat_editor = create_chat_editor_agent(model, before_callback=before_callback)
    return Workflow(
        name="blog_chat_refinement_workflow",
        description="Routes interactive co-editing either through Google Search fact-finding or direct editing.",
        edges=[
            ("START", route_chat_request),
            (route_chat_request, {"search": chat_search, "direct": chat_editor}),
            (chat_search, chat_editor),
        ],
    )


# ----------------------------------------------------------------------
# Canonical `root_agent` for `adk web` and `adk run blog_agent`
# ----------------------------------------------------------------------
def _seed_brief_from_cli_message(ctx: Any, node_input: str) -> Event:
    """Populates default blog brief state keys when invoked directly via `adk web` or `adk run`."""
    topic = redact_pii((node_input or "").strip()) or "Building Reliable Multi-Agent AI Workflows"
    defaults = {
        "topic": topic,
        "audience": "Engineering leaders, architects, and technical practitioners",
        "blog_type": "Thought Leadership",
        "target_words": 1200,
        "voice_profile_id": "executive-thought-leader",
        "voice_guidelines": (
            "Lead with a sharp thesis backed by live web evidence. Avoid clichés, keep paragraphs "
            "scannable, include concrete frameworks or tables, and end with clear actions."
        ),
        "keywords": "",
        "notes": "",
        "outline_feedback": "",
    }
    updates = {k: v for k, v in defaults.items() if k not in ctx.state or not ctx.state[k]}
    return Event(
        message=f"Starting 6-stage Google ADK Blog Writer pipeline (with Google Search) for: {topic}",
        output=topic,
        state=updates,
    )


def _create_default_root_agent() -> Workflow:
    fast_model_id = (
        os.environ.get("GEMINI_FAST_MODEL", "").strip()
        or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash"
    )
    reasoning_model_id = (
        os.environ.get("GEMINI_REASONING_MODEL", "gemini-2.5-pro").strip() or "gemini-2.5-pro"
    )
    research = create_research_agent(fast_model_id, enable_google_search=True)
    strategist = create_strategist_agent(fast_model_id)
    architect = create_architect_agent(fast_model_id)
    writer = create_writer_agent(reasoning_model_id)
    critic = create_critic_agent(reasoning_model_id)
    editor = create_editor_agent(reasoning_model_id)
    return Workflow(
        name="automated_blog_writer_agent",
        description=(
            "Automated Blog Writer Agent built with Google ADK: strategic model routing "
            "(Flash for research/planning, Pro for writing/critique/polish), Google Search grounding, "
            "custom editorial tools, and strict Pydantic output schemas."
        ),
        edges=[
            (
                "START",
                _seed_brief_from_cli_message,
                research,
                strategist,
                architect,
                writer,
                critic,
                editor,
                verify_seo_compliance_node,
            )
        ],
    )


root_agent = _create_default_root_agent()
