"""Google ADK multi-agent definitions & Workflow graphs with built-in Google Search grounding.

This module defines:
- Individual specialized ADK `LlmAgent` builders (`research_agent` with `google_search`,
  `strategist_agent`, `architect_agent`, `writer_agent`, `critic_agent`, `editor_agent`,
  plus interactive co-editor agents).
- Composable ADK `Workflow` graphs (`build_planning_workflow`, `build_production_workflow`,
  `build_full_blog_workflow`, `build_chat_refinement_workflow`).
- Canonical `root_agent` so this package also works directly with `adk web` and `adk run`.
"""

from __future__ import annotations

import os
from typing import Any, Callable

from google.adk import Event, Workflow
from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import google_search
from google.genai import types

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


def _json_config(temperature: float) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
    )


def create_research_agent(
    model: str | BaseLlm,
    *,
    enable_google_search: bool = True,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 1 ADK Agent equipped with Google ADK's built-in `google_search` tool."""
    return LlmAgent(
        name="research_agent",
        model=model,
        description="Researches up-to-date facts, trends, benchmarks, and sources using Google Search.",
        instruction=RESEARCH_AGENT_INSTRUCTION,
        tools=[google_search] if enable_google_search else [],
        generate_content_config=types.GenerateContentConfig(temperature=0.4),
        output_key="research_brief",
        before_agent_callback=before_callback,
    )


def create_strategist_agent(
    model: str | BaseLlm,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 2 ADK Agent that converts brief + web research into an editorial strategy."""
    return LlmAgent(
        name="strategist_agent",
        model=model,
        description="Synthesizes research into a differentiated blog thesis, angle, and SEO strategy.",
        instruction=STRATEGIST_AGENT_INSTRUCTION,
        generate_content_config=_json_config(0.65),
        output_key="strategy",
        before_agent_callback=before_callback,
    )


def create_architect_agent(
    model: str | BaseLlm,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 3 ADK Agent that architects title options, hook strategy, and section blueprint."""
    return LlmAgent(
        name="architect_agent",
        model=model,
        description="Designs a structured blog outline with headline options and section word budgets.",
        instruction=ARCHITECT_AGENT_INSTRUCTION,
        generate_content_config=_json_config(0.65),
        output_key="outline",
        before_agent_callback=before_callback,
    )


def create_writer_agent(
    model: str | BaseLlm,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 4 ADK Agent that writes the full publication-ready Markdown draft."""
    return LlmAgent(
        name="writer_agent",
        model=model,
        description="Writes a structured, grounded Markdown blog post from the approved outline.",
        instruction=WRITER_AGENT_INSTRUCTION,
        generate_content_config=types.GenerateContentConfig(temperature=0.72),
        output_key="draft_markdown",
        before_agent_callback=before_callback,
    )


def create_critic_agent(
    model: str | BaseLlm,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 5 ADK Agent that audits draft quality across 6 editorial dimensions."""
    return LlmAgent(
        name="critic_agent",
        model=model,
        description="Audits draft quality on a 6-dimension rubric and emits actionable revision directives.",
        instruction=CRITIC_AGENT_INSTRUCTION,
        generate_content_config=_json_config(0.3),
        output_key="critique",
        before_agent_callback=before_callback,
    )


def create_editor_agent(
    model: str | BaseLlm,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Stage 6 ADK Agent that polishes the draft and builds the SEO + social distribution kit."""
    return LlmAgent(
        name="editor_agent",
        model=model,
        description="Polishes the draft applying critic directives and produces SEO/social metadata.",
        instruction=EDITOR_AGENT_INSTRUCTION,
        generate_content_config=_json_config(0.55),
        output_key="polished_bundle",
        before_agent_callback=before_callback,
    )


def create_chat_search_agent(
    model: str | BaseLlm,
    *,
    enable_google_search: bool = True,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Interactive Co-Editor sub-agent that queries Google Search for fresh facts during refinement."""
    return LlmAgent(
        name="chat_search_agent",
        model=model,
        description="Runs targeted Google Search lookups to support interactive blog revisions.",
        instruction=CHAT_SEARCH_AGENT_INSTRUCTION,
        tools=[google_search] if enable_google_search else [],
        generate_content_config=types.GenerateContentConfig(temperature=0.35),
        output_key="chat_research",
        before_agent_callback=before_callback,
    )


def create_chat_editor_agent(
    model: str | BaseLlm,
    *,
    before_callback: Callable[..., Any] | None = None,
) -> LlmAgent:
    """Interactive Co-Editor agent that updates the blog draft and replies to the author."""
    return LlmAgent(
        name="chat_editor_agent",
        model=model,
        description="Refines and co-edits the blog draft conversationally based on author instructions.",
        instruction=CHAT_EDITOR_AGENT_INSTRUCTION,
        generate_content_config=_json_config(0.6),
        output_key="chat_result",
        before_agent_callback=before_callback,
    )


def build_planning_workflow(
    model: str | BaseLlm,
    *,
    enable_google_search: bool = True,
    before_callback: Callable[..., Any] | None = None,
) -> Workflow:
    """ADK Workflow for Stages 1-3: Web Research (Google Search) -> Strategist -> Outline Architect."""
    research = create_research_agent(
        model, enable_google_search=enable_google_search, before_callback=before_callback
    )
    strategist = create_strategist_agent(model, before_callback=before_callback)
    architect = create_architect_agent(model, before_callback=before_callback)
    return Workflow(
        name="blog_planning_workflow",
        description="Researches the topic with Google Search, crafts strategy, and designs the blog outline.",
        edges=[("START", research, strategist, architect)],
    )


def build_production_workflow(
    model: str | BaseLlm,
    *,
    include_outline_revision: bool = False,
    before_callback: Callable[..., Any] | None = None,
) -> Workflow:
    """ADK Workflow for Stages 4-6: (Optional Outline Revision ->) Writer -> Critic -> Editor."""
    writer = create_writer_agent(model, before_callback=before_callback)
    critic = create_critic_agent(model, before_callback=before_callback)
    editor = create_editor_agent(model, before_callback=before_callback)
    if include_outline_revision:
        architect = create_architect_agent(model, before_callback=before_callback)
        edges = [("START", architect, writer, critic, editor)]
    else:
        edges = [("START", writer, critic, editor)]
    return Workflow(
        name="blog_production_workflow",
        description="Drafts the full blog post, runs 6-dimension quality critique, and polishes with SEO kit.",
        edges=edges,
    )


def build_full_blog_workflow(
    model: str | BaseLlm,
    *,
    enable_google_search: bool = True,
    before_callback: Callable[..., Any] | None = None,
) -> Workflow:
    """Complete 6-stage ADK Workflow from Google Search research to polished SEO-ready blog."""
    research = create_research_agent(
        model, enable_google_search=enable_google_search, before_callback=before_callback
    )
    strategist = create_strategist_agent(model, before_callback=before_callback)
    architect = create_architect_agent(model, before_callback=before_callback)
    writer = create_writer_agent(model, before_callback=before_callback)
    critic = create_critic_agent(model, before_callback=before_callback)
    editor = create_editor_agent(model, before_callback=before_callback)
    return Workflow(
        name="automated_blog_writer_workflow",
        description=(
            "End-to-end 6-stage Automated Blog Writer workflow powered by Google ADK "
            "with live Google Search grounding."
        ),
        edges=[("START", research, strategist, architect, writer, critic, editor)],
    )


def should_use_chat_search(instruction: str, force_search: bool = False) -> bool:
    """Decide whether an interactive chat turn should invoke the Google Search sub-agent."""
    if force_search:
        return True
    lower = (instruction or "").lower()
    return any(kw in lower for kw in SEARCH_TRIGGER_KEYWORDS)


def build_chat_refinement_workflow(
    model: str | BaseLlm,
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
    topic = (node_input or "").strip() or "Building Reliable Multi-Agent AI Workflows"
    defaults = {
        "topic": topic,
        "audience": "Engineering leaders, architects, and technical practitioners",
        "blog_type": "Thought Leadership",
        "target_words": 1200,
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
    model_id = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    research = create_research_agent(model_id, enable_google_search=True)
    strategist = create_strategist_agent(model_id)
    architect = create_architect_agent(model_id)
    writer = create_writer_agent(model_id)
    critic = create_critic_agent(model_id)
    editor = create_editor_agent(model_id)
    return Workflow(
        name="automated_blog_writer_agent",
        description=(
            "Automated Blog Writer Agent built with Google ADK: runs Google Search research, "
            "editorial strategy, outlining, long-form writing, 6-dimension quality critique, and SEO polish."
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
            )
        ],
    )


root_agent = _create_default_root_agent()
