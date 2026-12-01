"""Strict Pydantic v2 schemas enforcing ADK agent inputs, outputs, and tool contracts."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class BlogBriefInput(BaseModel):
    """Validated editorial brief input for launching a blog production workflow."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(..., min_length=3, max_length=300, description="Core blog topic or title idea.")
    audience: str = Field(
        default="Technical leaders and practitioners",
        min_length=2,
        max_length=200,
        description="Target reader persona.",
    )
    blog_type: str = Field(
        default="Thought Leadership",
        description="Editorial format (e.g., Thought Leadership, Technical Deep-Dive, Playbook).",
    )
    target_words: int = Field(
        default=1200,
        ge=300,
        le=5000,
        description="Desired word count for the finished blog post.",
    )
    keywords: str = Field(default="", description="Optional comma-separated seed SEO keywords.")
    notes: str = Field(default="", description="Optional author context, stories, or source notes.")


class EditorialStrategyOutput(BaseModel):
    """Stage 2 strict output schema for the ADK Editorial Strategist Agent."""

    working_title: str = Field(
        ..., min_length=5, description="Compelling, specific working headline."
    )
    core_thesis: str = Field(
        ..., min_length=15, description="1-2 sentence sharp point of view this post proves."
    )
    audience_pain_points: list[str] = Field(
        ..., min_length=1, description="Concrete reader frustrations or blind spots addressed."
    )
    differentiation_angle: str = Field(
        ..., min_length=10, description="What distinguishes this article from generic posts."
    )
    primary_keyword: str = Field(..., min_length=2, description="Primary SEO target phrase.")
    secondary_keywords: list[str] = Field(
        default_factory=list, description="4-6 semantically related SEO keywords."
    )
    key_takeaways: list[str] = Field(
        ..., min_length=1, description="3-5 actionable lessons readers walk away with."
    )
    tone_guidance: str = Field(..., description="Specific voice and stylistic cues for drafting.")


class OutlineSection(BaseModel):
    """Single H2 section specification inside a blog outline."""

    heading: str = Field(..., min_length=3, description="H2 heading for the section.")
    goal: str = Field(..., min_length=5, description="What this section proves or teaches.")
    key_points: list[str] = Field(
        ..., min_length=1, description="Concrete points, examples, or data elements."
    )
    visual_or_callout: str = Field(
        default="", description="Optional table, checklist, diagram, or blockquote callout."
    )
    word_budget: int = Field(default=250, ge=50, le=2000, description="Target words for this section.")


class BlogOutlineOutput(BaseModel):
    """Stage 3 strict output schema for the ADK Narrative & Outline Architect Agent."""

    title_options: list[str] = Field(
        ..., min_length=1, description="3 distinct headline candidates."
    )
    selected_title: str = Field(..., min_length=5, description="Recommended strongest headline.")
    hook_strategy: str = Field(
        ..., min_length=10, description="How the opening two paragraphs earn immediate attention."
    )
    sections: list[OutlineSection] = Field(
        ..., min_length=1, description="Ordered list of H2 section specifications."
    )
    closing_cta: str = Field(
        ..., min_length=5, description="Actionable closing takeaway or call-to-action."
    )


class DimensionScore(BaseModel):
    """Score and rationale for a single editorial rubric dimension."""

    score: int = Field(..., ge=0, le=100, description="Dimension score from 0 to 100.")
    note: str = Field(..., min_length=3, description="Concrete diagnostic explanation.")


class QualityDimensions(BaseModel):
    """Six-dimension editorial rubric scores."""

    hook_strength: DimensionScore
    depth_and_insight: DimensionScore
    structure_and_scannability: DimensionScore
    clarity_and_conciseness: DimensionScore
    audience_and_tone_fit: DimensionScore
    seo_and_discoverability: DimensionScore


class QualityCritiqueOutput(BaseModel):
    """Stage 5 strict output schema for the ADK Editorial Quality Critic Agent."""

    overall_score: int = Field(
        ..., ge=0, le=100, description="Composite editorial quality score from 0 to 100."
    )
    dimensions: QualityDimensions
    strengths: list[str] = Field(default_factory=list, description="Concrete article strengths.")
    revision_directives: list[str] = Field(
        default_factory=list, description="Specific actionable edits required for polish."
    )
    cliches_detected: list[str] = Field(
        default_factory=list, description="Any generic clichés or weak filler detected."
    )


class SeoMetadata(BaseModel):
    """Search engine optimization metadata for publishing."""

    meta_title: str = Field(..., min_length=5, max_length=120, description="SEO meta title (ideal <=60 chars).")
    meta_description: str = Field(
        ..., min_length=20, max_length=320, description="SEO meta description (ideal 120-160 chars)."
    )
    slug: str = Field(..., min_length=2, description="URL-friendly lowercase hyphenated slug.")
    tags: list[str] = Field(default_factory=list, description="4-6 topical publishing tags.")
    estimated_read_minutes: int = Field(default=5, ge=1, le=60, description="Estimated read time in minutes.")


class SocialDistributionKit(BaseModel):
    """Multi-channel social snippets derived from the blog post."""

    linkedin_post: str = Field(..., min_length=20, description="Ready-to-post LinkedIn update.")
    x_thread_hook: str = Field(..., min_length=15, description="Opening X/Twitter thread hook.")
    newsletter_tldr: str = Field(..., min_length=15, description="2-3 sentence newsletter blurb.")


class PolishedBlogBundleOutput(BaseModel):
    """Stage 6 strict output schema for the ADK Managing Editor & SEO Packager Agent."""

    final_title: str = Field(..., min_length=5, description="Final publication headline.")
    polished_markdown: str = Field(
        ..., min_length=50, description="Complete polished Markdown blog post starting with `# <Title>`."
    )
    change_summary: str = Field(
        ..., min_length=5, description="Concise changelog of editorial improvements applied."
    )
    updated_quality: QualityCritiqueOutput
    seo: SeoMetadata
    social: SocialDistributionKit


class ChatRefinementOutput(BaseModel):
    """Strict output schema for the interactive ADK Co-Editor Agent."""

    assistant_reply: str = Field(
        ..., min_length=3, description="Conversational explanation of edits or editorial advice."
    )
    update_draft: bool = Field(
        ..., description="True when `updated_markdown` contains a new draft revision."
    )
    updated_title: str = Field(default="", description="Updated draft title if `update_draft` is true.")
    updated_markdown: str = Field(
        default="", description="Complete updated Markdown post when `update_draft` is true."
    )
    change_summary: str = Field(
        default="", description="Short changelog label for version history."
    )
    updated_social: SocialDistributionKit | None = Field(
        default=None, description="Optional refreshed social distribution snippets."
    )


class ModelRoutingPolicy(BaseModel):
    """Explicit task-complexity routing policy mapping ADK stages to model tiers."""

    fast_model: str = Field(..., description="Low-latency model for search, planning, and interactive chat.")
    reasoning_model: str = Field(..., description="High-reasoning model for long-form writing, critique, and polish.")
    escalate_long_form_threshold: int = Field(
        default=1800,
        ge=600,
        description="Word count above which outline architecture escalates to the reasoning tier.",
    )
    stage_tiers: dict[str, Literal["fast", "reasoning"]] = Field(
        default_factory=lambda: {
            "research_agent": "fast",
            "strategist_agent": "fast",
            "architect_agent": "fast",
            "writer_agent": "reasoning",
            "critic_agent": "reasoning",
            "editor_agent": "reasoning",
            "chat_search_agent": "fast",
            "chat_editor_agent": "fast",
        }
    )

    @field_validator("fast_model", "reasoning_model")
    @classmethod
    def _non_empty_model(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("Model identifier cannot be empty.")
        return clean
