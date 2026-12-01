"""Editorial prompts and structured output contracts for each agent stage."""

from __future__ import annotations

import json
from typing import Any


EDITORIAL_ANTI_SLOP_RULES = """
Editorial Craft Standards (strictly enforce):
- NEVER open with clichés like "In today's fast-paced world", "In the ever-evolving landscape",
  "Have you ever wondered", or "Imagine a world where".
- Lead with a concrete tension, surprising observation, or sharp thesis.
- Prefer concrete examples, decision frameworks, and crisp tradeoffs over abstract hand-waving.
- Vary sentence length and paragraph rhythm. Keep paragraphs scannable (2-4 lines).
- Use Markdown intentionally: clear H2/H3 hierarchy, bullet lists with bold lead-ins,
  comparison tables or code/architecture blocks where genuinely useful, and blockquote callouts.
""".strip()


def strategist_prompts(brief: dict[str, Any], voice: dict[str, Any] | None) -> tuple[str, str]:
    system = (
        "You are Stage 1 (Editorial Strategist) of an Automated Blog Writer Agent. "
        "Your job is to transform a rough topic brief into a differentiated editorial strategy "
        "that maximizes reader value, clarity, and search discoverability. "
        "Return ONLY valid JSON matching the requested schema."
    )
    voice_text = (
        f"Voice Profile: {voice['name']} — {voice['guidelines']}"
        if voice
        else f"Tone: {brief.get('tone', '')}"
    )
    user = f"""
Analyze this blog brief and produce an editorial strategy JSON object:

Topic: {brief['topic']}
Target Audience: {brief['audience']}
Blog Format: {brief['blog_type']}
Target Length: {brief['target_words']} words
Voice & Tone: {voice_text}
Seed Keywords: {brief.get('keywords') or '(derive optimal keywords)'}
Author Notes / Source Material: {brief.get('notes') or '(none provided)'}

Return JSON with EXACT keys:
{{
  "working_title": "Compelling, specific headline",
  "core_thesis": "1-2 sentence sharp point of view this post proves",
  "audience_pain_points": ["3 specific reader frustrations or blind spots"],
  "differentiation_angle": "What makes this piece stand apart from generic blog posts",
  "primary_keyword": "Main search phrase",
  "secondary_keywords": ["4-6 semantically related terms"],
  "key_takeaways": ["3-5 concrete lessons readers walk away with"],
  "tone_guidance": "Specific stylistic cues for the writer"
}}
""".strip()
    return system, user


def architect_prompts(
    brief: dict[str, Any],
    strategy: dict[str, Any],
    voice: dict[str, Any] | None,
    feedback: str = "",
) -> tuple[str, str]:
    system = (
        "You are Stage 2 (Narrative & Outline Architect) of an Automated Blog Writer Agent. "
        "Design a high-retention blog blueprint with logical flow, concrete examples per section, "
        "and proportional word budgets. Return ONLY valid JSON."
    )
    feedback_block = f"\nAuthor Revision Feedback on Outline:\n{feedback}\n" if feedback else ""
    user = f"""
Create a detailed blog outline JSON based on this brief and strategy.

Topic: {brief['topic']}
Target Words: {brief['target_words']}
Audience: {brief['audience']}
Format: {brief['blog_type']}
Voice Guidelines: {voice['guidelines'] if voice else brief.get('tone', '')}
Author Notes: {brief.get('notes') or '(none)'}
{feedback_block}
Strategy JSON:
{json.dumps(strategy, indent=2)}

Return JSON with EXACT keys:
{{
  "title_options": ["3 distinct headline candidates (sharp, credible, clickable)"],
  "selected_title": "The strongest headline",
  "hook_strategy": "Exactly how the opening 2 paragraphs earn immediate attention",
  "sections": [
    {{
      "heading": "H2 section title",
      "goal": "What this section proves or teaches",
      "key_points": ["3-4 concrete points, examples, or data/framework elements"],
      "visual_or_callout": "Optional table, checklist, diagram, or callout quote to include",
      "word_budget": 250
    }}
  ],
  "closing_cta": "Actionable closing takeaway or next step for the reader"
}}
""".strip()
    return system, user


def writer_prompts(
    brief: dict[str, Any],
    strategy: dict[str, Any],
    outline: dict[str, Any],
    voice: dict[str, Any] | None,
) -> tuple[str, str]:
    system = (
        "You are Stage 3 (Senior Blog Writer) of an Automated Blog Writer Agent. "
        "Write an insightful, publication-ready blog post in clean Markdown. "
        f"{EDITORIAL_ANTI_SLOP_RULES}\n"
        "Output ONLY the blog post Markdown starting with `# <Title>` (no preamble or meta-commentary)."
    )
    user = f"""
Write the complete blog post following the strategy and approved outline below.

Target Word Count: ~{brief['target_words']} words
Target Audience: {brief['audience']}
Blog Format: {brief['blog_type']}
Voice Profile: {voice['name'] + ' — ' + voice['guidelines'] if voice else brief.get('tone', '')}
Author Reference Notes: {brief.get('notes') or '(none)'}

Editorial Strategy:
{json.dumps(strategy, indent=2)}

Approved Outline:
{json.dumps(outline, indent=2)}

Write the full Markdown blog post now. Ensure smooth transitions between sections, concrete examples,
at least one scannable framework/table or checklist where relevant, and a crisp closing section.
""".strip()
    return system, user


def critic_prompts(
    brief: dict[str, Any],
    strategy: dict[str, Any],
    draft_markdown: str,
    voice: dict[str, Any] | None,
) -> tuple[str, str]:
    system = (
        "You are Stage 4 (Editorial Quality Critic) of an Automated Blog Writer Agent. "
        "Audit the blog draft rigorously and score it honestly on 6 dimensions (0-100). "
        "Identify clichés, weak transitions, generic fluff, and missed opportunities. "
        "Return ONLY valid JSON."
    )
    user = f"""
Evaluate this blog draft against the brief, strategy, and voice guidelines.

Target Audience: {brief['audience']}
Target Words: {brief['target_words']}
Voice Guidelines: {voice['guidelines'] if voice else brief.get('tone', '')}
Primary Keyword: {strategy.get('primary_keyword', '')}

DRAFT MARKDOWN:
---
{draft_markdown}
---

Return JSON with EXACT keys:
{{
  "overall_score": 86,
  "dimensions": {{
    "hook_strength": {{"score": 85, "note": "Specific assessment"}},
    "depth_and_insight": {{"score": 84, "note": "Specific assessment"}},
    "structure_and_scannability": {{"score": 90, "note": "Specific assessment"}},
    "clarity_and_conciseness": {{"score": 86, "note": "Specific assessment"}},
    "audience_and_tone_fit": {{"score": 88, "note": "Specific assessment"}},
    "seo_and_discoverability": {{"score": 83, "note": "Specific assessment"}}
  }},
  "strengths": ["2-3 concrete strengths"],
  "revision_directives": ["3-5 specific, actionable edits the polisher must apply"],
  "cliches_detected": ["Any generic phrases or weak filler spotted, or empty list"]
}}
""".strip()
    return system, user


def editor_prompts(
    brief: dict[str, Any],
    strategy: dict[str, Any],
    draft_markdown: str,
    critique: dict[str, Any],
    voice: dict[str, Any] | None,
) -> tuple[str, str]:
    system = (
        "You are Stage 5 (Managing Editor & Distribution Packager) of an Automated Blog Writer Agent. "
        "Apply EVERY revision directive from the Editorial Critic to elevate the draft to publishable "
        "excellence, re-score the polished version honestly, and generate the complete SEO & social "
        "distribution kit. Return ONLY valid JSON."
    )
    user = f"""
Polish the draft below using the critic's directives and generate the publishing metadata kit.

Target Audience: {brief['audience']}
Voice Guidelines: {voice['guidelines'] if voice else brief.get('tone', '')}
Primary Keyword: {strategy.get('primary_keyword', '')}
Secondary Keywords: {', '.join(strategy.get('secondary_keywords', []))}

CRITIC REPORT:
{json.dumps(critique, indent=2)}

CURRENT DRAFT:
---
{draft_markdown}
---

Return JSON with EXACT keys:
{{
  "final_title": "Polished headline",
  "polished_markdown": "The COMPLETE polished Markdown blog post starting with `# <Title>`",
  "change_summary": "Concise 1-2 sentence summary of editorial improvements applied",
  "updated_quality": {{
    "overall_score": 92,
    "dimensions": {{
      "hook_strength": {{"score": 92, "note": "..."}},
      "depth_and_insight": {{"score": 91, "note": "..."}},
      "structure_and_scannability": {{"score": 94, "note": "..."}},
      "clarity_and_conciseness": {{"score": 92, "note": "..."}},
      "audience_and_tone_fit": {{"score": 93, "note": "..."}},
      "seo_and_discoverability": {{"score": 90, "note": "..."}}
    }},
    "strengths": ["..."],
    "revision_directives": ["Any minor optional polish remaining"],
    "cliches_detected": []
  }},
  "seo": {{
    "meta_title": "SEO title <= 60 chars",
    "meta_description": "Compelling meta description 140-160 chars",
    "slug": "url-friendly-slug",
    "tags": ["4-6 concise tags"],
    "estimated_read_minutes": 6
  }},
  "social": {{
    "linkedin_post": "Ready-to-publish LinkedIn post with hook, bullets, and discussion prompt",
    "x_thread_hook": "Punchy opening tweet + 2 follow-up bullets",
    "newsletter_tldr": "2-3 sentence newsletter teaser blurb"
  }}
}}
""".strip()
    return system, user


def chat_refiner_prompts(
    session: dict[str, Any],
    current_draft: dict[str, Any] | None,
    recent_messages: list[dict[str, Any]],
    user_instruction: str,
) -> tuple[str, str]:
    system = (
        "You are an interactive Blog Co-Editor Agent. The user is collaborating with you to refine, "
        "expand, restructure, or discuss their blog post. "
        f"{EDITORIAL_ANTI_SLOP_RULES}\n"
        "Return ONLY valid JSON with keys: `assistant_reply`, `update_draft` (boolean), "
        "`updated_title`, `updated_markdown` (full Markdown if update_draft is true, else empty string), "
        "`change_summary`, and optional `updated_social` (object or null)."
    )
    history_lines = []
    for m in recent_messages[-8:]:
        role = m["role"].upper()
        snippet = m["content"][:500]
        history_lines.append(f"{role}: {snippet}")
    history_text = "\n".join(history_lines) or "(no prior conversation)"

    draft_text = current_draft["markdown_content"] if current_draft else "(no draft yet)"
    draft_title = current_draft["title"] if current_draft else session["title"]

    user = f"""
Session Topic: {session['topic']}
Audience: {session['audience']}
Tone: {session['tone']}
Current Draft Title: {draft_title}

Recent Conversation History:
{history_text}

Current Draft Markdown:
---
{draft_text}
---

New User Instruction:
{user_instruction}

Respond conversationally in `assistant_reply` explaining what you changed (or answering their question).
If the user asked to edit, improve, rewrite, expand, shorten, or add content to the blog post,
set `update_draft: true` and provide the COMPLETE updated blog post in `updated_markdown`.
If they only asked a brainstorming/editorial question that doesn't require modifying the draft,
set `update_draft: false`.

Return valid JSON:
{{
  "assistant_reply": "Clear, helpful editorial explanation of changes or advice",
  "update_draft": true,
  "updated_title": "Title of updated draft",
  "updated_markdown": "Full updated markdown (when update_draft is true)",
  "change_summary": "Short changelog label for version history",
  "updated_social": null
}}
""".strip()
    return system, user
