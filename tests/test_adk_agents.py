"""Unit tests verifying Google ADK agents, google_search tool binding, Workflow graphs & routing."""

from __future__ import annotations

import asyncio
import unittest

from google.adk import Runner, Workflow
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
from google.adk.tools.google_search_tool import GoogleSearchTool
from google.genai import types

from blog_agent import agent as blog_agent_module
from blog_agent.agent import (
    build_chat_refinement_workflow,
    build_full_blog_workflow,
    create_chat_search_agent,
    create_research_agent,
    should_use_chat_search,
)
from blog_agent.llm import DemoStudioAdkLlm, extract_grounding_metadata


class TestGoogleAdkAgents(unittest.TestCase):
    def test_root_agent_exposed_for_adk_cli(self) -> None:
        self.assertIsInstance(blog_agent_module.root_agent, Workflow)
        self.assertEqual(blog_agent_module.root_agent.name, "automated_blog_writer_agent")

    def test_research_agents_use_google_search_tool(self) -> None:
        model = DemoStudioAdkLlm()
        research = create_research_agent(model, enable_google_search=True)
        chat_search = create_chat_search_agent(model, enable_google_search=True)

        self.assertTrue(any(isinstance(t, GoogleSearchTool) for t in research.tools))
        self.assertIn(google_search, research.tools)
        self.assertTrue(any(isinstance(t, GoogleSearchTool) for t in chat_search.tools))

    def test_full_adk_workflow_runs_google_search_and_captures_grounding(self) -> None:
        async def _run() -> tuple[list[str], dict]:
            model = DemoStudioAdkLlm()
            wf = build_full_blog_workflow(model, enable_google_search=True)
            svc = InMemorySessionService()
            session = await svc.create_session(
                app_name="test_adk_wf",
                user_id="tester",
                state={
                    "topic": "Scaling Multi-Agent Systems with Google ADK",
                    "audience": "Cloud Architects",
                    "blog_type": "Technical Deep-Dive",
                    "target_words": 1000,
                    "voice_guidelines": "Clear, rigorous, and grounded.",
                    "keywords": "google adk, multi-agent",
                    "notes": "",
                    "outline_feedback": "",
                },
            )
            runner = Runner(agent=wf, app_name="test_adk_wf", session_service=svc)
            msg = types.Content(role="user", parts=[types.Part.from_text(text="Run full blog workflow")])

            visited_nodes: list[str] = []
            captured_grounding: dict = {"search_queries": [], "sources": []}
            async for ev in runner.run_async(
                user_id="tester", session_id=session.id, new_message=msg
            ):
                if ev.node_info and ev.node_info.path:
                    leaf = ev.node_info.path.split("/")[-1].split("@")[0]
                    if leaf not in visited_nodes:
                        visited_nodes.append(leaf)
                gm = extract_grounding_metadata(getattr(ev, "grounding_metadata", None))
                if gm["sources"]:
                    captured_grounding = gm
            return visited_nodes, captured_grounding

        nodes, grounding = asyncio.run(_run())
        self.assertEqual(
            nodes,
            [
                "research_agent",
                "strategist_agent",
                "architect_agent",
                "writer_agent",
                "critic_agent",
                "editor_agent",
                "verify_seo_compliance_node",
            ],
        )
        self.assertGreaterEqual(len(grounding["search_queries"]), 1)
        self.assertGreaterEqual(len(grounding["sources"]), 1)

    def test_chat_workflow_conditional_google_search_routing(self) -> None:
        self.assertTrue(should_use_chat_search("Search for latest 2026 benchmarks"))
        self.assertFalse(should_use_chat_search("Make paragraph 2 shorter"))
        self.assertTrue(should_use_chat_search("Make paragraph 2 shorter", force_search=True))

        async def _run_chat(instruction: str, force: bool) -> list[str]:
            model = DemoStudioAdkLlm()
            wf = build_chat_refinement_workflow(model, enable_google_search=True)
            svc = InMemorySessionService()
            session = await svc.create_session(
                app_name="test_chat_route",
                user_id="tester",
                state={
                    "topic": "Cloud FinOps",
                    "audience": "CTOs",
                    "voice_guidelines": "Crisp executive tone",
                    "current_title": "Cloud FinOps",
                    "draft_markdown": "# Cloud FinOps\n\nInitial body.\n\n## Putting This Into Practice\n\nNext steps.",
                    "chat_history": "",
                    "user_instruction": instruction,
                    "force_web_search": force,
                    "chat_research": "",
                },
            )
            runner = Runner(agent=wf, app_name="test_chat_route", session_service=svc)
            msg = types.Content(role="user", parts=[types.Part.from_text(text=instruction)])
            leaves: list[str] = []
            async for ev in runner.run_async(
                user_id="tester", session_id=session.id, new_message=msg
            ):
                if ev.node_info and ev.node_info.path:
                    leaf = ev.node_info.path.split("/")[-1].split("@")[0]
                    if leaf not in leaves:
                        leaves.append(leaf)
            return leaves

        search_path = asyncio.run(_run_chat("Add latest 2026 benchmarks", False))
        self.assertIn("chat_search_agent", search_path)
        self.assertIn("chat_editor_agent", search_path)

        direct_path = asyncio.run(_run_chat("Make the opening punchier", False))
        self.assertNotIn("chat_search_agent", direct_path)
        self.assertIn("chat_editor_agent", direct_path)


if __name__ == "__main__":
    unittest.main()
