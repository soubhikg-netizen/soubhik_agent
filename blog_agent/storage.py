"""SQLite persistence layer for blog sessions, ADK events, Google Search citations, runs, drafts & voices."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator
import uuid


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


DEFAULT_VOICE_PROFILES: list[dict[str, str]] = [
    {
        "id": "executive-thought-leader",
        "name": "Executive Thought Leader",
        "description": "Sharp, strategic point-of-view written for senior leaders and decision-makers.",
        "guidelines": (
            "Lead with a clear contrarian or strategic thesis in the first two paragraphs. "
            "Anchor every section in business outcomes, operating tradeoffs, and concrete verified evidence. "
            "Avoid buzzword fluff, throat-clearing intros, and generic 'in today's fast-paced world' openings. "
            "Use crisp short paragraphs, bold scannable takeaways, and end with 3 concrete actions."
        ),
    },
    {
        "id": "technical-architect",
        "name": "Technical Deep-Dive Architect",
        "description": "Rigorous, practical engineering breakdown with architecture patterns and tradeoffs.",
        "guidelines": (
            "Write for experienced engineers and architects. Explain why a pattern works, when it fails, "
            "and what tradeoffs matter in production. Include structured comparison tables, concrete workflows, "
            "or pseudocode/architecture blocks where helpful. Prioritize clarity and verifiable facts over hype."
        ),
    },
    {
        "id": "pragmatic-playbook",
        "name": "Pragmatic Step-by-Step Playbook",
        "description": "Actionable how-to guide with checklists, templates, and repeatable steps.",
        "guidelines": (
            "Optimize for immediate execution. Break complex workflows into numbered phases with clear "
            "inputs, outputs, pitfalls to avoid, and ready-to-use checklists. Keep sentences active and direct."
        ),
    },
    {
        "id": "conversational-storyteller",
        "name": "Conversational Storyteller",
        "description": "Warm, human, narrative-driven essay that hooks readers with lived experience.",
        "guidelines": (
            "Open with a vivid scene, tension, or relatable moment before zooming out to the broader lesson. "
            "Vary sentence rhythm so the prose feels spoken rather than corporate. Connect insights back to "
            "the reader's day-to-day reality."
        ),
    },
]


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS voice_profiles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    guidelines TEXT NOT NULL DEFAULT '',
    is_default INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    topic TEXT NOT NULL,
    audience TEXT NOT NULL DEFAULT 'Technical leaders and practitioners',
    blog_type TEXT NOT NULL DEFAULT 'Thought Leadership',
    tone TEXT NOT NULL DEFAULT 'Clear, authoritative, and practical',
    voice_profile_id TEXT REFERENCES voice_profiles(id) ON DELETE SET NULL,
    target_words INTEGER NOT NULL DEFAULT 1200,
    keywords TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    pause_for_outline INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'idle',
    current_stage TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT 'demo',
    model TEXT NOT NULL DEFAULT 'gemini-2.5-flash-demo-studio',
    quality_score INTEGER,
    research_json TEXT,
    strategy_json TEXT,
    outline_json TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    agent_stage TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS agent_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    input_summary TEXT NOT NULL DEFAULT '',
    output_json TEXT NOT NULL DEFAULT '{}',
    grounding_json TEXT NOT NULL DEFAULT '{}',
    provider TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    model_tier TEXT NOT NULL DEFAULT 'fast',
    trace_id TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_session ON agent_runs(session_id, id);

CREATE TABLE IF NOT EXISTS adk_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    invocation_id TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    node_path TEXT NOT NULL DEFAULT '',
    text_preview TEXT NOT NULL DEFAULT '',
    grounding_json TEXT NOT NULL DEFAULT '{}',
    usage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_adk_events_session ON adk_events(session_id, id);

CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    title TEXT NOT NULL,
    markdown_content TEXT NOT NULL,
    seo_json TEXT NOT NULL DEFAULT '{}',
    social_json TEXT NOT NULL DEFAULT '{}',
    quality_json TEXT NOT NULL DEFAULT '{}',
    word_count INTEGER NOT NULL DEFAULT 0,
    change_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(session_id, version)
);

CREATE INDEX IF NOT EXISTS idx_drafts_session ON drafts(session_id, version);

CREATE TABLE IF NOT EXISTS batch_jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    total_items INTEGER NOT NULL DEFAULT 0,
    completed_items INTEGER NOT NULL DEFAULT 0,
    failed_items INTEGER NOT NULL DEFAULT 0,
    session_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _loads_safe(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return fallback


def _count_words(text: str) -> int:
    return len([w for w in text.split() if w.strip()])


class BlogStorage:
    """Thread-safe SQLite store for all blog sessions, ADK events, search sources, and interactions."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._initialize()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def _ensure_column(
        self, conn: sqlite3.Connection, table: str, column: str, definition: str
    ) -> None:
        cols = {
            r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _initialize(self) -> None:
        with self._tx() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe schema migrations for DBs created before Google ADK / observability upgrades
            self._ensure_column(conn, "sessions", "research_json", "TEXT")
            self._ensure_column(
                conn, "agent_runs", "grounding_json", "TEXT NOT NULL DEFAULT '{}'"
            )
            self._ensure_column(
                conn, "agent_runs", "model_tier", "TEXT NOT NULL DEFAULT 'fast'"
            )
            self._ensure_column(
                conn, "agent_runs", "trace_id", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "agent_runs", "tool_calls_json", "TEXT NOT NULL DEFAULT '[]'"
            )
            now = utc_now()
            for idx, profile in enumerate(DEFAULT_VOICE_PROFILES):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO voice_profiles
                        (id, name, description, guidelines, is_default, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        profile["id"],
                        profile["name"],
                        profile["description"],
                        profile["guidelines"],
                        1 if idx == 0 else 0,
                        now,
                        now,
                    ),
                )

    # ------------------------------------------------------------------
    # Voice Profiles
    # ------------------------------------------------------------------
    def list_voice_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM voice_profiles ORDER BY is_default DESC, name ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_voice_profile(self, profile_id: str | None) -> dict[str, Any] | None:
        if not profile_id:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM voice_profiles WHERE id = ?", (profile_id,)
            ).fetchone()
        return dict(row) if row else None

    def create_voice_profile(
        self, name: str, description: str, guidelines: str
    ) -> dict[str, Any]:
        slug = (
            "".join(ch.lower() if ch.isalnum() else "-" for ch in name.strip()).strip("-")
            or f"voice-{uuid.uuid4().hex[:6]}"
        )
        profile_id = f"{slug}-{uuid.uuid4().hex[:4]}"
        now = utc_now()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO voice_profiles
                    (id, name, description, guidelines, is_default, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, ?, ?)
                """,
                (profile_id, name.strip(), description.strip(), guidelines.strip(), now, now),
            )
        return self.get_voice_profile(profile_id)  # type: ignore[return-value]

    def delete_voice_profile(self, profile_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM voice_profiles WHERE id = ? AND is_default = 0",
                (profile_id,),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------
    def create_session(
        self,
        *,
        topic: str,
        title: str | None = None,
        audience: str = "Technical leaders and practitioners",
        blog_type: str = "Thought Leadership",
        tone: str = "Clear, authoritative, and practical",
        voice_profile_id: str | None = "executive-thought-leader",
        target_words: int = 1200,
        keywords: str = "",
        notes: str = "",
        pause_for_outline: bool = False,
        provider: str = "demo",
        model: str = "gemini-2.5-flash-demo-studio",
    ) -> dict[str, Any]:
        session_id = uuid.uuid4().hex[:12]
        now = utc_now()
        clean_topic = topic.strip()
        clean_title = (title or clean_topic[:90]).strip() or "Untitled Blog Post"
        if voice_profile_id and not self.get_voice_profile(voice_profile_id):
            voice_profile_id = None

        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, title, topic, audience, blog_type, tone, voice_profile_id,
                    target_words, keywords, notes, pause_for_outline, status,
                    current_stage, provider, model, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'idle', '', ?, ?, ?, ?)
                """,
                (
                    session_id,
                    clean_title,
                    clean_topic,
                    audience.strip() or "General readers",
                    blog_type.strip() or "Thought Leadership",
                    tone.strip() or "Clear and engaging",
                    voice_profile_id,
                    max(300, min(int(target_words or 1200), 5000)),
                    keywords.strip(),
                    notes.strip(),
                    1 if pause_for_outline else 0,
                    provider,
                    model,
                    now,
                    now,
                ),
            )
        return self.get_session(session_id)  # type: ignore[return-value]

    def update_session(self, session_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "title",
            "topic",
            "audience",
            "blog_type",
            "tone",
            "voice_profile_id",
            "target_words",
            "keywords",
            "notes",
            "pause_for_outline",
            "status",
            "current_stage",
            "provider",
            "model",
            "quality_score",
            "research_json",
            "strategy_json",
            "outline_json",
            "error_message",
        }
        updates: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key in ("research_json", "strategy_json", "outline_json") and not isinstance(
                value, str
            ):
                updates[key] = json.dumps(value) if value is not None else None
            elif key == "pause_for_outline":
                updates[key] = 1 if value else 0
            else:
                updates[key] = value

        if not updates:
            return self.get_session(session_id)

        updates["updated_at"] = utc_now()
        assignments = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [session_id]
        with self._tx() as conn:
            conn.execute(f"UPDATE sessions SET {assignments} WHERE id = ?", params)
        return self.get_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    def list_sessions(
        self, search: str = "", status: str = ""
    ) -> list[dict[str, Any]]:
        query = """
            SELECT
                s.*,
                (SELECT COUNT(*) FROM drafts d WHERE d.session_id = s.id) AS draft_count,
                (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count,
                (SELECT MAX(d.word_count) FROM drafts d WHERE d.session_id = s.id
                 AND d.version = (SELECT MAX(d2.version) FROM drafts d2 WHERE d2.session_id = s.id)) AS latest_word_count
            FROM sessions s
            WHERE 1=1
        """
        params: list[Any] = []
        if search.strip():
            like = f"%{search.strip()}%"
            query += " AND (s.title LIKE ? OR s.topic LIKE ? OR s.keywords LIKE ?)"
            params.extend([like, like, like])
        if status.strip():
            query += " AND s.status = ?"
            params.append(status.strip())
        query += " ORDER BY s.updated_at DESC"

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._serialize_session_summary(dict(r)) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if not row:
                return None
            session = self._serialize_session_summary(dict(row))
            messages = [
                self._serialize_message(dict(r))
                for r in self._conn.execute(
                    "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
            ]
            runs = [
                self._serialize_run(dict(r))
                for r in self._conn.execute(
                    "SELECT * FROM agent_runs WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
            ]
            adk_events = [
                self._serialize_adk_event(dict(r))
                for r in self._conn.execute(
                    "SELECT * FROM adk_events WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
            ]
            drafts = [
                self._serialize_draft(dict(r))
                for r in self._conn.execute(
                    "SELECT * FROM drafts WHERE session_id = ? ORDER BY version ASC",
                    (session_id,),
                ).fetchall()
            ]
            voice = self.get_voice_profile(session.get("voice_profile_id"))

        session["messages"] = messages
        session["agent_runs"] = runs
        session["adk_events"] = adk_events
        session["drafts"] = drafts
        session["latest_draft"] = drafts[-1] if drafts else None
        session["voice_profile"] = voice
        return session

    def _serialize_session_summary(self, row: dict[str, Any]) -> dict[str, Any]:
        row["pause_for_outline"] = bool(row.get("pause_for_outline"))
        row["research"] = _loads_safe(row.pop("research_json", None), None)
        row["strategy"] = _loads_safe(row.pop("strategy_json", None), None)
        row["outline"] = _loads_safe(row.pop("outline_json", None), None)
        return row

    def _serialize_message(self, row: dict[str, Any]) -> dict[str, Any]:
        row["metadata"] = _loads_safe(row.pop("metadata_json", "{}"), {})
        return row

    def _serialize_run(self, row: dict[str, Any]) -> dict[str, Any]:
        row["output"] = _loads_safe(row.pop("output_json", "{}"), {})
        row["grounding"] = _loads_safe(row.pop("grounding_json", "{}"), {})
        row["tool_calls"] = _loads_safe(row.pop("tool_calls_json", "[]"), [])
        return row

    def _serialize_adk_event(self, row: dict[str, Any]) -> dict[str, Any]:
        row["grounding"] = _loads_safe(row.pop("grounding_json", "{}"), {})
        row["usage"] = _loads_safe(row.pop("usage_json", "{}"), {})
        return row

    def _serialize_draft(self, row: dict[str, Any]) -> dict[str, Any]:
        row["seo"] = _loads_safe(row.pop("seo_json", "{}"), {})
        row["social"] = _loads_safe(row.pop("social_json", "{}"), {})
        row["quality"] = _loads_safe(row.pop("quality_json", "{}"), {})
        return row

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        agent_stage: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (session_id, role, agent_stage, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    agent_stage,
                    content,
                    json.dumps(metadata or {}),
                    now,
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            msg_id = cur.lastrowid
            row = conn.execute(
                "SELECT * FROM messages WHERE id = ?", (msg_id,)
            ).fetchone()
        return self._serialize_message(dict(row))

    # ------------------------------------------------------------------
    # Agent Runs & ADK Events
    # ------------------------------------------------------------------
    def record_agent_run(
        self,
        *,
        session_id: str,
        stage: str,
        status: str,
        input_summary: str,
        output: Any,
        provider: str,
        model: str,
        model_tier: str = "fast",
        trace_id: str = "",
        tool_calls: list[str] | None = None,
        grounding: dict[str, Any] | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        duration_ms: int = 0,
        error_message: str = "",
    ) -> dict[str, Any]:
        now = utc_now()
        with self._tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_runs (
                    session_id, stage, status, input_summary, output_json, grounding_json,
                    provider, model, model_tier, trace_id, tool_calls_json,
                    prompt_tokens, completion_tokens, duration_ms, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    stage,
                    status,
                    input_summary,
                    json.dumps(output if output is not None else {}),
                    json.dumps(grounding or {}),
                    provider,
                    model,
                    model_tier,
                    trace_id,
                    json.dumps(tool_calls or []),
                    int(prompt_tokens or 0),
                    int(completion_tokens or 0),
                    int(duration_ms or 0),
                    error_message,
                    now,
                ),
            )
            run_id = cur.lastrowid
            row = conn.execute(
                "SELECT * FROM agent_runs WHERE id = ?", (run_id,)
            ).fetchone()
        return self._serialize_run(dict(row))

    def record_adk_event(
        self,
        *,
        session_id: str,
        invocation_id: str,
        author: str,
        node_path: str,
        text_preview: str,
        grounding: dict[str, Any] | None = None,
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO adk_events (
                    session_id, invocation_id, author, node_path, text_preview,
                    grounding_json, usage_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    invocation_id,
                    author,
                    node_path,
                    text_preview[:500],
                    json.dumps(grounding or {}),
                    json.dumps(usage or {}),
                    now,
                ),
            )
            ev_id = cur.lastrowid
            row = conn.execute(
                "SELECT * FROM adk_events WHERE id = ?", (ev_id,)
            ).fetchone()
        return self._serialize_adk_event(dict(row))

    # ------------------------------------------------------------------
    # Draft Revisions
    # ------------------------------------------------------------------
    def save_draft(
        self,
        *,
        session_id: str,
        title: str,
        markdown_content: str,
        seo: dict[str, Any] | None = None,
        social: dict[str, Any] | None = None,
        quality: dict[str, Any] | None = None,
        change_summary: str = "",
    ) -> dict[str, Any]:
        now = utc_now()
        words = _count_words(markdown_content)
        with self._tx() as conn:
            row_max = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM drafts WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_version = int(row_max["max_ver"]) + 1
            cur = conn.execute(
                """
                INSERT INTO drafts (
                    session_id, version, title, markdown_content,
                    seo_json, social_json, quality_json, word_count,
                    change_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    next_version,
                    title.strip() or "Untitled Blog Post",
                    markdown_content,
                    json.dumps(seo or {}),
                    json.dumps(social or {}),
                    json.dumps(quality or {}),
                    words,
                    change_summary.strip(),
                    now,
                ),
            )
            score = None
            if quality and isinstance(quality.get("overall_score"), (int, float)):
                score = int(round(quality["overall_score"]))
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, quality_score = COALESCE(?, quality_score), updated_at = ?
                WHERE id = ?
                """,
                (title.strip() or "Untitled Blog Post", score, now, session_id),
            )
            draft_id = cur.lastrowid
            row = conn.execute(
                "SELECT * FROM drafts WHERE id = ?", (draft_id,)
            ).fetchone()
        return self._serialize_draft(dict(row))

    def get_latest_draft(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM drafts WHERE session_id = ? ORDER BY version DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        return self._serialize_draft(dict(row)) if row else None

    # ------------------------------------------------------------------
    # Batch Jobs
    # ------------------------------------------------------------------
    def create_batch_job(
        self, name: str, session_ids: list[str]
    ) -> dict[str, Any]:
        job_id = f"batch-{uuid.uuid4().hex[:8]}"
        now = utc_now()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO batch_jobs (
                    id, name, status, total_items, completed_items, failed_items,
                    session_ids_json, created_at, updated_at
                ) VALUES (?, ?, 'running', ?, 0, 0, ?, ?, ?)
                """,
                (
                    job_id,
                    name.strip() or "Batch Production Run",
                    len(session_ids),
                    json.dumps(session_ids),
                    now,
                    now,
                ),
            )
        return self.get_batch_job(job_id)  # type: ignore[return-value]

    def update_batch_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        completed_items: int | None = None,
        failed_items: int | None = None,
    ) -> dict[str, Any] | None:
        updates: dict[str, Any] = {"updated_at": utc_now()}
        if status is not None:
            updates["status"] = status
        if completed_items is not None:
            updates["completed_items"] = completed_items
        if failed_items is not None:
            updates["failed_items"] = failed_items
        assignments = ", ".join(f"{k} = ?" for k in updates)
        with self._tx() as conn:
            conn.execute(
                f"UPDATE batch_jobs SET {assignments} WHERE id = ?",
                list(updates.values()) + [job_id],
            )
        return self.get_batch_job(job_id)

    def get_batch_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["session_ids"] = _loads_safe(item.pop("session_ids_json", "[]"), [])
        return item

    def list_batch_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM batch_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        result = []
        for r in rows:
            item = dict(r)
            item["session_ids"] = _loads_safe(item.pop("session_ids_json", "[]"), [])
            result.append(item)
        return result

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            total_sessions = self._conn.execute(
                "SELECT COUNT(*) FROM sessions"
            ).fetchone()[0]
            completed_sessions = self._conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE status = 'completed'"
            ).fetchone()[0]
            total_messages = self._conn.execute(
                "SELECT COUNT(*) FROM messages"
            ).fetchone()[0]
            total_drafts = self._conn.execute(
                "SELECT COUNT(*) FROM drafts"
            ).fetchone()[0]
            total_adk_events = self._conn.execute(
                "SELECT COUNT(*) FROM adk_events"
            ).fetchone()[0]
            avg_score_row = self._conn.execute(
                "SELECT AVG(quality_score) FROM sessions WHERE quality_score IS NOT NULL"
            ).fetchone()
            avg_score = round(avg_score_row[0], 1) if avg_score_row[0] is not None else None
        return {
            "total_sessions": total_sessions,
            "completed_sessions": completed_sessions,
            "total_messages": total_messages,
            "total_drafts": total_drafts,
            "total_adk_events": total_adk_events,
            "average_quality_score": avg_score,
        }
