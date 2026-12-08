from __future__ import annotations

from dotenv import load_dotenv
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
import threading

if TYPE_CHECKING:
    from .agent import MemoryAgent


class MemoryAgentWeb:
    def __init__(self) -> None:
        load_dotenv()
        self.agent: "MemoryAgent | None" = None
        self._agent_lock = threading.RLock() # 锁的是全局唯一的那个 Agent（以及它背后的 Mem0 / Qdrant / 相关 SQLite），不是锁整台机器或整个 FastAPI。
        self.data_dir = Path(".sqlite3")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sessions = sqlite3.connect(self.data_dir / "sessions.sqlite", check_same_thread=False)
        self.sessions.row_factory = sqlite3.Row
        print(f"sessions: {self.sessions}")
        self.sessions.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                user_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                title TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, thread_id)
            )
        """)
        self.sessions.execute(
            """CREATE TABLE IF NOT EXISTS web_messages (
                user_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                PRIMARY KEY (user_id, thread_id, seq)
            )"""
        )
    def _append_message(self, user_id: str, thread_id: str, role: str, content: str) -> None:
        row = self.sessions.execute(
            "select coalesce(max(seq), 0) + 1 as next_seq from web_messages where user_id=? and thread_id=?", (user_id, thread_id)
        ).fetchone()
        seq = int(row["next_seq"])
        self.sessions.execute(
            "INSERT INTO web_messages (user_id, thread_id, seq, role, content) VALUES (?, ?, ?, ?, ?)",
            (user_id, thread_id, seq, role, content)
        )
        self.sessions.commit() 

    def record_session(self,user_id: str, thread_id: str, first_message: str) -> None:
        title = first_message.strip().replace("\n", " ")[:20] or "新对话" # Use the first 50 characters of the first message as the title
        # 已存在 更新标题为新标题，并刷新 `updated_at`
        self.sessions.execute("""
        INSERT INTO sessions (user_id, thread_id, title, updated_at) VALUES (?, ?, ?, ?)
        ON CONFLICT(user_id, thread_id) DO UPDATE SET title=CASE WHEN sessions.title = '新对话' THEN excluded.title ELSE sessions.title END,
        updated_at=excluded.updated_at
        """, (user_id, thread_id, title, datetime.now(timezone.utc).isoformat()))
        self.sessions.commit()
    def list_sessions(self, user_id: str) -> list[dict[str, str]]:
        rows = self.sessions.execute("SELECT thread_id, title, updated_at FROM sessions WHERE user_id = ?", (user_id,)).fetchall()
        return [{ "thread_id": row[0], "title": row[1], "updated_at": row[2] } for row in rows]

    def session_messages(self, user_id: str, thread_id: str) -> list[dict[str, str]]:
        rows = self.sessions.execute(
            "SELECT role, content FROM web_messages WHERE user_id = ? AND thread_id = ? ORDER BY seq",
             (user_id, thread_id)).fetchall()
        return [dict[str,str](row) for row in rows]

    def delete_session(self, user_id: str, thread_id: str) -> None:
        print(f"deleting session for {user_id}, thread_id={thread_id}")
        row = self.sessions.execute(
            "select 1 from sessions where user_id=? and thread_id=?",
            (user_id,thread_id)
        ).fetchone()
        print(f"row: {row}")
        if row is None:
            raise LookupError("未找到要删除的对话")
        self.sessions.execute("DELETE FROM sessions WHERE user_id=? AND thread_id=?", (user_id, thread_id))
        self.sessions.execute("DELETE FROM web_messages WHERE user_id=? AND thread_id=?", (user_id, thread_id))
        self.sessions.commit()
        print(f"deleted sessions and web_messages")
        with self._agent_lock:
            self.get_agent()
            if self.checkpointer is not None:
                self.checkpointer.delete_thread(thread_id)
        
    def get_agent(self) -> "MemoryAgent":
        with self._agent_lock:
            if self.agent is None:
                from .agent import MemoryAgent
                from langgraph.checkpoint.sqlite import SqliteSaver
                connection = sqlite3.connect(self.data_dir / "checkpoints.sqlite", check_same_thread=False)
                self.checkpointer = SqliteSaver(connection)
                self.checkpointer.setup()
                self.agent = MemoryAgent(checkpointer=self.checkpointer)
            return self.agent
            
    