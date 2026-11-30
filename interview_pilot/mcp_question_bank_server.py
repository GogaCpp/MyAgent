"""MCP stdio-сервер с банком вопросов для собеседований.

Запускается как отдельный процесс и подключается к агенту через
agents.mcp.MCPServerStdio - демонстрирует интеграцию с Model Context
Protocol, а не просто локальные function_tool.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from mcp.server.mcpserver import MCPServer

_DATA_PATH = Path(__file__).resolve().parent / "data" / "question_bank.json"
_QUESTIONS: list[dict] = json.loads(_DATA_PATH.read_text(encoding="utf-8"))

server = MCPServer(name="interview-question-bank")


@server.tool()
def list_topics() -> list[str]:
    return sorted({q["topic"] for q in _QUESTIONS})


@server.tool()
def get_questions(topic: str, level: str | None = None, n: int = 3) -> list[dict]:
    pool = [q for q in _QUESTIONS if q["topic"] == topic]
    if level:
        pool = [q for q in pool if q["level"] == level]
    random.shuffle(pool)
    return pool[:n]


if __name__ == "__main__":
    server.run("stdio")
