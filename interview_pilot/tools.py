"""Инструменты агентов: поиск по базе знаний и запуск кандидатского кода."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from agents import function_tool

from .rag import get_knowledge_base

if TYPE_CHECKING:
    from agents.mcp import MCPServerStdio


@function_tool
def search_knowledge_base(query: str, top_k: int = 3) -> str:
    results = get_knowledge_base().search(query, top_k=top_k)
    if not results:
        return "В базе знаний не нашлось релевантных фрагментов."
    parts = []
    for r in results:
        parts.append(f"[{r['source']} | релевантность {r['score']}]\n{r['text']}")
    return "\n\n---\n\n".join(parts)


@function_tool
def run_candidate_code(code: str, test_code: str, timeout_sec: int = 5) -> str:
    full_source = f"{code}\n\n{test_code}\n"
    with tempfile.TemporaryDirectory() as tmp_dir:
        script_path = Path(tmp_dir) / "candidate_solution.py"
        script_path.write_text(full_source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env={},
            )
        except subprocess.TimeoutExpired:
            return f"Превышен таймаут выполнения ({timeout_sec}s) - возможен бесконечный цикл."

        status = "OK" if proc.returncode == 0 else f"FAILED (код выхода {proc.returncode})"
        output = f"Статус: {status}\n"
        if proc.stdout:
            output += f"stdout:\n{proc.stdout}\n"
        if proc.stderr:
            output += f"stderr:\n{proc.stderr}\n"
        return output


def _mcp_result_to_text(result) -> str:
    """Склеить content-блоки ответа MCP-сервера в обычную строку.

    Yandex AI Studio's OpenAI-compatible backend требует, чтобы содержимое
    tool-сообщения было строкой, а не списком content-частей (как отдаёт
    стандартная интеграция MCP в Agents SDK) - поэтому native mcp_servers не
    используется для этого инструмента, а MCP-сервер вызывается вручную.
    """
    parts = [block.text for block in result.content if getattr(block, "type", None) == "text"]
    return "\n".join(parts) if parts else "Пустой ответ от банка вопросов."


def make_question_bank_tools(mcp_server: "MCPServerStdio") -> list:
    """Обёртки над MCP-сервером банка вопросов в виде обычных function_tool."""

    @function_tool(name_override="list_topics")
    async def list_topics() -> str:
        result = await mcp_server.call_tool("list_topics", {})
        return _mcp_result_to_text(result)

    @function_tool(name_override="get_questions")
    async def get_questions(topic: str, level: str | None = None, n: int = 1) -> str:
        result = await mcp_server.call_tool(
            "get_questions", {"topic": topic, "level": level, "n": n}
        )
        return _mcp_result_to_text(result)

    return [list_topics, get_questions]
