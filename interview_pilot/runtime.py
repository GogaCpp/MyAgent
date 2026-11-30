"""Собирает мультиагентную систему и MCP-сервер в единый рантайм."""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass

from agents import Agent, SQLiteSession

from .agent_defs import make_coordinator_agent, make_interviewer_agent, make_question_bank_mcp_server


@dataclass
class InterviewPilotRuntime:
    coordinator_agent: Agent
    interviewer_agent: Agent


@asynccontextmanager
async def build_runtime():
    mcp_server = make_question_bank_mcp_server()
    await mcp_server.connect()
    try:
        interviewer_agent = make_interviewer_agent(mcp_server)
        coordinator_agent = make_coordinator_agent(
            interviewer_agent,
            interview_session=SQLiteSession("sub-interview"),
            resume_session=SQLiteSession("sub-resume"),
            knowledge_session=SQLiteSession("sub-knowledge"),
        )
        yield InterviewPilotRuntime(coordinator_agent=coordinator_agent, interviewer_agent=interviewer_agent)
    finally:
        await mcp_server.cleanup()
