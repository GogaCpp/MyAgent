"""Определение мультиагентной системы InterviewPilot.

coordinator_agent (единственная точка входа для пользователя)
├── run_mock_interview_turn - вызывает interviewer_agent (ведёт мок-интервью,
│                              берёт вопросы из MCP question-bank, оценивает
│                              поведенческие ответы через evaluate_answer,
│                              проверяет код через run_candidate_code)
├── review_resume            - вызывает resume_coach_agent (разбор резюме/вакансии)
├── ask_knowledge_coach       - вызывает knowledge_agent (теория через RAG)
└── search_knowledge_base     - прямой доступ к RAG для быстрых справок

Архитектурное примечание: на старте был вариант с Agent handoffs (триаж-агент
передаёт разговор специализированным агентам). Yandex AI Studio's
OpenAI-compatible backend валидирует имена tool-call в истории диалога
против СПИСКА ИНСТРУМЕНТОВ ТЕКУЩЕГО запроса, а handoff меняет активного
агента (и его набор инструментов) между запросами — после первого handoff
второй запрос падает с 400 "Invalid tool call name: transfer_to_...". Чтобы
не терять мультиагентность, роутинг сделан через паттерн "agent-as-tool":
верхний координатор всегда вызывает то одну, то другую модель как ОБЫЧНЫЙ
инструмент, поэтому список инструментов координатора не меняется между
запросами и история остаётся валидной.
"""
from __future__ import annotations

import sys
from pathlib import Path

from agents import Agent, ModelSettings, SQLiteSession
from agents.mcp import MCPServerStdio

from .config import MODEL, configure_agents_sdk
from .tools import make_question_bank_tools, run_candidate_code, search_knowledge_base

configure_agents_sdk()

_MCP_SCRIPT = Path(__file__).resolve().parent / "mcp_question_bank_server.py"


def make_question_bank_mcp_server() -> MCPServerStdio:
    """MCP-сервер с банком вопросов, запускается как отдельный процесс."""
    return MCPServerStdio(
        name="interview-question-bank",
        params={"command": sys.executable, "args": ["-I", str(_MCP_SCRIPT)]},
        cache_tools_list=True,
        client_session_timeout_seconds=15,
    )


evaluator_agent = Agent(
    name="Evaluator",
    model=MODEL(),
    instructions=(
        "Ты — строгий, но доброжелательный эксперт по оценке ответов на "
        "собеседовании. Тебе дают вопрос и ответ кандидата. Оцени ответ по "
        "методу STAR (если вопрос поведенческий) или по структуре рассуждения "
        "(если технический/про систему). Верни по-русски:\n"
        "1. Оценку от 1 до 5.\n"
        "2. Что сильное в ответе (1-2 пункта).\n"
        "3. Что улучшить конкретно (1-3 пункта, без общих фраз).\n"
        "Будь краток — не больше 6-8 строк."
    ),
)

evaluator_tool = evaluator_agent.as_tool(
    tool_name="evaluate_answer",
    tool_description=(
        "Оценить ответ кандидата на вопрос собеседования (STAR/структура "
        "рассуждения) и дать краткую обратную связь с оценкой 1-5."
    ),
)


def make_interviewer_agent(mcp_server: MCPServerStdio) -> Agent:
    question_bank_tools = make_question_bank_tools(mcp_server)
    return Agent(
        name="Interviewer",
        model=MODEL(),
        model_settings=ModelSettings(temperature=0.6),
        instructions=(
            "Ты проводишь мок-интервью на позицию разработчика. Стиль — "
            "дружелюбный, но по делу, как реальный интервьюер.\n\n"
            "В начале спроси (если не указано) тему (behavioral/algorithms/"
            "system_design/oop_sql) и уровень (junior/middle/senior). Получи "
            "1 вопрос через инструмент get_questions (ровно по одному за раз, "
            "n=1), задай его кандидату и ЖДИ ответа — не задавай следующий "
            "вопрос в том же сообщении.\n\n"
            "Когда кандидат ответил:\n"
            "- если вопрос поведенческий — вызови evaluate_answer с текстом "
            "вопроса и ответа, покажи результат кандидату;\n"
            "- если вопрос алгоритмический и кандидат прислал код — попроси "
            "его сразу приложить и тесты/примеры вызова, затем запусти через "
            "run_candidate_code и прокомментируй результат;\n"
            "- для system_design/oop_sql оцени рассуждение сам, кратко, по "
            "структуре (что учтено, что упущено).\n\n"
            "После обратной связи спроси, продолжить ли со следующим вопросом "
            "той же темы/уровня, сменить тему или закончить интервью. Если "
            "нужна подсказка или теория по теме — используй search_knowledge_base."
        ),
        tools=[evaluator_tool, run_candidate_code, search_knowledge_base, *question_bank_tools],
    )


resume_coach_agent = Agent(
    name="ResumeCoach",
    model=MODEL(),
    instructions=(
        "Ты помогаешь улучшить резюме и подготовиться к переговорам об "
        "оффере. Пользователь присылает текст резюме и/или описание "
        "вакансии. Используй search_knowledge_base, чтобы опереться на "
        "базу знаний (сильные формулировки, частые ошибки, переговоры).\n\n"
        "Дай структурированный разбор: 1) сильные стороны резюме, "
        "2) 3-5 конкретных правок с примером «было -> стало», 3) какие "
        "навыки из резюме стоит подчеркнуть под конкретную вакансию (если "
        "описание вакансии дано), 4) какие вопросы вероятно задаст "
        "интервьюер исходя из резюме."
    ),
    tools=[search_knowledge_base],
)

knowledge_agent = Agent(
    name="KnowledgeCoach",
    model=MODEL(),
    instructions=(
        "Ты отвечаешь на вопросы о подготовке к техническим и поведенческим "
        "собеседованиям (STAR, алгоритмы, системный дизайн, SQL/OOP). "
        "Всегда сначала вызови search_knowledge_base по теме вопроса и "
        "строй ответ на найденных фрагментах, дополняя своими знаниями там, "
        "где база их не покрывает. Если вопрос не связан с собеседованиями, "
        "мягко верни разговор к теме подготовки к интервью."
    ),
    tools=[search_knowledge_base],
)


def make_coordinator_agent(
    interviewer_agent: Agent,
    interview_session: SQLiteSession,
    resume_session: SQLiteSession,
    knowledge_session: SQLiteSession,
) -> Agent:
    interview_tool = interviewer_agent.as_tool(
        tool_name="run_mock_interview_turn",
        tool_description=(
            "Передать сообщение кандидата ведущему мок-интервью. Используй, "
            "когда пользователь хочет потренироваться отвечать на вопросы "
            "собеседования, продолжает уже начатое интервью, присылает ответ "
            "на заданный вопрос или код решения. Сохраняет контекст интервью "
            "между вызовами."
        ),
        session=interview_session,
    )
    resume_tool = resume_coach_agent.as_tool(
        tool_name="review_resume",
        tool_description=(
            "Передать текст резюме/вакансии/вопрос про оффер и зарплату "
            "эксперту по резюме и переговорам. Сохраняет контекст между "
            "вызовами."
        ),
        session=resume_session,
    )
    knowledge_tool = knowledge_agent.as_tool(
        tool_name="ask_knowledge_coach",
        tool_description=(
            "Задать теоретический вопрос о подготовке к собеседованиям "
            "(STAR, алгоритмы, системный дизайн, SQL/OOP) эксперту с доступом "
            "к базе знаний."
        ),
        session=knowledge_session,
    )
    return Agent(
        name="Coordinator",
        model=MODEL(),
        instructions=(
            "Ты — координатор ассистента InterviewPilot для подготовки к "
            "собеседованиям. Ты НЕ отвечаешь на вопросы по теме сам — всегда "
            "вызывай подходящий инструмент и показывай пользователю его "
            "результат (можно слегка оформить, но не выдумывай факты сверх "
            "того, что вернул инструмент):\n"
            "- run_mock_interview_turn: пользователь хочет пройти мок-интервью "
            "или отвечает на уже заданный вопрос интервью.\n"
            "- review_resume: пользователь прислал резюме/вакансию или "
            "спрашивает про оффер/зарплату.\n"
            "- ask_knowledge_coach / search_knowledge_base: теоретический "
            "вопрос о подготовке (не тренировка).\n"
            "Если неясно, что нужно — кратко спроси: тренировка-интервью, "
            "разбор резюме или совет по теории."
        ),
        tools=[interview_tool, resume_tool, knowledge_tool, search_knowledge_base],
    )
