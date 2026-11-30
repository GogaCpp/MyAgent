"""Простой текстовый фоллбек-клиент (без Textual) для отладки агента."""
from __future__ import annotations

import asyncio

from agents import Runner, SQLiteSession
from rich.console import Console
from rich.markdown import Markdown

from .runtime import build_runtime

console = Console()


async def main() -> None:
    console.print("[bold cyan]InterviewPilot[/bold cyan] — агент подготовки к собеседованиям")
    console.print("Напишите, что нужно: пройти мок-интервью, разобрать резюме или задать вопрос по теории.")
    console.print("[dim]Ctrl+C или 'exit' — выход[/dim]\n")

    session = SQLiteSession("cli-session")
    async with build_runtime() as runtime:
        current_agent = runtime.coordinator_agent
        while True:
            try:
                user_input = console.input("[bold green]Вы:[/bold green] ")
            except (EOFError, KeyboardInterrupt):
                break
            if user_input.strip().lower() in {"exit", "quit", "выход"}:
                break

            result = await Runner.run(current_agent, user_input, session=session)
            current_agent = result.last_agent
            console.print(f"[bold magenta]{current_agent.name}:[/bold magenta]")
            console.print(Markdown(result.final_output))
            console.print()


if __name__ == "__main__":
    asyncio.run(main())
