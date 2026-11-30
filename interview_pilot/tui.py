"""Textual-интерфейс InterviewPilot.

Два окна: слева — диалог с агентом, справа — живая лента событий
(переключение агента, вызовы инструментов и их результаты), чтобы было видно
"внутреннюю кухню" мультиагентной системы, а не только финальный ответ.
"""
from __future__ import annotations

from datetime import datetime

from agents import Agent, Runner, RunItemStreamEvent, SQLiteSession
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Header, Input, RichLog, Static

from .runtime import build_runtime

WELCOME = (
    "[b cyan]InterviewPilot[/b cyan] — агент подготовки к собеседованиям.\n"
    "Напишите, например: [i]«хочу пройти мок-интервью по алгоритмам, уровень middle»[/i]\n"
    "или [i]«вот моё резюме, посмотри»[/i], или просто задайте вопрос про STAR/алгоритмы/дизайн.\n"
)


class InterviewPilotApp(App):
    CSS = """
    Screen {
        layout: vertical;
    }
    #body {
        height: 1fr;
    }
    #chat-panel {
        width: 2fr;
        border: round $primary;
        padding: 0 1;
    }
    #events-panel {
        width: 1fr;
        border: round $accent;
        padding: 0 1;
    }
    #chat-log, #events-log {
        height: 1fr;
    }
    #agent-label {
        height: 1;
        color: $text-muted;
    }
    """

    BINDINGS = [("ctrl+c", "quit", "Выход")]

    def __init__(self) -> None:
        super().__init__()
        self._runtime_cm = build_runtime()
        self.runtime = None
        self.current_agent: Agent | None = None
        self.session = SQLiteSession("tui-session")
        self.busy = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="body"):
            with Vertical(id="chat-panel"):
                yield Static("агент: —", id="agent-label")
                yield RichLog(id="chat-log", wrap=True, markup=True)
            with Vertical(id="events-panel"):
                yield Static("[b]Лог агента[/b] (handoffs / tools)", id="events-title")
                yield RichLog(id="events-log", wrap=True, markup=True)
        yield Input(placeholder="Напишите сообщение и нажмите Enter...", id="input")
        yield Footer()

    async def on_mount(self) -> None:
        self.runtime = await self._runtime_cm.__aenter__()
        self.current_agent = self.runtime.coordinator_agent
        self._set_agent_label()
        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write(WELCOME)
        self.query_one(Input).focus()

    async def on_unmount(self) -> None:
        await self._runtime_cm.__aexit__(None, None, None)

    def _set_agent_label(self) -> None:
        self.query_one("#agent-label", Static).update(f"агент: [b]{self.current_agent.name}[/b]")

    def _ts(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text or self.busy:
            return
        self.query_one(Input).value = ""
        chat_log = self.query_one("#chat-log", RichLog)
        events_log = self.query_one("#events-log", RichLog)
        chat_log.write(f"[b green]Вы:[/b green] {text}")

        self.busy = True
        try:
            await self._run_turn(text, chat_log, events_log)
        finally:
            self.busy = False

    async def _run_turn(self, text: str, chat_log: RichLog, events_log: RichLog) -> None:
        result = Runner.run_streamed(self.current_agent, text, session=self.session)
        async for event in result.stream_events():
            if isinstance(event, RunItemStreamEvent):
                self._log_run_item(event, events_log)

        self.current_agent = result.last_agent
        self._set_agent_label()
        chat_log.write(f"[b magenta]{self.current_agent.name}:[/b magenta] {result.final_output}\n")

    def _log_run_item(self, event: RunItemStreamEvent, events_log: RichLog) -> None:
        item = event.item
        if event.name == "tool_called":
            name = getattr(item, "tool_name", getattr(item, "title", "tool"))
            events_log.write(f"[dim]{self._ts()}[/dim] [cyan]⚙ вызов инструмента:[/cyan] {name}")
        elif event.name == "tool_output":
            output = str(getattr(item, "output", ""))
            short = output if len(output) < 180 else output[:180] + "…"
            events_log.write(f"[dim]{self._ts()}[/dim] [green]✓ результат:[/green] {short}")
        elif event.name == "handoff_occured":
            events_log.write(f"[dim]{self._ts()}[/dim] [yellow]↪ передача другому агенту[/yellow]")
        elif event.name == "mcp_list_tools":
            events_log.write(f"[dim]{self._ts()}[/dim] [blue]🔌 получен список MCP-инструментов[/blue]")


def run() -> None:
    InterviewPilotApp().run()


if __name__ == "__main__":
    run()
