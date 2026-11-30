"""Точка входа: по умолчанию запускает Textual UI, --cli - текстовый фоллбек."""
import asyncio
import sys


def main() -> None:
    if "--cli" in sys.argv:
        from interview_pilot.cli import main as cli_main

        asyncio.run(cli_main())
    else:
        from interview_pilot.tui import run

        run()


if __name__ == "__main__":
    main()
