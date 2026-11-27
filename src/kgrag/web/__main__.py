"""Run the web server: python -m kgrag.web."""

from __future__ import annotations

import logging

from kgrag.web.server import run_server
from kgrag.web.service import QAService


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    service = QAService.from_env()
    run_server(service)


if __name__ == "__main__":
    main()
