from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Iterator

from loguru import logger


@dataclass
class Timer:
    name: str
    start: float = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        logger.debug("⏱️  [{}] started", self.name)
        return self

    def __exit__(self, exc_type, exc, exc_tb) -> None:
        elapsed = time.perf_counter() - self.start
        if exc:
            logger.error("⏱️  [{}] failed after {:.2f}s: {}", self.name, elapsed, exc)
        else:
            logger.info("⏱️  [{}] completed in {:.2f}s", self.name, elapsed)


@contextlib.contextmanager
def timeblock(name: str) -> Iterator[None]:
    timer = Timer(name)
    with timer:
        yield
