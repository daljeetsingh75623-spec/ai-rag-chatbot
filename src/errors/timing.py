"""Performance timing utilities."""
import time
from contextlib import contextmanager

from src.errors.logging import get_logger

logger = get_logger("perf")


@contextmanager
def timed(label: str):
    """Context manager that logs elapsed time in milliseconds."""
    start = time.perf_counter()
    yield
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(f"[{label}] {elapsed_ms:.0f}ms")


class StepTimer:
    """Accumulates named timing steps for a pipeline."""

    def __init__(self, pipeline_name: str):
        self.pipeline_name = pipeline_name
        self._steps: list[tuple[str, float]] = []
        self._start = time.perf_counter()

    def step(self, name: str) -> None:
        now = time.perf_counter()
        elapsed_ms = (now - self._start) * 1000
        self._steps.append((name, elapsed_ms))
        logger.info(f"[{self.pipeline_name}] {name}: {elapsed_ms:.0f}ms")
        self._start = now

    def summary(self) -> dict:
        total = sum(ms for _, ms in self._steps)
        return {
            "pipeline": self.pipeline_name,
            "steps": {name: f"{ms:.0f}ms" for name, ms in self._steps},
            "total_ms": f"{total:.0f}",
        }
