"""Watch an input folder and ingest supported files into Qdrant."""

import argparse
import logging
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from config.settings import DEFAULT_RAW_PDF_DIR, PROJECT_ROOT
from src.pdf_extractor import SUPPORTED_SUFFIXES

LOGGER = logging.getLogger(__name__)


def is_supported_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_SUFFIXES


def wait_until_stable(
    path: Path,
    *,
    stable_checks: int = 2,
    poll_interval: float = 1.0,
    timeout: float = 300.0,
) -> Path:
    """Wait until a file's size and modification time stop changing."""
    if stable_checks < 1:
        raise ValueError("stable_checks must be at least 1")
    if poll_interval < 0 or timeout <= 0:
        raise ValueError("poll_interval must be nonnegative and timeout positive")

    deadline = time.monotonic() + timeout
    previous_signature: tuple[int, int] | None = None
    stable_observations = 0

    while time.monotonic() < deadline:
        try:
            stat = path.stat()
        except FileNotFoundError:
            previous_signature = None
            stable_observations = 0
        else:
            signature = (stat.st_size, stat.st_mtime_ns)
            if signature == previous_signature:
                stable_observations += 1
            else:
                previous_signature = signature
                stable_observations = 1
            if stable_observations >= stable_checks:
                return path
        time.sleep(poll_interval)

    raise TimeoutError(f"File did not become stable before timeout: {path}")


def ingest_file(path: Path) -> None:
    """Run the existing ingestion CLI for one source file."""
    subprocess.run(
        [sys.executable, "-m", "scripts.ingest", str(path.resolve())],
        cwd=PROJECT_ROOT,
        check=True,
    )


class IngestionCoordinator:
    """Debounce file events and process ingestion jobs one at a time."""

    def __init__(
        self,
        *,
        debounce_seconds: float = 1.0,
        stable_checks: int = 2,
        stable_poll_seconds: float = 1.0,
        stable_timeout_seconds: float = 300.0,
        retry_attempts: int = 3,
        retry_delay_seconds: float = 2.0,
        ingest: Callable[[Path], None] = ingest_file,
    ) -> None:
        if debounce_seconds < 0:
            raise ValueError("debounce_seconds must be nonnegative")
        if retry_attempts < 1:
            raise ValueError("retry_attempts must be at least 1")
        if retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds must be nonnegative")

        self.debounce_seconds = debounce_seconds
        self.stable_checks = stable_checks
        self.stable_poll_seconds = stable_poll_seconds
        self.stable_timeout_seconds = stable_timeout_seconds
        self.retry_attempts = retry_attempts
        self.retry_delay_seconds = retry_delay_seconds
        self.ingest = ingest

        self._queue: queue.Queue[Path | None] = queue.Queue()
        self._lock = threading.Lock()
        self._timers: dict[Path, threading.Timer] = {}
        self._active: set[Path] = set()
        self._dirty: set[Path] = set()
        self._stopping = False
        self._worker = threading.Thread(
            target=self._work, name="qdrant-ingest-worker", daemon=True
        )

    def start(self) -> None:
        self._worker.start()

    def schedule(self, path: str | Path) -> None:
        source = Path(path).resolve()
        if not is_supported_file(source):
            return

        with self._lock:
            if self._stopping:
                return
            if source in self._active:
                self._dirty.add(source)
                return
            old_timer = self._timers.pop(source, None)
            if old_timer:
                old_timer.cancel()
            timer = threading.Timer(
                self.debounce_seconds,
                lambda: self._enqueue(source, timer),
            )
            timer.daemon = True
            self._timers[source] = timer
            timer.start()

    def stop(self) -> None:
        with self._lock:
            self._stopping = True
            for timer in self._timers.values():
                timer.cancel()
            self._timers.clear()
        self._queue.put(None)
        self._worker.join()

    def _enqueue(self, source: Path, timer: threading.Timer) -> None:
        with self._lock:
            if self._timers.get(source) is not timer:
                return
            self._timers.pop(source, None)
            if self._stopping:
                return
            if source in self._active:
                self._dirty.add(source)
                return
            self._active.add(source)
            self._queue.put(source)

    def _ingest_with_retries(self, source: Path) -> None:
        wait_until_stable(
            source,
            stable_checks=self.stable_checks,
            poll_interval=self.stable_poll_seconds,
            timeout=self.stable_timeout_seconds,
        )
        for attempt in range(1, self.retry_attempts + 1):
            try:
                self.ingest(source)
                LOGGER.info("Ingested %s", source)
                return
            except Exception:
                if attempt == self.retry_attempts:
                    raise
                delay = self.retry_delay_seconds * (2 ** (attempt - 1))
                LOGGER.exception(
                    "Ingestion attempt %s/%s failed for %s; retrying in %.1f seconds",
                    attempt,
                    self.retry_attempts,
                    source,
                    delay,
                )
                time.sleep(delay)

    def _work(self) -> None:
        while True:
            source = self._queue.get()
            if source is None:
                self._queue.task_done()
                return
            try:
                self._ingest_with_retries(source)
            except Exception:
                LOGGER.exception("Failed to ingest %s", source)
            finally:
                with self._lock:
                    if source in self._dirty and not self._stopping:
                        self._dirty.remove(source)
                        self._queue.put(source)
                    else:
                        self._dirty.discard(source)
                        self._active.discard(source)
                self._queue.task_done()


class IngestEventHandler(FileSystemEventHandler):
    def __init__(self, coordinator: IngestionCoordinator) -> None:
        self.coordinator = coordinator

    def _schedule_event_path(self, path: str, is_directory: bool) -> None:
        source = Path(path)
        if is_directory or source.is_dir():
            if source.exists():
                for item in source.rglob("*"):
                    if item.is_file() and is_supported_file(item):
                        self.coordinator.schedule(item)
            return
        if is_supported_file(source):
            self.coordinator.schedule(source)

    def on_created(self, event: FileSystemEvent) -> None:
        self._schedule_event_path(event.src_path, event.is_directory)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule_event_path(event.src_path, False)

    def on_moved(self, event: FileSystemEvent) -> None:
        self._schedule_event_path(event.dest_path, event.is_directory)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch a folder and ingest new PDF, TXT, and Markdown files into Qdrant."
    )
    parser.add_argument("--watch-dir", type=Path, default=DEFAULT_RAW_PDF_DIR)
    parser.add_argument("--debounce-seconds", type=float, default=1.0)
    parser.add_argument("--stable-checks", type=int, default=2)
    parser.add_argument("--stable-poll-seconds", type=float, default=1.0)
    parser.add_argument("--stable-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--retry-attempts", type=int, default=3)
    parser.add_argument("--retry-delay-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if args.stable_checks < 1 or args.retry_attempts < 1:
        parser.error("--stable-checks and --retry-attempts must be at least 1")
    if (
        args.debounce_seconds < 0
        or args.stable_poll_seconds < 0
        or args.stable_timeout_seconds <= 0
        or args.retry_delay_seconds < 0
    ):
        parser.error("delays must be nonnegative and timeout must be positive")
    return args


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    watch_dir = args.watch_dir.resolve()
    watch_dir.mkdir(parents=True, exist_ok=True)

    coordinator = IngestionCoordinator(
        debounce_seconds=args.debounce_seconds,
        stable_checks=args.stable_checks,
        stable_poll_seconds=args.stable_poll_seconds,
        stable_timeout_seconds=args.stable_timeout_seconds,
        retry_attempts=args.retry_attempts,
        retry_delay_seconds=args.retry_delay_seconds,
    )
    observer = Observer()
    observer.schedule(IngestEventHandler(coordinator), str(watch_dir), recursive=True)
    coordinator.start()
    observer.start()
    LOGGER.info("Watching %s", watch_dir)

    try:
        while observer.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        LOGGER.info("Stopping watcher")
    finally:
        observer.stop()
        observer.join()
        coordinator.stop()


if __name__ == "__main__":
    main()
