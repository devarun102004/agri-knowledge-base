import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.watch_ingest import (
    IngestEventHandler,
    IngestionCoordinator,
    is_supported_file,
    wait_until_stable,
)


class WatchIngestTests(unittest.TestCase):
    def test_supported_suffixes_are_detected_case_insensitively(self) -> None:
        self.assertTrue(is_supported_file("crop.PDF"))
        self.assertTrue(is_supported_file("crop.md"))
        self.assertTrue(is_supported_file("crop.txt"))
        self.assertFalse(is_supported_file("crop.csv"))

    def test_wait_until_stable_returns_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "crop.pdf"
            path.write_bytes(b"pdf content")

            stable_path = wait_until_stable(
                path,
                stable_checks=2,
                poll_interval=0,
                timeout=1,
            )

        self.assertEqual(stable_path, path)

    def test_event_handler_schedules_supported_file_events(self) -> None:
        coordinator = Mock()
        handler = IngestEventHandler(coordinator)

        handler.on_created(SimpleNamespace(src_path="/tmp/crop.pdf", is_directory=False))
        handler.on_modified(SimpleNamespace(src_path="/tmp/ignore.csv", is_directory=False))
        handler.on_moved(
            SimpleNamespace(
                dest_path="/tmp/new_crop.md",
                is_directory=False,
            )
        )

        self.assertEqual(
            [call.args[0] for call in coordinator.schedule.call_args_list],
            [Path("/tmp/crop.pdf").resolve(), Path("/tmp/new_crop.md").resolve()],
        )

    def test_coordinator_ingests_scheduled_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "crop.txt"
            path.write_text("guidance", encoding="utf-8")
            ingested = threading.Event()
            ingested_paths: list[Path] = []

            def record_ingestion(source: Path) -> None:
                ingested_paths.append(source)
                ingested.set()

            coordinator = IngestionCoordinator(
                debounce_seconds=0,
                stable_checks=1,
                stable_poll_seconds=0,
                stable_timeout_seconds=1,
                retry_attempts=1,
                ingest=record_ingestion,
            )
            coordinator.start()
            coordinator.schedule(path)
            completed = ingested.wait(timeout=2)
            coordinator.stop()

        self.assertTrue(completed)
        self.assertEqual(ingested_paths, [path.resolve()])


if __name__ == "__main__":
    unittest.main()
