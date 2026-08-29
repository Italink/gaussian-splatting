import json
import sys
from datetime import datetime, timezone
from typing import Any, TextIO

from .contract import EVENT_SCHEMA


EVENT_TYPES = {
    "lifecycle",
    "progress",
    "metric",
    "density",
    "resource",
    "warning",
    "failure",
    "terminal",
}


class EventProtocolError(RuntimeError):
    pass


class EventWriter:
    def __init__(self, stream: TextIO | None = None):
        self._stream = stream or sys.stdout
        self._sequence = 0
        self._terminal_written = False

    @property
    def terminal_written(self) -> bool:
        return self._terminal_written

    def emit(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if event_type not in EVENT_TYPES:
            raise EventProtocolError(f"Unsupported event type: {event_type}")
        if self._terminal_written:
            raise EventProtocolError("No event may follow terminal")
        if event_type == "terminal":
            status = payload.get("status")
            if status not in {"succeeded", "failed", "cancelled"}:
                raise EventProtocolError("Terminal status is invalid")
            if isinstance(payload.get("exit_code"), bool) or not isinstance(payload.get("exit_code"), int):
                raise EventProtocolError("Terminal exit_code must be an integer")
            self._terminal_written = True

        self._sequence += 1
        event = {
            "schema": EVENT_SCHEMA,
            "sequence": self._sequence,
            "type": event_type,
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "payload": payload,
        }
        self._stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._stream.flush()
        return event
