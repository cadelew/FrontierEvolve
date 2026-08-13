"""Untrusted candidate RPC worker.

This file is executed under the strict Seatbelt profile. It imports exactly
one candidate and exposes its callable symbols over length-prefixed JSON. The
trusted evaluator lives in the parent process and never enters this sandbox.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import struct
import sys
import time
import traceback
import types

_MAX_FRAME = 64 * 1024 * 1024
_TRACEBACK_LIMIT = 4000
_STARTED_AT = time.monotonic()
_TIME_BUDGET_ENV = "FRONTIER_TIME_BUDGET_S"


def _load(path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("frontier_candidate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load candidate from {path!r}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_exact(fd: int, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_frame(fd: int) -> dict[str, object]:
    size = struct.unpack("!I", _read_exact(fd, 4))[0]
    if size > _MAX_FRAME:
        raise ValueError(f"RPC frame too large: {size}")
    value = json.loads(_read_exact(fd, size))
    if not isinstance(value, dict):
        raise ValueError("RPC request must be an object")
    return value


def _write_frame(fd: int, payload: dict[str, object]) -> None:
    data = json.dumps(payload, allow_nan=False).encode("utf-8")
    frame = struct.pack("!I", len(data)) + data
    offset = 0
    while offset < len(frame):
        offset += os.write(fd, frame[offset:])


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        return 2
    request_fd, response_fd = int(argv[1]), int(argv[2])
    candidate_path = argv[3]
    required = tuple(json.loads(argv[4]))
    try:
        module = _load(candidate_path)
        missing = [name for name in required if not callable(getattr(module, name, None))]
        if missing:
            raise AttributeError(f"missing callable required symbols: {', '.join(missing)}")
    except SyntaxError:
        _write_frame(
            response_fd,
            {"kind": "import_error", "error_type": "no_parse", "traceback": traceback.format_exc()[-_TRACEBACK_LIMIT:]},
        )
        return 0
    except BaseException:
        _write_frame(
            response_fd,
            {
                "kind": "import_error",
                "error_type": "no_compile",
                "traceback": traceback.format_exc()[-_TRACEBACK_LIMIT:],
            },
        )
        return 0

    budget = os.environ.get(_TIME_BUDGET_ENV)
    if budget is not None:
        with contextlib.suppress(ValueError):
            os.environ[_TIME_BUDGET_ENV] = f"{max(0.0, float(budget) - (time.monotonic() - _STARTED_AT)):g}"

    _write_frame(response_fd, {"kind": "ready"})
    while True:
        try:
            request = _read_frame(request_fd)
        except EOFError:
            return 0
        try:
            name = request["name"]
            args = request.get("args", [])
            kwargs = request.get("kwargs", {})
            if not isinstance(name, str) or not isinstance(args, list) or not isinstance(kwargs, dict):
                raise TypeError("invalid candidate call frame")
            fn = getattr(module, name)
            if not callable(fn):
                raise TypeError(f"candidate symbol {name!r} is not callable")
            value = fn(*args, **kwargs)
            _write_frame(response_fd, {"kind": "return", "value": value})
        except BaseException:
            _write_frame(
                response_fd,
                {"kind": "call_error", "traceback": traceback.format_exc()[-_TRACEBACK_LIMIT:]},
            )


if __name__ == "__main__":
    sys.exit(main(sys.argv))
