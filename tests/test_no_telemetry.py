"""The gateway never phones home: third-party telemetry is off by default.

onnxruntime (loaded for the memory index's embedder) ships Microsoft's 1DS
telemetry client and posts to an external collector unless disabled; chromadb
has its own anonymized telemetry switch. PUBLIC MIRROR: neutral placeholders.
"""
from __future__ import annotations

import os
import subprocess
import sys


def _fresh_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("ORT_DISABLE_TELEMETRY", "ANONYMIZED_TELEMETRY"):
        env.pop(k, None)
    return env


def test_importing_memory_disables_telemetry_in_a_fresh_process():
    out = subprocess.run(
        [sys.executable, "-c",
         "import os, claw.memory; "
         "print(os.environ['ORT_DISABLE_TELEMETRY'], os.environ['ANONYMIZED_TELEMETRY'])"],
        env=_fresh_env(), capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["1", "False"]


def test_an_operator_can_still_turn_it_on():
    env = _fresh_env() | {"ORT_DISABLE_TELEMETRY": "0"}
    out = subprocess.run(
        [sys.executable, "-c", "import os, claw.memory; print(os.environ['ORT_DISABLE_TELEMETRY'])"],
        env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "0"


def test_chroma_client_is_built_with_telemetry_off(tmp_path, monkeypatch):
    from claw import memory
    seen = {}

    def fake_client(path, settings=None):
        seen["settings"] = settings
        return object()

    monkeypatch.setattr(memory.chromadb, "PersistentClient", fake_client)
    monkeypatch.setattr(memory.embedding_functions, "DefaultEmbeddingFunction", lambda: object())
    memory.MemoryIndex("agent-1", tmp_path).warmup()
    assert seen["settings"].anonymized_telemetry is False
