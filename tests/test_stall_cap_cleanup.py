"""Regression tests for long-job robustness: stall guard, output cap, agy cleanup.

Incident (3 Dec 2026, Gemini 4 Neon XHigh job): one agy call hung silently
for 30 min until Hermes' whole-request stale kill, one call generated 129k
output tokens over 19 min, and agy workers outlived their sessions (one for
12+ hours). These tests drive the REAL client against a fake ``agy``
executable (a small Python script speaking stream-json), so process
spawning, killing and pipe EOF are exercised for real.
"""

import gc
import json
import os
import stat
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import client as client_mod  # noqa: E402
from client import AntigravityClient  # noqa: E402

MODEL = "gemini-4-neon-high"
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
MESSAGES = [{"role": "user", "content": "go"}]

_FAKE_AGY = textwrap.dedent('''\
    import json, sys, time
    MODE = {mode!r}
    def emit(obj):
        sys.stdout.write(json.dumps(obj) + "\\n"); sys.stdout.flush()
    def step(**kw):
        emit({{"event": "step_update", "step_update": dict(conversation_id="c1", step_type="agent_response", **kw)}})
    for line in sys.stdin:
        if not line.strip():
            continue
        emit({{"event": "init", "conversation_id": "c1", "init": {{}}}})
        if MODE == "hang":
            time.sleep(3600)
        elif MODE == "endless_text":
            while True:
                step(text_delta="x" * 400); time.sleep(0.001)
        elif MODE == "toolcall_then_junk":
            call = {{"id": "call_1", "type": "function",
                    "function": {{"name": "read_file", "arguments": {{"path": "/tmp/a"}}}}}}
            step(text_delta="<tool_call>" + json.dumps(call) + "</tool_call>")
            while True:
                step(text_delta="junk " * 80); time.sleep(0.001)
        elif MODE == "answer":
            step(text_delta="hello")
            emit({{"event": "result", "result": {{"conversation_id": "c1", "status": "SUCCESS",
                   "usage": {{"input_tokens": 10, "output_tokens": 2}}}}}})
''')


def _make_fake_agy(directory: str, mode: str) -> str:
    path = os.path.join(directory, f"fake-agy-{mode}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"#!{sys.executable}\n" + _FAKE_AGY.format(mode=mode))
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    return path


def _alive(proc) -> bool:
    return proc is not None and proc.poll() is None


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="agy-fake-")
        self.addCleanup(self._tmp.cleanup)
        auth = patch.object(client_mod, "is_authenticated", return_value=True)
        auth.start()
        self.addCleanup(auth.stop)
        self.clients = []

    def tearDown(self):
        for c in self.clients:
            c.close()

    def make_client(self, mode: str, **env) -> AntigravityClient:
        env_patch = patch.dict(os.environ, {k: str(v) for k, v in env.items()})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        c = AntigravityClient(command=_make_fake_agy(self._tmp.name, mode),
                              cwd=tempfile.mkdtemp(dir=self._tmp.name))
        self.clients.append(c)
        return c


class StallGuardTests(_Base):
    def test_silent_agy_is_killed_after_idle_timeout_not_request_timeout(self):
        c = self.make_client("hang", ANTIGRAVITY_IDLE_TIMEOUT_SECONDS=2)
        start = time.monotonic()
        with self.assertRaises(RuntimeError) as ctx:
            c.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=1800)
        elapsed = time.monotonic() - start
        self.assertIn("agy stalled", str(ctx.exception))
        self.assertLess(elapsed, 15, "stall must surface after ~2s, not the 1800s request timeout")
        self.assertIsNone(c._worker_proc, "the hung worker must be retired")
        self.assertFalse(any(_alive(p) for p in c._active_processes))

    def test_idle_timeout_zero_disables_the_guard(self):
        c = self.make_client("hang", ANTIGRAVITY_IDLE_TIMEOUT_SECONDS=0)
        start = time.monotonic()
        with self.assertRaises(RuntimeError) as ctx:
            c.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=3)
        self.assertNotIn("agy stalled", str(ctx.exception))
        self.assertGreaterEqual(time.monotonic() - start, 2.5)


class OutputCapTests(_Base):
    def test_endless_text_is_stopped_at_the_cap_as_length(self):
        c = self.make_client("endless_text", ANTIGRAVITY_MAX_OUTPUT_TOKENS=2000)
        worker_box = {}
        orig_spawn = c._get_or_spawn_worker

        def spy(*a, **kw):
            worker_box["proc"] = orig_spawn(*a, **kw)
            return worker_box["proc"]

        c._get_or_spawn_worker = spy
        start = time.monotonic()
        resp = c.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=120)
        self.assertLess(time.monotonic() - start, 30)
        self.assertEqual(resp.choices[0].finish_reason, "length")
        time.sleep(0.2)
        self.assertFalse(_alive(worker_box["proc"]), "runaway agy must be killed")
        self.assertIsNone(c._worker_proc)

    def test_complete_tool_calls_survive_a_capped_turn(self):
        c = self.make_client("toolcall_then_junk", ANTIGRAVITY_MAX_OUTPUT_TOKENS=2000)
        resp = c.chat.completions.create(model=MODEL, messages=MESSAGES, tools=TOOLS, timeout=120)
        self.assertEqual(resp.choices[0].finish_reason, "tool_calls")
        calls = resp.choices[0].message.tool_calls
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].function.name, "read_file")
        self.assertIsNone(c._worker_proc)

    def test_normal_turn_is_not_capped(self):
        c = self.make_client("answer", ANTIGRAVITY_MAX_OUTPUT_TOKENS=2000)
        resp = c.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=60)
        self.assertEqual(resp.choices[0].finish_reason, "stop")
        self.assertEqual(resp.choices[0].message.content, "hello")
        self.assertTrue(_alive(c._worker_proc), "a healthy worker stays for the next turn")


class CleanupTests(_Base):
    def test_cancel_from_another_thread_kills_agy_and_fails_the_turn_fast(self):
        c = self.make_client("hang", ANTIGRAVITY_IDLE_TIMEOUT_SECONDS=0)
        result = {}

        def run():
            try:
                c.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=600)
            except Exception as exc:  # noqa: BLE001
                result["exc"] = exc

        t = threading.Thread(target=run, daemon=True)
        t.start()
        deadline = time.monotonic() + 10
        while c._worker_proc is None and time.monotonic() < deadline:
            time.sleep(0.05)
        proc = c._worker_proc
        self.assertIsNotNone(proc)
        time.sleep(0.5)
        c.cancel()
        t.join(timeout=10)
        self.assertFalse(t.is_alive(), "request thread must unblock after cancel()")
        self.assertIsInstance(result.get("exc"), RuntimeError)
        self.assertFalse(_alive(proc))
        self.assertFalse(c.is_closed, "cancel() keeps the client usable")

    def test_idle_worker_is_retired(self):
        c = self.make_client("answer", ANTIGRAVITY_WORKER_IDLE_SECONDS=1)
        c.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=60)
        proc = c._worker_proc
        self.assertTrue(_alive(proc))
        deadline = time.monotonic() + 10
        while _alive(proc) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(_alive(proc), "idle worker must be killed by the reaper")
        self.assertIsNone(c._worker_proc)
        # The client still works: the next turn respawns a worker.
        resp = c.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=60)
        self.assertEqual(resp.choices[0].message.content, "hello")

    def test_dropped_client_kills_its_worker_on_gc(self):
        c = self.make_client("answer", ANTIGRAVITY_WORKER_IDLE_SECONDS=0)
        self.clients.remove(c)
        c.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=60)
        proc = c._worker_proc
        self.assertTrue(_alive(proc))
        del c
        gc.collect()
        deadline = time.monotonic() + 5
        while _alive(proc) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(_alive(proc), "a client dropped without close() must not orphan agy")


if __name__ == "__main__":
    unittest.main()
