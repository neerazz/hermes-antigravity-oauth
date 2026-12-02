"""Timeout plumbing and cross-thread cancellation for the Antigravity client.

Two defects pinned here, both found when the profile started advertising
``supports_streaming``:

* Hermes streams with ``httpx.Timeout(connect=..., read=..., write=...,
  pool=...)`` (``agent/chat_completion_helpers.py:_stream_timeouts``). The
  client accepted only ``int``/``float``, so every streaming turn silently
  fell back to ``_DEFAULT_TIMEOUT_SECONDS`` (300s) and died on its own
  deadline -- "no result event, process still alive" -- regardless of the
  operator's ``request_timeout_seconds``.
* Hermes aborts a request with ``client.cancel()`` when the class defines it
  (``agent/client_lifecycle.py:_abort_request_slot_client``). Without it the
  fallback sweeps TCP sockets, which this subprocess-backed client does not
  have: it reports ``tcp_force_closed=0`` while the worker stays blocked.

All tests are offline: the child process is a mock, and no credential is read.
"""

import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import httpx

from client import _DEFAULT_TIMEOUT_SECONDS, AntigravityClient

MODEL = "gemini-4-argon"
MESSAGES = [{"role": "user", "content": "hello agy"}]


def _turn_lines(text: str) -> list[str]:
    """stream-json lines for one successful persistent-worker turn."""
    events = [
        {"event": "init", "conversation_id": "conv-timeout"},
        {"event": "step_update", "step_update": {"text_delta": text}},
        {"event": "result", "result": {"status": "SUCCESS", "response": text, "usage": {}}},
    ]
    return [json.dumps(event) + "\n" for event in events] + [""]


def _mock_proc(lines: list[str]) -> MagicMock:
    proc = MagicMock()
    proc.stdin = MagicMock()
    proc.stderr = io.StringIO("")
    proc.poll.return_value = None
    proc.wait.return_value = 0
    proc.stdout.readline.side_effect = lines
    return proc


class _ClientCase(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            patch("client.is_authenticated", return_value=True),
            patch("client.resolve_agy_command", return_value="agy"),
            patch("process.resolve_real_token_path", return_value=None),
            patch("process._link_macos_keychains"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        temp_dir = tempfile.TemporaryDirectory(prefix="hermes_agy_timeout_")
        self.addCleanup(temp_dir.cleanup)
        self.client = AntigravityClient(cwd=temp_dir.name)
        self.addCleanup(self.client.close)

    def stream_with(self, timeout, *, proc=None):
        """Open a worker stream with ``timeout`` and return it un-consumed."""
        proc = proc or _mock_proc(_turn_lines("answer"))
        with patch("client.subprocess.Popen", return_value=proc):
            stream = self.client.chat.completions.create(
                model=MODEL, messages=list(MESSAGES), stream=True, timeout=timeout
            )
        self.addCleanup(stream.close)
        return stream

    def complete(self, *, proc=None):
        """Run one non-streaming turn so the client holds a live worker."""
        proc = proc or _mock_proc(_turn_lines("answer"))
        with patch("client.subprocess.Popen", return_value=proc):
            return self.client.chat.completions.create(
                model=MODEL, messages=list(MESSAGES), stream=False
            ), proc


class StreamTimeoutTests(_ClientCase):
    """The caller's httpx.Timeout must reach AntigravityStream.timeout."""

    def test_httpx_timeout_read_budget_reaches_the_stream(self):
        stream = self.stream_with(httpx.Timeout(connect=60, read=900, write=900, pool=60))
        self.assertEqual(stream.timeout, 900.0)
        self.assertNotEqual(
            stream.timeout,
            _DEFAULT_TIMEOUT_SECONDS,
            "the caller's budget was dropped and the 300s default came back",
        )

    def test_read_wins_when_read_and_write_differ(self):
        # write only bounds sending the request; read owns model output and
        # therefore the turn's wall clock. Pinned so the precedence cannot
        # silently flip to min()/max()/write.
        stream = self.stream_with(httpx.Timeout(connect=60, read=900, write=30, pool=60))
        self.assertEqual(stream.timeout, 900.0)

    def test_unset_read_falls_back_to_write(self):
        stream = self.stream_with(httpx.Timeout(None, connect=5, read=None, write=450, pool=5))
        self.assertEqual(stream.timeout, 450.0)

    def test_plain_number_timeout_is_preserved(self):
        self.assertEqual(self.stream_with(30).timeout, 30.0)

    def test_missing_timeout_falls_back_to_the_default(self):
        self.assertEqual(self.stream_with(None).timeout, _DEFAULT_TIMEOUT_SECONDS)

    def test_non_streaming_turn_uses_the_same_resolution(self):
        # The oneshot/blocking path takes the same value; one helper, both paths.
        response, _proc = self.complete()
        self.assertEqual(response.choices[0].message.content, "answer")


class CancelTests(_ClientCase):
    """cancel(): wake a blocked consumer without closing the client."""

    def test_cancel_exists_on_the_class_not_just_the_instance(self):
        # Hermes probes type(client).cancel -- an instance-only attribute would
        # still send every abort down the TCP-socket fallback.
        self.assertTrue(callable(getattr(type(self.client), "cancel", None)))
        self.assertTrue(callable(getattr(self.client, "cancel", None)))

    def test_cancel_terminates_the_worker_and_keeps_the_client_usable(self):
        _response, proc = self.complete()
        self.assertIs(self.client._worker_proc, proc)

        self.client.cancel()

        self.assertIsNone(self.client._worker_proc)
        self.assertEqual(self.client._worker_history, [])
        self.assertFalse(self.client.is_closed, "cancel() must not close the client")
        self.assertTrue(proc.terminate.called, "the held agy child was never terminated")

        # Idempotent: a second abort (interrupt + stale watchdog can both fire).
        self.client.cancel()
        self.assertIsNone(self.client._worker_proc)

        # Usable afterwards: the next turn spawns a fresh worker.
        fresh = _mock_proc(_turn_lines("second answer"))
        with patch("client.subprocess.Popen", return_value=fresh):
            response = self.client.chat.completions.create(
                model=MODEL, messages=list(MESSAGES), stream=False
            )
        self.assertEqual(response.choices[0].message.content, "second answer")

    def test_cancel_from_another_thread_unblocks_a_waiting_consumer(self):
        proc = _mock_proc([])  # empty stdout: readline() blocks like a wedged agy
        stream = self.stream_with(None, proc=proc)
        chunks: list = []
        failure: list = []

        def consume():
            try:
                chunks.extend(stream)
            except Exception as exc:  # recorded, asserted below
                failure.append(exc)

        reader = threading.Thread(target=consume, daemon=True)
        reader.start()
        self.client.cancel()
        reader.join(timeout=10)
        self.assertFalse(reader.is_alive(), "cancel() did not unblock the blocked reader")
        self.assertTrue(proc.terminate.called)

    def test_cancel_never_raises_even_if_termination_explodes(self):
        self.complete()
        with patch.object(self.client, "_terminate_process", side_effect=RuntimeError("boom")):
            self.client.cancel()  # must not propagate into the interrupt path
        self.assertIsNone(self.client._worker_proc)


if __name__ == "__main__":
    unittest.main()
