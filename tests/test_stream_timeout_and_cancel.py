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
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import httpx

import client as client_module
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


class _BlockingPipeStdout:
    """A real pipe standing in for agy's stdout, so ``readline()`` blocks.

    A scripted ``MagicMock`` cannot block: an exhausted ``side_effect`` list
    raises ``StopIteration`` immediately, which is what made the previous
    version of the cancel test pass without ever exercising a wedged read.
    Here the read end is a genuine pipe, so ``readline()`` blocks the reader
    thread exactly like a stuck ``agy`` does, and ``release()`` closes the
    write end -- the same EOF the kernel delivers when the child dies, which
    is the only thing that can end that read.
    """

    def __init__(self, entered: threading.Event) -> None:
        read_fd, self._write_fd = os.pipe()
        self._file = os.fdopen(read_fd, "r", encoding="utf-8", errors="replace")
        self._entered = entered

    def readline(self, *args, **kwargs) -> str:
        self._entered.set()
        return self._file.readline(*args, **kwargs)

    def close(self) -> None:
        self._file.close()

    def release(self) -> None:
        """The child's end of the pipe closes (EOF); idempotent."""
        write_fd, self._write_fd = self._write_fd, None
        if write_fd is not None:
            os.close(write_fd)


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

    def complete(self, *, proc=None, timeout=None):
        """Run one non-streaming turn so the client holds a live worker."""
        proc = proc or _mock_proc(_turn_lines("answer"))
        with patch("client.subprocess.Popen", return_value=proc):
            return self.client.chat.completions.create(
                model=MODEL, messages=list(MESSAGES), stream=False, timeout=timeout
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
        # stream=False never yields chunks: it goes through
        # collect_stream_completion, so the budget can only be observed where
        # AntigravityStream is constructed. Pin the resolution on THIS path --
        # before the fix the turn silently resolved to the 300s default even
        # though the caller asked for a 900s read budget.
        captured: dict = {}
        real_stream = client_module.AntigravityStream

        def spy(**kwargs):
            captured["timeout"] = kwargs["timeout"]
            return real_stream(**kwargs)

        with patch("client.AntigravityStream", side_effect=spy):
            response, _proc = self.complete(
                timeout=httpx.Timeout(connect=60, read=900, write=30, pool=60)
            )
        self.assertEqual(captured["timeout"], 900.0)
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
        # The reader must be GENUINELY wedged: a real pipe means readline()
        # blocks until the child's end closes, which is what a hung agy does.
        # `entered` proves the read is in flight before cancel() is called; a
        # scripted mock could never produce that state (it raises
        # StopIteration instead), which is how this case used to pass green
        # while never exercising the code under test.
        entered = threading.Event()
        stdout = _BlockingPipeStdout(entered)
        self.addCleanup(stdout.close)
        self.addCleanup(stdout.release)  # unblock any reader still stuck
        proc = _mock_proc([])
        proc.stdout = stdout
        proc.terminate.side_effect = stdout.release  # child death = EOF on the pipe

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
        self.assertTrue(entered.wait(timeout=2), "the reader never reached a blocking readline()")
        self.assertTrue(reader.is_alive(), "the reader was not blocked, nothing to unblock")
        self.assertEqual(chunks, [], "a wedged agy produced chunks before cancel()")

        started = time.monotonic()
        self.client.cancel()
        reader.join(timeout=2)
        elapsed = time.monotonic() - started

        self.assertFalse(
            reader.is_alive(),
            f"cancel() did not unblock the blocked reader within {elapsed:.2f}s",
        )
        self.assertTrue(proc.terminate.called, "cancel() never terminated the blocked child")
        self.assertFalse(
            [exc for exc in failure if isinstance(exc, StopIteration)],
            f"the reader died on StopIteration, not on cancel(): {failure!r}",
        )

    def test_cancel_never_raises_even_if_termination_explodes(self):
        self.complete()
        with patch.object(self.client, "_terminate_process", side_effect=RuntimeError("boom")):
            self.client.cancel()  # must not propagate into the interrupt path
        self.assertIsNone(self.client._worker_proc)


if __name__ == "__main__":
    unittest.main()
