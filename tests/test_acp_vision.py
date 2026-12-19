"""Offline tests for the vision_analyze lane; no account or agy required."""
import asyncio
import base64
import os
import subprocess
import tempfile
import threading
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client import AntigravityClient


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.client = object.__new__(AntigravityClient)
        self.client.is_closed = False
        self.client._command = 'agy'
        self.client._cwd = '/unused'
        self.client._child_env = lambda: {}
        self.lock = MagicMock()
        self.client._worker_lock = self.lock
        self.payload = base64.b64encode(b'\x89PNG\r\n\x1a\n' + bytes(250000)).decode()
        self.url = {'url': 'data:image/png;base64,' + self.payload}
        self.image = {'type': 'image_url', 'image_url': self.url}
        self.parts = [{'type': 'text', 'text': 'read'}, self.image]

    def call(self, model, **kwargs):
        return self.client._create_chat_completion(model=model, messages=[{'role': 'user', 'content': self.parts}], **kwargs)

    @patch('client.is_authenticated', return_value=True)
    def test_full_image_and_exact_model(self, _auth):
        async def check():
            with patch('acp_vision.describe', return_value='readout') as send:
                for model in ('gemini-4-neon-high', 'gemini-4-carbon-low'):
                    response = await self.call(model)
                    self.assertEqual(response.choices[0].message.content, 'readout')
                    self.assertEqual(response.model, model)
                    _, selected, blocks, _ = send.call_args.args
                    self.assertEqual(selected, model)
                    self.assertEqual(blocks, [self.parts[0], {'type': 'image', 'mimeType': 'image/png', 'data': self.payload}])
        asyncio.run(check())

    def test_invalid_input_does_not_start_a_worker(self):
        for url in ('data:image/png;base64,??', 'https://example.invalid/private', 'file:///private'):
            self.url['url'] = url
            with self.assertRaises(ValueError) as err:
                self.call('gemini-4-neon-high')
            self.assertNotIn(url, str(err.exception))
        self.lock.acquire.assert_not_called()

    def test_no_silent_model_fallback(self):
        from acp_vision import request_image
        send = MagicMock()
        with self.assertRaisesRegex(ValueError, 'model'):
            request_image({'sessionId': 's', 'models': {'availableModels': [{'modelId': 'other'}]}}, send, 'missing', [])
        send.assert_not_called()

    def test_watchdog_covers_blocked_writer_and_reaps_process(self):
        from acp_vision import managed_process
        self.client._lock = threading.RLock()
        self.client._active_processes = set()
        proc = MagicMock()
        proc.poll.return_value = None
        stopped = threading.Event()
        with patch('acp_vision.subprocess.Popen', return_value=proc), \
                patch('acp_vision.stop_group', side_effect=lambda p: stopped.set()), \
                patch.object(self.client, '_terminate_process') as terminate:
            with tempfile.TemporaryDirectory() as cwd, managed_process(self.client, cwd, 0.05) as child:
                self.assertIn(child, self.client._active_processes)
                self.assertTrue(stopped.wait(2))
            terminate.assert_called_once_with(proc)
            self.assertFalse(self.client._active_processes)

    @unittest.skipUnless(os.name == 'posix', 'POSIX process groups')
    def test_watchdog_when_leader_exits_with_inherited_stdin(self):
        from acp_vision import stop_group
        script = ('import subprocess, sys; '
                  'subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])')
        with subprocess.Popen([sys.executable, '-c', script], stdin=subprocess.PIPE,
                              start_new_session=True) as proc:
            proc.wait(timeout=3)
            def write_image():
                assert proc.stdin is not None
                try:
                    proc.stdin.write(bytes(4 * 1024 * 1024))
                except BrokenPipeError:
                    pass
            writer = threading.Thread(target=write_image, daemon=True)
            writer.start()
            writer.join(0.1)
            self.assertTrue(writer.is_alive())
            # Simulate the old two poll checks straddling the leader's exit.
            with patch.object(proc, 'poll', side_effect=[None, 0]) as poll:
                stop_group(proc)
                writer.join(1)
                self.assertFalse(writer.is_alive())
                poll.assert_not_called()

    def test_close_owns_vision_child(self):
        from acp_vision import managed_process
        self.client._lock = threading.RLock()
        self.client._active_processes = set()
        with patch('acp_vision.subprocess.Popen') as spawn, \
                patch('acp_vision.stop_group'), \
                patch.object(self.client, '_terminate_worker_locked'), \
                patch.object(self.client, '_remove_temp_dir'), \
                patch.object(self.client, '_terminate_process') as terminate:
            with tempfile.TemporaryDirectory() as cwd, managed_process(self.client, cwd, 30):
                self.client.close()
                terminate.assert_called_once_with(spawn.return_value)
            terminate.assert_called_once()

    @unittest.skipUnless(os.name == 'posix', 'POSIX process groups')
    def test_exit_with_inherited_stdout(self):
        from acp_vision import managed_process
        self.client._lock = threading.RLock()
        self.client._active_processes = set()
        launch = subprocess.Popen
        def spawn(args, **kwargs):
            return launch(['/bin/sh', '-c', 'sleep 4 & echo ready'], **kwargs)
        with tempfile.TemporaryDirectory() as cwd, patch('acp_vision.subprocess.Popen', side_effect=spawn):
            with managed_process(self.client, cwd, 10) as proc:
                self.assertEqual(proc.stdout.readline().strip(), 'ready')
                reader = threading.Thread(target=proc.stdout.read, daemon=True)
                reader.start()
                proc.wait(timeout=2)
                reader.join(0.1)
                self.assertTrue(reader.is_alive())
                import time
                start = time.monotonic()
            self.assertLess(time.monotonic() - start, 2)
            reader.join(1)
            self.assertFalse(reader.is_alive())

    def test_startup_recovery_and_deadline(self):
        from acp_vision import describe
        from contextlib import contextmanager
        import types
        self.client._lock = threading.RLock()
        self.client._active_processes = set()
        cases = ['empty', 'stall', 'missing', 'prompt', 'closed', 'crash']
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as d:
                self.client._cwd = d
                calls = []
                starts = []
                class FakeACP:
                    def __init__(self, **kw): pass
                    def close(self): pass
                    @contextmanager
                    def _session(self, seconds, **kw):
                        starts.append(seconds)
                        if case == 'stall' and len(starts) == 1:
                            raise TimeoutError('Timed out waiting for session/new')
                        if case == 'closed':
                            raise RuntimeError('Antigravity client closed')
                        if case == 'crash':
                            raise RuntimeError('process exited early: private')
                        ids = ['exact']
                        if case == 'empty' and len(starts) == 1: ids = []
                        if case == 'missing': ids = ['different']
                        def send(method, params, **kw):
                            calls.append(method)
                            if method == 'session/prompt':
                                if case == 'prompt':
                                    proc.expired.wait(2)
                                    raise RuntimeError('process exited early: private')
                                kw['text_parts'].append('readout')
                                return {'stopReason': 'end_turn'}
                        yield {'sessionId': 's', 'models': {'availableModels': [{'modelId': m} for m in ids]}}, send
                proc = MagicMock()
                proc.expired = threading.Event()
                with patch.dict(sys.modules, {'agent.acp_client': types.SimpleNamespace(ACPClient=FakeACP)}), \
                     patch('acp_vision.subprocess.Popen', return_value=proc), \
                     patch('acp_vision.stop_group', side_effect=lambda p: p.expired.set()), \
                     patch.object(self.client, '_terminate_process'):
                    if case in ('empty', 'stall'):
                        self.assertEqual(describe(self.client, 'exact', self.parts, 120), 'readout')
                        self.assertEqual(len(starts), 2)
                        self.assertEqual(calls.count('session/prompt'), 1)
                        self.assertLess(starts[-1], 120)
                    else:
                        tag = {'missing':'model not available', 'prompt':'timed out.*session/prompt', 'closed':'closed', 'crash':'exited early'}[case]
                        with self.assertRaisesRegex(RuntimeError, tag) as caught:
                            describe(self.client, 'exact', self.parts, .08 if case == 'prompt' else 120)
                        self.assertNotIn('private', str(caught.exception))
                        self.assertEqual(len(starts), 1)
                        self.assertEqual(calls.count('session/prompt'), int(case == 'prompt'))
                    self.assertFalse(self.client._active_processes)

    def test_reject_server_actions(self):
        from acp_vision import reject_actions
        for method in ('session/request_permission', 'fs/read_text_file', 'fs/write_text_file'):
            with self.assertRaises(RuntimeError):
                reject_actions({'method': method, 'id': 0})
        for kind in ('tool_call', 'tool_call_update'):
            with self.assertRaises(RuntimeError):
                reject_actions({'method': 'session/update', 'params': {'update': {'sessionUpdate': kind}}})
        reject_actions({'method': 'session/update', 'params': {'update': {'sessionUpdate': 'agent_message_chunk'}}})

    def test_select_before_prompt(self):
        from acp_vision import request_image
        calls = []
        def request(method, params, **kwargs):
            calls.append((method, params))
            if method == 'session/prompt':
                kwargs['text_parts'].append('result')
                return {'stopReason': 'end_turn'}
        session = {'sessionId': 's', 'models': {'availableModels': [{'modelId': 'exact'}]}}
        self.assertEqual(request_image(session, request, 'exact', self.parts), 'result')
        self.assertEqual(calls[0], ('session/set_model', {'sessionId': 's', 'modelId': 'exact'}))
        self.assertEqual(calls[1][0], 'session/prompt')
        prompt = calls[1][1]['prompt']
        self.assertIn('Do not use tools', prompt[0]['text'])
        self.assertEqual(prompt[1:], self.parts)


if __name__ == '__main__':
    unittest.main()
