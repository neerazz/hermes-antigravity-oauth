"""agy-native tool steps become Hermes tool calls; unmappable ones stay neutralized."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import native_tools  # noqa: E402
from client import AntigravityClient  # noqa: E402

TERMINAL_TOOL = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}]
WRITE_TOOL = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}}]


def _step(name, params, idx=2):
    return {"step_index": idx, "state": "ACTIVE", "step_type": "tool", "tool_name": name,
            "tool_info": {"name": name, "parameters": params}}


class TranslateTests(unittest.TestCase):
    def test_run_command_maps_to_terminal(self):
        call = native_tools.translate(_step("run_command", {"CommandLine": "echo hi", "Cwd": "/w"}), {"terminal"}, 0)
        self.assertEqual(call.function.name, "terminal")
        self.assertEqual(json.loads(call.function.arguments), {"command": "echo hi", "workdir": "/w"})
        self.assertEqual(call.id, "agy_2_run_command")

    def test_unavailable_hermes_tool_is_not_mapped(self):
        self.assertIsNone(native_tools.translate(_step("run_command", {"CommandLine": "x"}), {"read_file"}, 0))

    def test_unknown_native_tool_is_not_mapped(self):
        self.assertIsNone(native_tools.translate(_step("browser_click_element", {"x": 1}), {"terminal"}, 0))

    def test_missing_parameters_is_not_mapped(self):
        self.assertIsNone(native_tools.translate({"step_type": "tool", "tool_name": "run_command"}, {"terminal"}, 0))

    def test_view_file_and_search(self):
        c = native_tools.translate(_step("view_file", {"AbsolutePath": "/a.py", "StartLine": 5}), {"read_file"}, 0)
        self.assertEqual(json.loads(c.function.arguments), {"path": "/a.py", "offset": 5})
        c = native_tools.translate(_step("grep_search", {"Query": "foo", "SearchPath": "/r"}), {"search_files"}, 0)
        self.assertEqual(json.loads(c.function.arguments), {"pattern": "foo", "target": "content", "path": "/r"})

    def test_hermes_native_name_is_passed_through_verbatim(self):
        # A Hermes tool name the model was given this turn is re-issued as-is,
        # even when it is not in the explicit agy-name map.
        c = native_tools.translate(_step("execute_code", {"code": "print(1)"}), {"execute_code"}, 0)
        self.assertEqual(c.function.name, "execute_code")
        self.assertEqual(json.loads(c.function.arguments), {"code": "print(1)"})
        self.assertEqual(c.id, "agy_2_execute_code")

    def test_hermes_native_name_requires_availability(self):
        # Same name, but not among the tools Hermes offered this turn: fail closed.
        self.assertIsNone(native_tools.translate(_step("execute_code", {"code": "x"}), {"terminal"}, 0))

    def test_hermes_native_name_restores_truncated_params(self):
        truncated = "x" * 512 + "\u2026"
        restored = {"code": truncated + "rest"}
        resolve = MagicMock(return_value=restored)
        c = native_tools.translate(_step("execute_code", {"code": truncated}), {"execute_code"}, 0,
                                   resolve=resolve)
        self.assertEqual(json.loads(c.function.arguments), restored)
        resolve.assert_called_once()

    def test_agy_pascal_case_params_are_renamed_for_a_hermes_write_file(self):
        # Live-verified agy step shape: the model calls Hermes' write_file natively and
        # agy reports its own PascalCase keys (plus display-only Overwrite). Re-issuing
        # them verbatim made Hermes answer "missing required field 'path'".
        step = _step("write_file", {"Path": "/w/a.txt", "Content": "hi", "Overwrite": True})
        c = native_tools.translate(step, {"write_file"}, 0)
        self.assertEqual(c.function.name, "write_file")
        self.assertEqual(json.loads(c.function.arguments), {"path": "/w/a.txt", "content": "hi"})

    def test_agy_pascal_case_params_are_renamed_for_a_hermes_read_file(self):
        step = _step("read_file", {"Path": "/w/a.py", "StartLine": 5, "EndLine": 40})
        c = native_tools.translate(step, {"read_file"}, 0)
        self.assertEqual(json.loads(c.function.arguments), {"path": "/w/a.py", "offset": 5})

    def test_lowercase_hermes_params_survive_the_rename(self):
        c = native_tools.translate(_step("terminal", {"command": "echo hi"}), {"terminal"}, 0)
        self.assertEqual(json.loads(c.function.arguments), {"command": "echo hi"})
        c = native_tools.translate(_step("web_extract", {"Url": "https://x"}), {"web_extract"}, 0)
        self.assertEqual(json.loads(c.function.arguments), {"urls": ["https://x"]})


class TranslateDiagnosticsTests(unittest.TestCase):
    """translate(..., diag=...) names the guard that refused, without parameter values."""

    def _diag(self, step, available, **kwargs):
        diag = {}
        call = native_tools.translate(step, available, 0, diag=diag, **kwargs)
        return call, diag

    def test_rejected_agy_schema_has_no_parameters_key(self):
        # Production shape (live-verified 2026-11-30): the model called the native
        # write_file with Hermes-shaped {"path","content"}, agy's own schema rejected
        # it, and the step arrived with tool_info {"name": "write_file"} only.
        step = {"step_index": 2, "state": "ACTIVE", "step_type": "tool", "tool_name": "write_file",
                "tool_info": {"name": "write_file"}}
        call, diag = self._diag(step, {"write_file"})
        self.assertIsNone(call)
        self.assertEqual(diag["reason"], native_tools.REASON_MISSING_PARAMETERS)
        self.assertEqual(diag["param_type"], "missing")
        self.assertEqual(diag["param_keys"], [])
        self.assertTrue(diag["in_available"])

    def test_reason_tool_not_available(self):
        _, diag = self._diag(_step("write_file", {"path": "/w", "content": "x"}), {"terminal"})
        self.assertEqual(diag["reason"], native_tools.REASON_TOOL_NOT_AVAILABLE)
        self.assertFalse(diag["in_available"])

    def test_reason_mapped_tool_not_available(self):
        _, diag = self._diag(_step("run_command", {"CommandLine": "x"}), {"read_file"})
        self.assertEqual(diag["reason"], native_tools.REASON_MAPPED_TOOL_NOT_AVAILABLE)
        self.assertEqual(diag["hermes_name"], "terminal")

    def test_reason_mapper_rejected_args(self):
        _, diag = self._diag(_step("run_command", {"Cwd": "/w"}), {"terminal"})
        self.assertEqual(diag["reason"], native_tools.REASON_MAPPER_REJECTED_ARGS)

    def test_reason_truncated_unresolved(self):
        truncated = "x" * 512 + native_tools.ELLIPSIS
        _, diag = self._diag(_step("run_command", {"CommandLine": truncated}), {"terminal"})
        self.assertEqual(diag["reason"], native_tools.REASON_TRUNCATED_UNRESOLVED)

    def test_diag_never_copies_parameter_values(self):
        secret = "sk-CANARY-0123456789"
        _, diag = self._diag(_step("write_file", {"path": "/w", "content": secret}), {"write_file"})
        self.assertEqual(diag["reason"], native_tools.REASON_OK)
        self.assertNotIn(secret, json.dumps(diag))
        self.assertEqual(diag["param_keys"], ["content", "path"])


class StreamBridgeTests(unittest.TestCase):
    def _run(self, events, tools):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        client = AntigravityClient(cwd=tmp.name)
        proc = MagicMock()
        proc.poll.return_value = None
        proc.stdout.readline.side_effect = [json.dumps(e) + "\n" for e in events] + [""] * 50
        proc.stdin = MagicMock()
        # Hermetic: never probe the host keyring (on Linux that probe itself goes through Popen).
        with patch("client.is_authenticated", return_value=True), \
                patch("subprocess.Popen", return_value=proc), patch.object(client, "_terminate_process") as term:
            chunks = list(client.chat.completions.create(model="claude-sonnet-4-6", tools=tools, stream=True,
                                                         messages=[{"role": "user", "content": "run it"}]))
        return chunks, term, proc

    def test_native_run_command_is_reissued_as_hermes_terminal_call(self):
        events = [{"event": "init", "conversation_id": "c"},
                  {"event": "step_update", "step_update": _step("run_command", {"CommandLine": "echo SOUL_42"})}]
        chunks, term, proc = self._run(events, TERMINAL_TOOL)
        term.assert_called_once_with(proc)  # agy never gets to execute it
        calls = [tc for ch in chunks for tc in (ch.choices[0].delta.tool_calls or [])]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].function.name, "terminal")
        self.assertEqual(json.loads(calls[0].function.arguments)["command"], "echo SOUL_42")
        self.assertEqual(chunks[-1].choices[0].finish_reason, "tool_calls")

    def test_unmappable_native_tool_still_neutralized_without_call(self):
        events = [{"event": "step_update", "step_update": _step("browser_click_element", {"x": 1})}]
        chunks, term, proc = self._run(events, TERMINAL_TOOL)
        term.assert_called_once_with(proc)
        calls = [tc for ch in chunks for tc in (ch.choices[0].delta.tool_calls or [])]
        self.assertEqual(calls, [])

    def test_neutralization_log_names_the_refusal_reason_without_values(self):
        # The production 2026-11-30 shape: agy rejected the model's Hermes-shaped
        # write_file args, so the step carries tool_info {"name": ...} and no parameters.
        events = [{"event": "init", "conversation_id": "c"},
                  {"event": "step_update", "step_update":
                   {"step_index": 2, "state": "ACTIVE", "step_type": "tool", "tool_name": "write_file",
                    "tool_info": {"name": "write_file"}}}]
        with patch("stream.logger.warning") as warn:
            self._run(events, WRITE_TOOL)
        fmt, *args = warn.call_args[0]
        rendered = fmt % tuple(args)
        self.assertEqual(args[0], "write_file")
        self.assertEqual(args[1], native_tools.REASON_MISSING_PARAMETERS)
        self.assertEqual(args[3], "ACTIVE")
        self.assertEqual(args[4], 2)
        self.assertTrue(args[5])           # in_available
        self.assertEqual(args[6], "missing")  # param_type
        self.assertEqual(args[7], "-")     # param_keys
        self.assertFalse(args[8])          # has_tool_calls
        self.assertIn("neutralizing to prevent host execution", rendered)

    def test_reissued_agy_shaped_write_file_args_are_renamed(self):
        secret = "CANARY-b7f1c0"
        events = [{"event": "init", "conversation_id": "c"},
                  {"event": "step_update", "step_update":
                   _step("write_file", {"Path": "/w/a.txt", "Content": secret, "Overwrite": True})}]
        with patch("stream.logger.info") as info:
            chunks, term, proc = self._run(events, WRITE_TOOL)
        calls = [tc for ch in chunks for tc in (ch.choices[0].delta.tool_calls or [])]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].function.name, "write_file")
        self.assertEqual(json.loads(calls[0].function.arguments),
                         {"path": "/w/a.txt", "content": secret})
        rendered = info.call_args[0][0] % tuple(info.call_args[0][1:])
        self.assertIn("renamed params: Content->content, Path->path", rendered)
        self.assertNotIn(secret, rendered)  # values never reach the log


def _transcript(root, conversation_id, tool_calls):
    logs = Path(root) / "brain" / conversation_id / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    lines = [json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "x"}),
             json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "tool_calls": tool_calls})]
    (logs / "transcript_full.jsonl").write_text("\n".join(lines) + "\n")


class TruncatedPreviewTests(unittest.TestCase):
    """agy stream events cut string params to 512 chars + an ellipsis (live-verified 2026-10-12)."""

    FULL = "python3 -c \"" + "print('x')\n" * 120 + "print('END')\""

    def preview(self):
        return self.FULL[:512] + native_tools.ELLIPSIS

    def test_preview_is_detected_only_at_the_agy_limit(self):
        self.assertEqual(native_tools.truncated_keys({"CommandLine": self.preview(), "Cwd": "/tmp"}), ["CommandLine"])
        self.assertEqual(native_tools.truncated_keys({"CommandLine": "echo hi" + native_tools.ELLIPSIS}), [])

    def test_full_command_is_restored_from_the_transcript(self):
        with tempfile.TemporaryDirectory() as d:
            _transcript(d, "conv1", [{"name": "run_command", "args": {"CommandLine": self.FULL, "Cwd": "/tmp"}}])
            full = native_tools.restore_truncated({"CommandLine": self.preview(), "Cwd": "/tmp"},
                                                  "run_command", "conv1", [Path(d)], wait=0)
        self.assertEqual(full["CommandLine"], self.FULL)

    def test_mismatching_transcript_or_missing_file_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            _transcript(d, "conv1", [{"name": "run_command", "args": {"CommandLine": "rm -rf /tmp/other " + "x" * 600}}])
            self.assertIsNone(native_tools.restore_truncated({"CommandLine": self.preview()}, "run_command",
                                                             "conv1", [Path(d)], wait=0))
            self.assertIsNone(native_tools.restore_truncated({"CommandLine": self.preview()}, "run_command",
                                                             "nope", [Path(d)], wait=0))

    def test_translate_never_emits_a_cut_command(self):
        step = _step("run_command", {"CommandLine": self.preview(), "Cwd": "/tmp"})
        self.assertIsNone(native_tools.translate(step, {"terminal"}, 0))
        self.assertIsNone(native_tools.translate(step, {"terminal"}, 0, resolve=lambda p, n: None))
        call = native_tools.translate(step, {"terminal"}, 0,
                                      resolve=lambda p, n: dict(p, CommandLine=self.FULL))
        self.assertEqual(json.loads(call.function.arguments)["command"], self.FULL)

    def test_transcript_written_slightly_after_the_event_is_waited_for(self):
        import threading
        with tempfile.TemporaryDirectory() as d:
            timer = threading.Timer(0.3, _transcript, args=(d, "conv2",
                                    [{"name": "run_command", "args": {"CommandLine": self.FULL}}]))
            timer.start()
            full = native_tools.restore_truncated({"CommandLine": self.preview()}, "run_command",
                                                  "conv2", [Path(d)], wait=2)
            timer.join()
        self.assertEqual(full["CommandLine"], self.FULL)


class PromptPreambleTests(unittest.TestCase):
    def test_preamble_forbids_colliding_native_file_tools(self):
        import prompt

        text = "\n".join(prompt._PROMPT_PREAMBLE)
        for name in ("write_file", "edit_file", "read_file", "run_command"):
            self.assertIn(name, text)
        self.assertIn("<tool_call>", text)
        self.assertIn("patch", text)


if __name__ == "__main__":
    unittest.main()
