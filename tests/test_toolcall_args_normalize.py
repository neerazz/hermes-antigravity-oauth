"""Gemini tool-call arguments that are not strict JSON must be repaired in the plugin.

Hermes treats invalid ``arguments`` JSON by silently re-running the whole API call, which throws
away the finished turn and respawns the agy worker. The failing shapes below are taken from real
agy conversation DBs (3 Dec 2026 re-run): a ``write_file`` with raw newlines inside the content
string, and ``terminal`` commands with ``\\'`` and ``\\.`` escapes.
"""
import json
import logging
import sys
import unittest
from pathlib import Path

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import prompt  # noqa: E402


def _block(args: str, name: str) -> str:
    """A <tool_call> block exactly as Gemini emits it: arguments is a JSON-encoded string."""
    return "<tool_call>" + json.dumps(
        {"id": "call_1", "type": "function", "function": {"name": name, "arguments": args}}
    ) + "</tool_call>"


class NormalizeToolArgumentsTest(unittest.TestCase):
    def test_valid_arguments_stay_byte_identical(self):
        args = '{"command":  "ls -la",\n "timeout": 30}'
        self.assertIs(prompt._normalize_tool_arguments("terminal", args), args)

    def test_raw_newlines_in_write_file_content(self):
        content = "# Review (Re-Run)\n\n*Date:* 3 December 2026\n\t- item\n" + "x" * 27000
        broken = '{"path": "docs/review.md", "content": "' + content + '"}'
        with self.assertRaises(json.JSONDecodeError):
            json.loads(broken)
        fixed = prompt._normalize_tool_arguments("write_file", broken)
        self.assertEqual(json.loads(fixed), {"path": "docs/review.md", "content": content})

    def test_js_style_single_quote_escape_becomes_quote(self):
        broken = r'''{"command":"ps -ef | grep -E \'server\.py|assets-smoke\' | grep -v grep"}'''
        fixed = prompt._normalize_tool_arguments("terminal", broken)
        self.assertEqual(
            json.loads(fixed)["command"],
            r"ps -ef | grep -E 'server\.py|assets-smoke' | grep -v grep",
        )

    def test_regex_escape_keeps_backslash(self):
        broken = r'''{"command":"ps aux | grep -E 'server\.py|890[0-9]|\d+' || echo none"}'''
        fixed = prompt._normalize_tool_arguments("terminal", broken)
        self.assertEqual(json.loads(fixed)["command"], r"ps aux | grep -E 'server\.py|890[0-9]|\d+' || echo none")

    def test_valid_escaped_backslash_before_quote_is_not_rewritten(self):
        # \\ is a valid pair; the following \. is the invalid one. Pair scanning must not
        # treat the second backslash of \\ as the start of a new escape.
        broken = r'''{"command":"printf 'a\\b' && grep 'x\.y'"}'''
        fixed = prompt._normalize_tool_arguments("terminal", broken)
        self.assertEqual(json.loads(fixed)["command"], r"printf 'a\b' && grep 'x\.y'")

    def test_truncated_arguments_pass_through_unchanged(self):
        truncated = '{"path": "a.md", "content": "half a fi'
        self.assertIs(prompt._normalize_tool_arguments("write_file", truncated), truncated)

    def test_repair_logs_one_info_line(self):
        with self.assertLogs(prompt.logger, level=logging.INFO) as cm:
            prompt._normalize_tool_arguments("terminal", r'{"command":"echo \'hi\'"}')
        self.assertEqual(len(cm.output), 1)
        self.assertIn("repaired tool-call arguments for terminal (escapes", cm.output[0])


class ParseToolBlockTest(unittest.TestCase):
    def test_parse_tool_block_repairs_real_shapes(self):
        cases = [
            ("write_file", '{"path": "r.md", "content": "line 1\nline 2"}'),
            ("terminal", r'''{"command":"grep -E \'server\.py\' x"}'''),
        ]
        for name, args in cases:
            with self.subTest(name=name):
                deltas, cleaned = prompt._parse_tool_block("Plan.\n" + _block(args, name))
                self.assertEqual(len(deltas), 1)
                self.assertEqual(deltas[0].function.name, name)
                json.loads(deltas[0].function.arguments)  # strict: what Hermes checks
                self.assertEqual(cleaned, "Plan.")

    def test_parse_tool_block_leaves_valid_calls_identical(self):
        args = '{"command": "echo ok"}'
        deltas, _ = prompt._parse_tool_block(_block(args, "terminal"))
        self.assertEqual(deltas[0].function.arguments, args)

    def test_repaired_call_keeps_worker_continuation(self):
        """The worker history is the request; the next request appends the (repaired) assistant
        call and its tool result, so it must still count as a continuation (no respawn)."""
        request = [{"role": "system", "content": "s"}, {"role": "user", "content": "write it"}]
        deltas, _ = prompt._parse_tool_block(
            _block('{"path": "r.md", "content": "a\nb"}', "write_file")
        )
        call = deltas[0]
        assistant = {
            "role": "assistant", "content": "",
            "tool_calls": [{"id": call.id, "type": "function",
                            "function": {"name": call.function.name,
                                         "arguments": call.function.arguments}}],
        }
        tool = {"role": "tool", "tool_call_id": call.id, "content": "ok"}
        self.assertTrue(prompt._messages_match_prefix(request, request + [assistant, tool]))


if __name__ == "__main__":
    unittest.main()
