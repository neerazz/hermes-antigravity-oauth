"""Translate agy-native tool steps into Hermes tool calls.

Some Antigravity models (Claude in particular) ignore the ``<tool_call>`` text protocol and call agy's
built-in tools such as ``run_command``. The plugin never lets agy execute those on the host. Before
this module, the step was killed and the turn came back empty. Now the intent is re-issued as the
equivalent Hermes tool call, so Hermes' own tool, approval and sandbox layer runs it. Unmappable
native tools are still neutralized as before.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

Mapper = Callable[[dict[str, Any]], dict[str, Any] | None]


def _pick(params: dict[str, Any], *names: str) -> Any:
    lowered = {str(k).lower(): v for k, v in params.items()}
    for n in names:
        v = lowered.get(n.lower())
        if v not in (None, ""):
            return v
    return None


# agy spells step parameters in its own PascalCase schema even when the model was
# calling a *Hermes* tool by its own name (live-verified 2026-11-30: a native
# `read_file` step carries {"Path", "StartLine", "EndLine"}, a native `write_file`
# step carries {"Path", ...}). Re-issuing those keys verbatim makes every Hermes
# tool reject the call ("write_file: missing required field 'path'", warning
# "Path: not a parameter of write_file"), so the pass-through branch renames them
# to the Hermes spelling and drops agy-only keys. Keys match case-insensitively;
# a value of None means "drop this key".
_AGY_ARG_ALIASES: dict[str, dict[str, str | None]] = {
    "read_file": {"path": "path", "startline": "offset", "offset": "offset",
                  "endline": None, "byteoffset": None},
    "write_file": {"path": "path", "content": "content", "overwrite": None},
    "terminal": {"commandline": "command", "command": "command", "cmd": "command",
                 "cwd": "workdir", "workingdirectory": "workdir", "workdir": "workdir"},
    "search_files": {"query": "pattern", "pattern": "pattern", "searchpath": "path",
                     "directory": "path", "searchdirectory": "path",
                     "directorypath": "path", "path": "path", "numresults": "limit"},
    "web_search": {"query": "query", "domain": None},
    "web_extract": {"url": "urls", "urls": "urls"},
    "execute_code": {"code": "code"},
}

# agy-only keys (display/approval metadata) that no Hermes tool accepts.
_AGY_DROP_KEYS = frozenset({"waitmsbeforeasync", "safetoautorun", "blocking", "overwrite",
                            "toolsummary"})


def _hermes_args(hermes_name: str, params: dict[str, Any]) -> dict[str, Any]:
    """Rename an agy-shaped parameter dict to the Hermes spelling for that tool.

    Unknown keys are kept unchanged: Hermes ignores extras with a warning, whereas
    silently dropping a value the model did send would lose information. Only keys
    that cannot be represented by the Hermes tool (agy's display-only extras like
    ``Overwrite``/``WaitMsBeforeAsync``) are dropped.
    """
    aliases = _AGY_ARG_ALIASES.get(hermes_name)
    out: dict[str, Any] = {}
    for key, value in params.items():
        lowered = str(key).lower()
        # Only a tool whose agy shape we know has agy-only keys to drop; for any other
        # Hermes tool a same-named key may be a real parameter, so it is kept.
        if aliases is not None and lowered in _AGY_DROP_KEYS:
            continue
        target = aliases.get(lowered, key) if aliases else key
        if target is None:
            continue
        if target == "urls" and isinstance(value, str):
            value = [value]
        out[target] = value
    return out


def _renamed_keys(hermes_name: str, params: dict[str, Any]) -> list[str]:
    """``agy_key->hermes_key`` pairs for the keys the alias table actually renamed."""
    aliases = _AGY_ARG_ALIASES.get(hermes_name) or {}
    renamed = []
    for key in params:
        target = aliases.get(str(key).lower(), key)
        if target is not None and target != key:
            renamed.append(f"{key}->{target}")
    return sorted(renamed)


def _terminal(p: dict[str, Any]) -> dict[str, Any] | None:
    cmd = _pick(p, "CommandLine", "command", "cmd")
    if not cmd:
        return None
    out: dict[str, Any] = {"command": str(cmd)}
    if cwd := _pick(p, "Cwd", "cwd", "WorkingDirectory"):
        out["workdir"] = str(cwd)
    return out


def _read_file(p: dict[str, Any]) -> dict[str, Any] | None:
    path = _pick(p, "AbsolutePath", "path", "file_path", "FilePath")
    if not path:
        return None
    out: dict[str, Any] = {"path": str(path)}
    if (start := _pick(p, "StartLine", "offset")) is not None:
        try:
            out["offset"] = max(1, int(start))
        except (TypeError, ValueError):
            pass
    return out


def _write_file(p: dict[str, Any]) -> dict[str, Any] | None:
    path = _pick(p, "TargetFile", "path", "AbsolutePath")
    content = _pick(p, "CodeContent", "content", "Content")
    return {"path": str(path), "content": str(content)} if path and content is not None else None


def _search_content(p: dict[str, Any]) -> dict[str, Any] | None:
    pattern = _pick(p, "Query", "pattern", "SearchPattern")
    if not pattern:
        return None
    out: dict[str, Any] = {"pattern": str(pattern), "target": "content"}
    if path := _pick(p, "SearchPath", "path", "Directory"):
        out["path"] = str(path)
    return out


def _search_files(p: dict[str, Any]) -> dict[str, Any] | None:
    pattern = _pick(p, "Pattern", "pattern", "Query")
    if not pattern:
        return None
    out: dict[str, Any] = {"pattern": str(pattern), "target": "files"}
    if path := _pick(p, "SearchDirectory", "path", "DirectoryPath"):
        out["path"] = str(path)
    return out


def _web_search(p: dict[str, Any]) -> dict[str, Any] | None:
    q = _pick(p, "query", "Query")
    return {"query": str(q)} if q else None


def _web_extract(p: dict[str, Any]) -> dict[str, Any] | None:
    url = _pick(p, "Url", "url")
    return {"urls": [str(url)]} if url else None


# agy tool name -> (Hermes tool name, argument mapper)
NATIVE_TO_HERMES: dict[str, tuple[str, Mapper]] = {
    "run_command": ("terminal", _terminal),
    "view_file": ("read_file", _read_file),
    "write_to_file": ("write_file", _write_file),
    "grep_search": ("search_files", _search_content),
    "find_by_name": ("search_files", _search_files),
    "search_web": ("web_search", _web_search),
    "read_url_content": ("web_extract", _web_extract),
}


def tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    names = set()
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.add(str(fn["name"]))
    return names


# agy's stream-json step events carry a display preview of tool parameters: string values longer
# than 512 characters are cut to 512 and end with "…". Executing such a preview would run half a
# command (an unterminated quote at best). The full arguments are in the conversation transcript
# that agy writes under <gemini dir>/brain/<conversation_id>/.system_generated/logs/.
PREVIEW_LIMIT = 512
ELLIPSIS = "\u2026"
TRANSCRIPT_WAIT_SECONDS = 2.0


def truncated_keys(params: dict[str, Any]) -> list[str]:
    return [k for k, v in params.items()
            if isinstance(v, str) and v.endswith(ELLIPSIS) and len(v) >= PREVIEW_LIMIT]


def _transcript_files(gemini_dirs: Iterable[Path], conversation_id: str) -> list[Path]:
    rel = Path("brain") / conversation_id / ".system_generated" / "logs" / "transcript_full.jsonl"
    return [Path(d) / rel for d in gemini_dirs if d]


def restore_truncated(params: dict[str, Any], native: str, conversation_id: str,
                      gemini_dirs: Iterable[Path], wait: float = TRANSCRIPT_WAIT_SECONDS) -> dict[str, Any] | None:
    """Full parameters for a step whose preview was cut, or None when they cannot be proven.

    Matches the newest transcript tool call of the same tool whose every truncated value starts
    with the preview (minus the ellipsis). The transcript can lag the stream by a moment."""
    keys = truncated_keys(params)
    if not keys:
        return params
    if not conversation_id:
        return None
    files = _transcript_files(list(gemini_dirs), conversation_id)
    deadline = time.monotonic() + max(0.0, wait)
    while True:
        for path in files:
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in reversed(lines):
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                for call in reversed(entry.get("tool_calls") or []):
                    if not isinstance(call, dict) or call.get("name") != native:
                        continue
                    args = call.get("args")
                    if not isinstance(args, dict):
                        continue
                    if all(isinstance(args.get(k), str) and args[k].startswith(params[k][:-1]) for k in keys):
                        merged = dict(params)
                        for k in keys:
                            merged[k] = args[k]
                        return merged
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.1)


# Refusal reasons reported through translate(..., diag=...). They name the exact guard that
# refused, so a neutralization log line explains itself without dumping parameter values.
REASON_OK = "ok"
REASON_NO_TOOL_NAME = "no_tool_name"
REASON_MAPPED_TOOL_NOT_AVAILABLE = "mapped_tool_not_available"
REASON_TOOL_NOT_AVAILABLE = "tool_not_available"
REASON_MISSING_PARAMETERS = "missing_parameters"
REASON_TRUNCATED_UNRESOLVED = "truncated_unresolved"
REASON_MAPPER_REJECTED_ARGS = "mapper_rejected_args"


def translate(step: dict[str, Any], available: set[str], index: int,
              resolve: Callable[[dict[str, Any], str], dict[str, Any] | None] | None = None,
              diag: dict[str, Any] | None = None) -> SimpleNamespace | None:
    """Return a Hermes tool-call delta for an agy native tool step, or None if it cannot be mapped.

    ``diag`` (optional) is filled with ``reason`` (one of the ``REASON_*`` codes) plus the
    non-secret facts used to decide: ``tool_name``, ``hermes_name``, ``in_available``,
    ``param_type`` and ``param_keys``. Parameter *values* are never copied, so the dict is
    safe to log.
    """
    native = str(step.get("tool_name") or (step.get("tool_info") or {}).get("name") or "")
    info = step.get("tool_info")
    info = info if isinstance(info, dict) else {}
    params = info.get("parameters")

    def _fail(reason: str, hermes_name: str = "") -> None:
        if diag is not None:
            diag.update(reason=reason, tool_name=native, hermes_name=hermes_name,
                        in_available=native in available,
                        param_type=type(params).__name__ if params is not None else "missing",
                        param_keys=sorted(str(k) for k in params)[:24] if isinstance(params, dict) else [])

    if not native:
        _fail(REASON_NO_TOOL_NAME)
        return None
    mapping = NATIVE_TO_HERMES.get(native)
    if mapping is not None:
        hermes_name, mapper = mapping
        if hermes_name not in available:
            _fail(REASON_MAPPED_TOOL_NOT_AVAILABLE, hermes_name)
            return None
        if not isinstance(params, dict):
            _fail(REASON_MISSING_PARAMETERS, hermes_name)
            return None
        if truncated_keys(params):
            # Never hand Hermes a cut command: restore the full text or refuse to translate.
            params = resolve(params, native) if resolve else None
            if params is None:
                _fail(REASON_TRUNCATED_UNRESOLVED, hermes_name)
                return None
        args = mapper(params)
        if args is None:
            _fail(REASON_MAPPER_REJECTED_ARGS, hermes_name)
            return None
        ident = f"agy_{step.get('step_index', index)}_{native}"
        if diag is not None:
            diag.update(reason=REASON_OK, tool_name=native, hermes_name=hermes_name,
                        in_available=True, param_type="dict",
                        param_keys=sorted(str(k) for k in params)[:24])
        return SimpleNamespace(index=index, id=ident, type="function",
                               function=SimpleNamespace(name=hermes_name, arguments=json.dumps(args, ensure_ascii=False)))
    # Hermes-native name not present in the explicit agy map (e.g. execute_code,
    # delegate_task, skill_view, or any tool Hermes offered this turn): the model
    # invoked a Hermes tool by its own name. agy still spells the parameters in its
    # own PascalCase schema, so they are renamed to the Hermes spelling before being
    # re-issued; anything it sends for a *known* Hermes tool that stays unrenamed is
    # left for Hermes to reject with its own corrective message.
    # Gated on `native in available` so a hallucinated name still fails closed.
    if native not in available:
        _fail(REASON_TOOL_NOT_AVAILABLE)
        return None
    if not isinstance(params, dict):
        # agy emits a bare {"name": ...} tool_info when its own schema validation
        # rejected the model's arguments (live-verified 2026-11-30: a native
        # write_file step called with Hermes-shaped {"path","content"} arrives with
        # no "parameters" key at all, followed by a state=ERROR step). Nothing is
        # left to re-issue, so the step fails closed.
        _fail(REASON_MISSING_PARAMETERS, native)
        return None
    if truncated_keys(params):
        params = resolve(params, native) if resolve else None
        if params is None:
            _fail(REASON_TRUNCATED_UNRESOLVED, native)
            return None
    args = _hermes_args(native, params)
    ident = f"agy_{step.get('step_index', index)}_{native}"
    if diag is not None:
        diag.update(reason=REASON_OK, tool_name=native, hermes_name=native, in_available=True,
                    param_type="dict", param_keys=sorted(str(k) for k in params)[:24],
                    renamed_keys=_renamed_keys(native, params)[:24])
    return SimpleNamespace(index=index, id=ident, type="function",
                           function=SimpleNamespace(name=native, arguments=json.dumps(args, ensure_ascii=False)))
