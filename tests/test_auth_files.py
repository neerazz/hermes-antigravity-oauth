"""Regression tests for dual OAuth-token filenames (issue #1).

agy1.2 renamed the fallback token file from ``antigravity-oauth-token`` to
``jetski-standalone-oauth-token``. process.resolve_real_token_path() must
accept both; setup_isolated_home() must preserve whichever basename was
selected. No production secret is ever parsed here — tests use temp files
with dummy content; only the copy2-fallback test reads bytes back to prove
the copy landed.
"""

import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import process
from process import resolve_real_token_path, setup_isolated_home

LEGACY_NAME = "antigravity-oauth-token"
NEW_NAME = "jetski-standalone-oauth-token"
_TOKEN_BODY = "token-content-123456"


@contextmanager
def _scrubbed_env(**overrides):
    """Environ without ANTIGRAVITY_CONFIG_DIR leakage, plus overrides.

    Mirrors build_child_env(): pathlib's ntpath.expanduser() consults
    USERPROFILE then HOMEDRIVE/HOMEPATH — never HOME — so HOME alone does
    not steer Path.home() on Windows. Any HOME= override is therefore also
    applied to USERPROFILE, and HOMEDRIVE/HOMEPATH are dropped, so the temp
    dir wins on both platforms.
    """
    env = dict(os.environ)
    env.pop("ANTIGRAVITY_CONFIG_DIR", None)
    if "HOME" in overrides:
        overrides.setdefault("USERPROFILE", overrides["HOME"])
    env.pop("HOMEDRIVE", None)
    env.pop("HOMEPATH", None)
    env.update(overrides)
    with patch.dict(os.environ, env, clear=True):
        yield


def _write_token(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_TOKEN_BODY, encoding="utf-8")
    return path


class AuthFileCompatibilityTests(unittest.TestCase):
    def setUp(self):
        # On a macOS dev box setup_isolated_home() would link the tester's real
        # ~/Library/Keychains into the throwaway home; that step has its own
        # tests (test_macos_keychain.py), so pin it off here.
        patcher_keychains = patch("process._link_macos_keychains")
        patcher_keychains.start()
        self.addCleanup(patcher_keychains.stop)

    def test_legacy_filename_resolves_in_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            token = _write_token(Path(tmp) / ".gemini" / "antigravity-cli" / LEGACY_NAME)
            with _scrubbed_env(HOME=tmp):
                self.assertEqual(resolve_real_token_path(), token)

    def test_new_filename_resolves_in_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            token = _write_token(Path(tmp) / ".gemini" / "antigravity-cli" / NEW_NAME)
            with _scrubbed_env(HOME=tmp):
                self.assertEqual(resolve_real_token_path(), token)

    def test_explicit_override_supports_both_names(self):
        for name in (LEGACY_NAME, NEW_NAME):
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as config_dir, tempfile.TemporaryDirectory() as home:
                    token = _write_token(Path(config_dir) / name)
                    with _scrubbed_env(HOME=home, ANTIGRAVITY_CONFIG_DIR=config_dir):
                        self.assertEqual(resolve_real_token_path(), token)

    def test_new_wins_when_both_exist_in_home(self):
        # Documented tie-break: new-first order means an upgraded user's
        # lingering legacy token file must NOT outrank the jetski file that
        # agy 1.2 actually reads.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / ".gemini" / "antigravity-cli"
            _write_token(base / LEGACY_NAME)
            new_token = _write_token(base / NEW_NAME)
            with _scrubbed_env(HOME=tmp):
                self.assertEqual(resolve_real_token_path(), new_token)

    def test_new_wins_when_both_exist_in_override(self):
        with tempfile.TemporaryDirectory() as config_dir, tempfile.TemporaryDirectory() as home:
            _write_token(Path(config_dir) / LEGACY_NAME)
            new_token = _write_token(Path(config_dir) / NEW_NAME)
            with _scrubbed_env(HOME=home, ANTIGRAVITY_CONFIG_DIR=config_dir):
                self.assertEqual(resolve_real_token_path(), new_token)

    def test_explicit_override_is_strict(self):
        # A token in HOME must not satisfy auth when the override points
        # at an empty directory.
        with tempfile.TemporaryDirectory() as config_dir, tempfile.TemporaryDirectory() as home:
            _write_token(Path(home) / ".gemini" / "antigravity-cli" / LEGACY_NAME)
            with _scrubbed_env(HOME=home, ANTIGRAVITY_CONFIG_DIR=config_dir):
                self.assertIsNone(resolve_real_token_path())

    def test_home_new_beats_root_legacy_fallback(self):
        # Whatever exists under /root must never outrank the user's HOME
        # token, whichever filename each side uses.
        with tempfile.TemporaryDirectory() as home:
            home_token = _write_token(Path(home) / ".gemini" / "antigravity-cli" / NEW_NAME)
            real_probe = process._is_existing_file

            def fake_probe(path):
                if str(path).startswith("/root/"):
                    return True  # pretend a stale legacy token lingers in /root
                return real_probe(path)

            with _scrubbed_env(HOME=home), patch(
                "process._is_existing_file", side_effect=fake_probe
            ):
                self.assertEqual(resolve_real_token_path(), home_token)

    def test_isolated_home_preserves_legacy_basename(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as src_dir:
            src = _write_token(Path(src_dir) / LEGACY_NAME)
            with patch("process.resolve_real_token_path", return_value=src):
                _, gemini_dir = setup_isolated_home(tmp)
                self.assertTrue((gemini_dir / LEGACY_NAME).exists())
                self.assertFalse((gemini_dir / NEW_NAME).exists())

    def test_isolated_home_exposes_unified_session_marker(self):
        # agy >= 1.6 needs ~/.gemini/antigravity-unified-session next to its
        # OS-store credential; without it the isolated child starts a browser login.
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as home:
            marker = Path(home) / ".gemini" / "antigravity-unified-session"
            marker.parent.mkdir(parents=True)
            marker.write_bytes(b"")
            with patch("process.resolve_real_token_path", return_value=None), \
                    patch("process.Path.home", return_value=Path(home)), \
                    patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": ""}):
                isolated_home, _ = setup_isolated_home(tmp)
                self.assertTrue((isolated_home / ".gemini" / "antigravity-unified-session").is_file())
                # Reused cwd: a second setup keeps exactly one usable marker.
                isolated_home, _ = setup_isolated_home(tmp)
                self.assertTrue((isolated_home / ".gemini" / "antigravity-unified-session").is_file())

    def test_isolated_home_without_marker_or_with_explicit_dir_adds_none(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as home:
            with patch("process.resolve_real_token_path", return_value=None), \
                    patch("process.Path.home", return_value=Path(home)), \
                    patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": ""}):
                isolated_home, _ = setup_isolated_home(tmp)
                self.assertFalse((isolated_home / ".gemini" / "antigravity-unified-session").exists())
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as home, \
                tempfile.TemporaryDirectory() as explicit:
            marker = Path(home) / ".gemini" / "antigravity-unified-session"
            marker.parent.mkdir(parents=True)
            marker.write_bytes(b"")
            with patch("process.resolve_real_token_path", return_value=None), \
                    patch("process.Path.home", return_value=Path(home)), \
                    patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": explicit}):
                isolated_home, _ = setup_isolated_home(tmp)
                self.assertFalse((isolated_home / ".gemini" / "antigravity-unified-session").exists())

    def test_isolated_home_preserves_new_basename(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as src_dir:
            src = _write_token(Path(src_dir) / NEW_NAME)
            with patch("process.resolve_real_token_path", return_value=src):
                _, gemini_dir = setup_isolated_home(tmp)
                self.assertTrue((gemini_dir / NEW_NAME).exists())
                self.assertFalse((gemini_dir / LEGACY_NAME).exists())

    def test_isolated_home_link_fallback_chain_keeps_new_basename(self):
        # Symlink -> hardlink -> copy2 fallback must all land on the same
        # (new) basename.
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as src_dir:
            src = _write_token(Path(src_dir) / NEW_NAME)
            with patch("process.resolve_real_token_path", return_value=src):
                with patch("process.os.symlink", side_effect=OSError("privilege not held")), patch(
                    "process.os.link", side_effect=OSError("cross-device link")
                ):
                    _, gemini_dir = setup_isolated_home(tmp)
                    dest = gemini_dir / NEW_NAME
                    self.assertTrue(dest.is_file())
                    self.assertEqual(dest.read_text(encoding="utf-8"), _TOKEN_BODY)

    def test_isolated_home_drops_stale_link_keeps_real_file(self):
        # Reused cwd: a pre-upgrade agy1.1 run linked the legacy name, so
        # the isolated gemini dir can already hold a token under the
        # NON-selected basename when a 1.2 run resolves the new one. A
        # leftover symlink we created must be dropped (it would linger next
        # to the fresh link); a real regular file must survive the
        # os.path.islink() guard untouched — it could be user data.
        for stale_is_symlink in (True, False):
            with self.subTest(stale_kind="symlink" if stale_is_symlink else "real_file"):
                with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as src_dir:
                    gemini_dir = Path(cwd) / "home" / ".gemini" / "antigravity-cli"
                    gemini_dir.mkdir(parents=True)
                    stale = gemini_dir / LEGACY_NAME
                    if stale_is_symlink:
                        os.symlink(Path(src_dir) / "gone-with-the-old-run", stale)
                    else:
                        stale.write_text("user data that must not be unlinked", encoding="utf-8")
                    selected = _write_token(Path(src_dir) / NEW_NAME)

                    with patch("process.resolve_real_token_path", return_value=selected):
                        _, out_dir = setup_isolated_home(cwd)

                    if stale_is_symlink:
                        self.assertFalse(os.path.lexists(stale), "stale link should have been unlinked")
                        self.assertNotIn(LEGACY_NAME, [p.name for p in out_dir.iterdir()])
                    else:
                        self.assertFalse(os.path.islink(stale), "a real file must never be unlinked")
                        self.assertEqual(
                            stale.read_text(encoding="utf-8"),
                            "user data that must not be unlinked",
                        )
                    self.assertTrue((out_dir / NEW_NAME).exists())

    def test_isolated_home_relinks_selected_basename(self):
        # Reused cwd: a link under the SELECTED basename left by a previous
        # run must never survive. Pointing at a stale-but-existing source
        # would be skipped by the exists() guard (child gets the old token);
        # pointing at a deleted source makes it dangling, and creating over
        # it fails (FileExistsError) so the home ends with no token at all.
        # A real regular file is the documented exception: left untouched.
        for link_state in ("dangling", "stale_source", "real_file"):
            with self.subTest(link_state=link_state):
                with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as src_dir:
                    gemini_dir = Path(cwd) / "home" / ".gemini" / "antigravity-cli"
                    gemini_dir.mkdir(parents=True)
                    isolated_token = gemini_dir / NEW_NAME
                    if link_state == "dangling":
                        os.symlink(Path(src_dir) / "deleted-by-previous-run", isolated_token)
                    elif link_state == "stale_source":
                        os.symlink(_write_token(Path(src_dir) / "previous-run-token"), isolated_token)
                    else:
                        isolated_token.write_text("real file that must be left untouched", encoding="utf-8")
                    selected = _write_token(Path(src_dir) / NEW_NAME)

                    with patch("process.resolve_real_token_path", return_value=selected):
                        _, out_dir = setup_isolated_home(cwd)

                    if link_state == "real_file":
                        # Conservative guard: pre-existing behavior, a
                        # copy2-failure artifact could legitimately sit here.
                        self.assertFalse(os.path.islink(isolated_token), "a real file must never be unlinked")
                        self.assertEqual(
                            isolated_token.read_text(encoding="utf-8"),
                            "real file that must be left untouched",
                        )
                        self.assertEqual(out_dir, gemini_dir)
                    else:
                        self.assertTrue(os.path.lexists(isolated_token))
                        self.assertTrue(isolated_token.exists(), "token must not be dangling")
                        self.assertEqual(isolated_token.resolve(), selected.resolve())

    def test_isolated_home_keeps_link_when_real_token_lives_in_isolated_dir(self):
        # Degenerate case: ANTIGRAVITY_CONFIG_DIR points at the very gemini
        # dir being built, so the resolved real_token IS isolated_token.
        # Unlinking it would relink the token to itself — a self-referential
        # symlink that fails to open (ELOOP) — so the link must survive
        # untouched, still resolving to the external source file.
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as src_dir:
            gemini_dir = Path(cwd) / "home" / ".gemini" / "antigravity-cli"
            gemini_dir.mkdir(parents=True)
            external = _write_token(Path(src_dir) / "external-token")
            self_link = gemini_dir / NEW_NAME
            os.symlink(external, self_link)

            with patch("process.resolve_real_token_path", return_value=self_link):
                _, out_dir = setup_isolated_home(cwd)

            self.assertEqual(out_dir, gemini_dir)
            self.assertTrue(os.path.islink(self_link), "self-path symlink must survive")
            self.assertTrue(self_link.exists(), "must not become a self-referential (ELOOP) link")
            self.assertEqual(os.path.realpath(self_link), os.path.realpath(external))


if __name__ == "__main__":
    unittest.main()
