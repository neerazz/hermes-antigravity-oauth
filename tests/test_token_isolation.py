"""Tests for ANTIGRAVITY_CONFIG_DIR private-copy isolation, SSH_TTY forcing, sync-back, and .bak recovery."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import process


class TokenIsolationTests(unittest.TestCase):
    def test_explicit_config_dir_uses_private_copy_and_no_keychain_link(self):
        with tempfile.TemporaryDirectory() as cfg_dir, tempfile.TemporaryDirectory() as cwd:
            canonical = Path(cfg_dir) / "antigravity-oauth-token"
            canonical.write_text(json.dumps({"access_token": "tok1", "expiry": "t1"}), encoding="utf-8")
            with patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": cfg_dir}, clear=False):
                iso_home, iso_gemini = process.setup_isolated_home(cwd)
                iso_token = iso_gemini / "antigravity-oauth-token"
                self.assertTrue(iso_token.is_file())
                self.assertFalse(os.path.islink(iso_token), "must be a private copy, not a symlink")
                self.assertFalse((iso_home / "Library" / "Keychains").exists())

    def test_build_child_env_sets_ssh_tty_on_darwin_with_config_dir(self):
        with tempfile.TemporaryDirectory() as cfg_dir, tempfile.TemporaryDirectory() as iso_home:
            clean_env = {k: v for k, v in os.environ.items() if k != "SSH_TTY"}
            clean_env["ANTIGRAVITY_CONFIG_DIR"] = cfg_dir
            with patch.dict(os.environ, clean_env, clear=True), patch.object(process.sys, "platform", "darwin"):
                env = process.build_child_env(iso_home)
                self.assertEqual(env.get("SSH_TTY"), "/dev/ttys000")

    def test_sync_back_promotes_valid_refreshed_token_and_rejects_corrupt(self):
        with tempfile.TemporaryDirectory() as cfg_dir, tempfile.TemporaryDirectory() as cwd:
            canonical = Path(cfg_dir) / "antigravity-oauth-token"
            old_payload = json.dumps({"access_token": "old_tok", "expiry": "t1"})
            canonical.write_text(old_payload, encoding="utf-8")
            old_ts = time.time() - 60
            os.utime(canonical, (old_ts, old_ts))

            with patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": cfg_dir}, clear=False):
                _, iso_gemini = process.setup_isolated_home(cwd)
                iso_token = iso_gemini / "antigravity-oauth-token"

                # Corrupt trailing byte (#2111) must be rejected
                iso_token.write_text(old_payload + "}", encoding="utf-8")
                self.assertFalse(process.sync_isolated_token_back(iso_gemini))
                self.assertEqual(canonical.read_text(encoding="utf-8"), old_payload)

                # Valid newer JSON must be promoted and previous saved to .bak
                new_payload = json.dumps({"access_token": "new_tok", "expiry": "t2"})
                iso_token.write_text(new_payload, encoding="utf-8")
                self.assertTrue(process.sync_isolated_token_back(iso_gemini))
                self.assertEqual(canonical.read_text(encoding="utf-8"), new_payload)
                bak = Path(cfg_dir) / "antigravity-oauth-token.bak"
                self.assertEqual(bak.read_text(encoding="utf-8"), old_payload)

    def test_resolve_auto_restores_from_backup_when_missing_or_corrupt(self):
        with tempfile.TemporaryDirectory() as cfg_dir:
            canonical = Path(cfg_dir) / "antigravity-oauth-token"
            bak = Path(cfg_dir) / "antigravity-oauth-token.bak"
            good_payload = json.dumps({"access_token": "good_tok", "expiry": "t1"})
            bak.write_text(good_payload, encoding="utf-8")

            with patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": cfg_dir}, clear=False):
                # Case 1: canonical missing
                resolved = process.resolve_real_token_path()
                self.assertEqual(resolved, canonical)
                self.assertEqual(canonical.read_text(encoding="utf-8"), good_payload)

                # Case 2: canonical corrupted with stray trailing byte
                canonical.write_text(good_payload + "}", encoding="utf-8")
                resolved = process.resolve_real_token_path()
                self.assertEqual(resolved, canonical)
                self.assertEqual(canonical.read_text(encoding="utf-8"), good_payload)


if __name__ == "__main__":
    unittest.main()
