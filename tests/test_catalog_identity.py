"""The catalog-identity hook keys Hermes' model cache on the signed-in account, not on the token.

A routine refresh rewrites ``token`` and keeps the account claims, so the cached catalog must
survive it; another account changes the claims and must re-key it. The hook parses only the two
non-secret claims and returns a hash: the address never leaves the method.
"""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Add plugin dir to sys.path
plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

try:
    import providers  # noqa: F401  — required to load the provider plugin package
except ImportError:
    raise unittest.SkipTest("Skipping test_catalog_identity.py: 'providers' module from Hermes Agent not found in PYTHONPATH.")


def _load_package():
    """Load the plugin entry as a real package so its ``from .process import ...`` resolves."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "antigravity_identity_entry", plugin_dir / "__init__.py",
        submodule_search_locations=[str(plugin_dir)],
    )
    assert spec and spec.loader  # noqa: S101 — test bootstrap, not production
    package = importlib.util.module_from_spec(spec)
    sys.modules["antigravity_identity_entry"] = package
    spec.loader.exec_module(package)
    return package


class CatalogAccountIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = _load_package()
        cls.profile = cls.package.antigravity_profile

    @classmethod
    def tearDownClass(cls):
        for name in [n for n in sys.modules if n == "antigravity_identity_entry" or n.startswith("antigravity_identity_entry.")]:
            del sys.modules[name]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config_dir = Path(tmp.name)
        previous = os.environ.get("ANTIGRAVITY_CONFIG_DIR")
        os.environ["ANTIGRAVITY_CONFIG_DIR"] = str(self.config_dir)
        if previous is None:
            self.addCleanup(os.environ.pop, "ANTIGRAVITY_CONFIG_DIR", None)
        else:
            self.addCleanup(os.environ.__setitem__, "ANTIGRAVITY_CONFIG_DIR", previous)

    def write_token(self, **claims):
        (self.config_dir / "antigravity-oauth-token").write_text(json.dumps(claims), encoding="utf-8")

    def identity(self):
        return self.profile.catalog_account_identity()

    def test_a_token_refresh_keeps_the_identity(self):
        self.write_token(auth_method="consumer", id_token_email="user@example.com",
                         token={"access_token": "a", "expiry": 1})
        before = self.identity()
        self.write_token(auth_method="consumer", id_token_email="user@example.com",
                         token={"access_token": "b", "expiry": 2})

        self.assertEqual(self.identity(), before)

    def test_another_account_changes_the_identity(self):
        self.write_token(auth_method="consumer", id_token_email="one@example.com")
        before = self.identity()
        self.write_token(auth_method="consumer", id_token_email="two@example.com")

        self.assertNotEqual(self.identity(), before)

    def test_no_token_file_is_the_missing_sentinel(self):
        self.assertEqual(self.identity(), "missing")

    def test_unreadable_claims_are_the_unreadable_sentinel(self):
        (self.config_dir / "antigravity-oauth-token").write_text("{not json", encoding="utf-8")
        self.assertEqual(self.identity(), "unreadable")
        (self.config_dir / "antigravity-oauth-token").write_text("[1, 2]", encoding="utf-8")
        self.assertEqual(self.identity(), "unreadable")

    def test_case_and_whitespace_do_not_change_the_identity(self):
        self.write_token(auth_method="consumer", id_token_email="User@Example.com")
        before = self.identity()
        self.write_token(auth_method=" Consumer ", id_token_email="  user@example.com \n")

        self.assertEqual(self.identity(), before)

    def test_the_identity_is_a_hash_that_leaks_nothing_and_writes_nothing(self):
        token = {"access_token": "SECRET-ACCESS-TOKEN-VALUE", "refresh_token": "SECRET-REFRESH"}
        self.write_token(auth_method="consumer", id_token_email="user@example.com", token=token)
        token_file = self.config_dir / "antigravity-oauth-token"
        before = token_file.read_bytes()

        identity = self.identity()

        self.assertRegex(identity, r"^[0-9a-f]{16}$")
        self.assertNotIn("user@example.com", identity)
        self.assertNotIn("example", identity)
        self.assertNotIn("SECRET", identity)
        self.assertEqual(token_file.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.config_dir.iterdir()), ["antigravity-oauth-token"])

    def test_the_hash_is_the_documented_claims_digest(self):
        # Locks the wire format the fingerprint folds in: method|email, lowercased, blake2b-8.
        self.write_token(auth_method="consumer", id_token_email="User@Example.com ")
        expected = hashlib.blake2b(b"consumer|user@example.com", digest_size=8).hexdigest()

        self.assertEqual(self.identity(), expected)


if __name__ == "__main__":
    unittest.main()
