"""Tests for preference policy merge and tool augmentation."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.preference_policy import apply_tool_policy, resolve_preference_policy
from core.user_profile import UserProfileStore


class PreferencePolicyMergeTests(unittest.TestCase):
    def test_explicit_overrides_inferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile_path = os.path.join(tmp, "user_profile.json")
            store = UserProfileStore(path=profile_path)
            store.set_inferred("units", "imperial", confidence=0.9)
            with patch("core.preference_policy.get_user_profile_store", return_value=store):
                with patch("core.preference_policy.get_profile_units", return_value="metric"):
                    with patch("core.preference_policy.get_profile_locale", return_value=None):
                        with patch("core.preference_policy.get_profile_display_name", return_value=None):
                            with patch("core.preference_policy.get_profile_verbosity", return_value=None):
                                policy = resolve_preference_policy()
            self.assertEqual(policy.get("units"), "metric")
            self.assertEqual(policy.provenance_of("units"), "explicit")

    def test_inferred_fills_when_explicit_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile_path = os.path.join(tmp, "user_profile.json")
            store = UserProfileStore(path=profile_path)
            store.set_inferred("units", "metric", confidence=0.85)
            with patch("core.preference_policy.get_user_profile_store", return_value=store):
                with patch("core.preference_policy.get_profile_units", return_value=None):
                    with patch("core.preference_policy.get_profile_locale", return_value=None):
                        with patch("core.preference_policy.get_profile_display_name", return_value=None):
                            with patch("core.preference_policy.get_profile_verbosity", return_value=None):
                                policy = resolve_preference_policy()
            self.assertEqual(policy.get("units"), "metric")
            self.assertEqual(policy.provenance_of("units"), "inferred")

    def test_session_overrides_explicit(self):
        with patch("core.preference_policy.get_user_profile_store") as mock_store:
            mock_store.return_value.get_inferred_preferences.return_value = {}
            with patch("core.preference_policy.get_profile_units", return_value="metric"):
                with patch("core.preference_policy.get_profile_locale", return_value=None):
                    with patch("core.preference_policy.get_profile_display_name", return_value=None):
                        with patch("core.preference_policy.get_profile_verbosity", return_value=None):
                            policy = resolve_preference_policy(
                                session_overrides={"units": "imperial"},
                            )
        self.assertEqual(policy.get("units"), "imperial")
        self.assertEqual(policy.provenance_of("units"), "session")

    def test_tool_policy_augments_weather_query(self):
        with patch("core.preference_policy.get_user_profile_store") as mock_store:
            mock_store.return_value.get_inferred_preferences.return_value = {
                "units": {"value": "metric", "confidence": 0.9, "source": "conversation"},
            }
            with patch("core.preference_policy.get_profile_units", return_value=None):
                with patch("core.preference_policy.get_profile_locale", return_value=None):
                    with patch("core.preference_policy.get_profile_display_name", return_value=None):
                        with patch("core.preference_policy.get_profile_verbosity", return_value=None):
                            policy = resolve_preference_policy()
        out = apply_tool_policy("What's the weather like?", policy, tool="internet")
        self.assertIn("metric", out.lower())
        self.assertIn("celsius", out.lower())


class DropInferredTests(unittest.TestCase):
    """U3d (UD17): while a profile is active, the prompt's hint carries only what the user set."""

    def _policy(self, *, units=None, display_name=None, session=None, drop_inferred: bool):
        with tempfile.TemporaryDirectory() as tmp:
            store = UserProfileStore(path=os.path.join(tmp, "user_profile.json"))
            store.set_inferred("units", "imperial", confidence=0.9)
            store.set_inferred("verbosity", "concise", confidence=0.9)
            with patch("core.preference_policy.get_user_profile_store", return_value=store), \
                    patch("core.preference_policy.get_profile_units", return_value=units), \
                    patch("core.preference_policy.get_profile_locale", return_value=None), \
                    patch("core.preference_policy.get_profile_display_name", return_value=display_name), \
                    patch("core.preference_policy.get_profile_verbosity", return_value=None):
                return resolve_preference_policy(session_overrides=session, drop_inferred=drop_inferred)

    def test_by_default_the_inferred_values_stay(self):
        policy = self._policy(drop_inferred=False)
        self.assertEqual(policy.get("units"), "imperial")
        self.assertEqual(policy.provenance_of("verbosity"), "inferred")
        self.assertEqual(policy.compact_prompt_context(route="NONE"), "User prefs: imperial units, concise tone. Apply silently.")

    def test_without_inferred_values_nothing_is_left(self):
        policy = self._policy(drop_inferred=True)
        self.assertEqual(policy.fields, {})
        self.assertFalse(policy.has_presentation_prefs())
        self.assertEqual(policy.compact_prompt_context(route="NONE"), "")

    def test_explicit_values_and_session_overrides_stay(self):
        policy = self._policy(units="metric", display_name="Sam", session={"locale": "en-GB"}, drop_inferred=True)
        self.assertEqual({key: field.provenance for key, field in policy.fields.items()}, {
            "units": "explicit", "temperature": "explicit", "wind_speed": "explicit", "display_name": "explicit",
            "locale": "session",
        })
        self.assertEqual(policy.compact_prompt_context(route="NONE"), 'User prefs: metric units, call user "Sam". Apply silently.')

    def test_web_weather_queries_keep_the_inferred_units(self):
        # UD5: the worker keeps the full policy for web queries; only the hint drops inferred values.
        out = apply_tool_policy("What's the weather like in Leeds?", self._policy(drop_inferred=False), tool="internet")
        self.assertIn("fahrenheit mph imperial", out)


if __name__ == "__main__":
    unittest.main()
