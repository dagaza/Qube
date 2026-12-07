"""Sidecar prompt parsers and contracts."""
from __future__ import annotations

import unittest

from core.sidecar_prompts import (
    TITLE_CLOSING_INSTRUCTION,
    TITLE_SYSTEM_PROMPT,
    build_prompt_for_task,
    build_title_task_parts,
    format_title_exchange_context,
    instrument_title_parse,
    normalize_title_user_prompt,
    parse_task_output,
    task_inference_params,
)
from core.sidecar_types import SidecarTask


class TestSidecarPrompts(unittest.TestCase):
    def test_title_inference_max_tokens(self) -> None:
        params = task_inference_params(SidecarTask.title)
        self.assertEqual(params["max_tokens"], 20)

    def test_title_system_prompt_output_contract(self) -> None:
        self.assertIn("Output exactly one title", TITLE_SYSTEM_PROMPT)
        self.assertIn("2–6 words", TITLE_SYSTEM_PROMPT)
        self.assertIn("no markdown", TITLE_SYSTEM_PROMPT)
        self.assertIn("Remote Work Productivity", TITLE_SYSTEM_PROMPT)

    def test_title_system_prompt_keeps_names_and_bans_generic_words(self) -> None:
        self.assertIn("Keep specific names as written", TITLE_SYSTEM_PROMPT)
        self.assertIn("Never use one generic word", TITLE_SYSTEM_PROMPT)

    def test_title_request_fences_exchange_and_ends_with_instruction(self) -> None:
        _system, user = build_title_task_parts(
            "Should our team use Kafka or RabbitMQ for the event bus?",
            "Kafka suits high-throughput event streams; RabbitMQ suits task queues.",
        )
        self.assertTrue(user.startswith("<conversation>\nUser: Should our team use Kafka"))
        self.assertIn("\n\nAssistant: Kafka suits", user)
        self.assertTrue(user.endswith("</conversation>\n\n" + TITLE_CLOSING_INSTRUCTION))
        self.assertIn("naming its topic", TITLE_CLOSING_INSTRUCTION)

    def test_title_raw_prompt_uses_the_same_request(self) -> None:
        prompt = build_prompt_for_task(
            SidecarTask.title,
            chat_format="chatml",
            user_prompt="What can you do?",
            assistant_reply="I can answer questions and draft emails.",
        )
        self.assertIn("<conversation>", prompt)
        self.assertIn(TITLE_CLOSING_INSTRUCTION, prompt)

    def test_contradiction_judge_parses_duplicate(self) -> None:
        r = parse_task_output(SidecarTask.contradiction_judge, "duplicate")
        self.assertTrue(r.ok)
        self.assertEqual(r.parsed.get("verdict"), "duplicate")

    def test_reflection_label_json(self) -> None:
        r = parse_task_output(
            SidecarTask.reflection_label,
            '{"label": "durable_user_fact"}',
        )
        self.assertEqual(r.parsed.get("label"), "durable_user_fact")

    def test_episode_summary_lines(self) -> None:
        raw = "SUMMARY: User discussed project alpha.\nTOPICS: alpha, planning"
        r = parse_task_output(SidecarTask.episode_summary, raw)
        self.assertIn("project alpha", r.parsed.get("summary", ""))
        self.assertIn("alpha", r.parsed.get("topics", []))

    def test_title_lotr_request_uses_topic_not_plot(self) -> None:
        user = "Generate a comprehensive explanation of the Lord of the Rings story"
        assistant = (
            "The Lord of the Rings is an epic fantasy saga by J.R.R. Tolkien. "
            "The story follows Frodo Baggins, a hobbit who inherits the One Ring."
        )
        raw = (
            "The Lord of the Rings follows Frodo Baggins on his quest to "
            "destroy the One Ring"
        )
        r = parse_task_output(
            SidecarTask.title,
            raw,
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        title = r.parsed.get("title") or ""
        self.assertEqual(title, "Lord of the Rings")
        self.assertNotIn("follows", title.lower())
        self.assertNotIn("frodo", title.lower())

    def test_title_accepts_embedded_topic_from_user_prompt(self) -> None:
        user = "Generate a comprehensive explanation of the Lord of the Rings story"
        r = parse_task_output(
            SidecarTask.title,
            "Lord of the Rings",
            user_prompt=user,
            assistant_reply="Epic fantasy by Tolkien.",
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.parsed.get("title"), "Lord of the Rings")

    def test_title_strips_quotes(self) -> None:
        r = parse_task_output(SidecarTask.title, '"Sky Color"')
        self.assertEqual(r.parsed.get("title"), "Sky Color")

    def test_title_prompt_includes_no_think_for_qwen3(self) -> None:
        prompt = build_prompt_for_task(
            SidecarTask.title,
            model_path="/models/cognition/Qwen3-1.7B-Q6_K.gguf",
            user_prompt="weather in Copenhagen",
            assistant_reply="Expect cool rain this afternoon.",
        )
        self.assertIn("/no_think", prompt)
        self.assertIn("Assistant:", prompt)
        self.assertIn("cool rain", prompt)

    def test_title_exchange_context_includes_both_turns(self) -> None:
        ctx = format_title_exchange_context(
            "What is the weather in Copenhagen today?",
            "Rain is likely with highs near 12C.",
        )
        self.assertIn("User:", ctx)
        self.assertIn("Assistant:", ctx)
        self.assertIn("Copenhagen", ctx)
        self.assertIn("Rain is likely", ctx)

    def test_title_rejects_verbatim_user_echo(self) -> None:
        user = (
            "Can you walk me through setting up a reverse proxy with nginx "
            "on Ubuntu for a small home lab?"
        )
        r = parse_task_output(
            SidecarTask.title,
            "Can you walk me through setting up a reverse proxy with nginx on Ubuntu",
            user_prompt=user,
            assistant_reply="Start by installing nginx and enabling the site config.",
        )
        self.assertTrue(r.ok)
        title = r.parsed.get("title") or ""
        self.assertNotIn("walk me through", title.lower())
        self.assertLessEqual(len(title.split()), 8)

    def test_title_fallback_prefers_assistant_topic(self) -> None:
        r = parse_task_output(
            SidecarTask.title,
            "<Think>\nplanning title\n",
            user_prompt="Hey there, can you help me with something quick?",
            assistant_reply="Quantum tunneling lets particles cross barriers classically forbidden.",
        )
        self.assertTrue(r.ok)
        title = (r.parsed.get("title") or "").lower()
        self.assertTrue(
            "quantum" in title or "tunneling" in title,
            msg=f"expected assistant topic, got {title!r}",
        )

    def test_title_strips_qwen3_think_block(self) -> None:
        raw = (
            "<Think>\nUser wants a title about the sky.\n</Think>\n"
            "blue sky"
        )
        r = parse_task_output(SidecarTask.title, raw)
        self.assertTrue(r.ok)
        self.assertEqual(r.parsed.get("title"), "Blue Sky")
        self.assertNotIn("Think", r.text)
        self.assertNotIn("\n", r.text)

    def test_title_think_only_falls_back_to_user_prompt(self) -> None:
        raw = "<Think>\nUser asked about the weather topic.\nStill planning.\n"
        r = parse_task_output(
            SidecarTask.title,
            raw,
            user_prompt="What is the weather in Copenhagen today?",
            assistant_reply="Rain and wind are expected this afternoon in Copenhagen.",
        )
        self.assertTrue(r.ok)
        title = r.parsed.get("title") or ""
        self.assertNotIn("Think", title)
        self.assertTrue(
            "weather" in title.lower()
            or "rain" in title.lower()
            or "copenhagen" in title.lower(),
        )

    def test_title_empty_model_output_uses_user_prompt(self) -> None:
        r = parse_task_output(
            SidecarTask.title,
            "",
            user_prompt="Explain quantum tunneling simply",
        )
        self.assertFalse(r.ok)

    def test_title_essay_request_uses_topic_not_format(self) -> None:
        user = (
            "Write a comprehensive, scholarly essay of at least 1,000 words "
            "on the evolution of human problem solving throughout history."
        )
        assistant = (
            "The evolution of human problem solving spans millennia, "
            "from early tool use to formal mathematics."
        )
        r = parse_task_output(
            SidecarTask.title,
            "Scholarly Essay Least 1000",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        title = (r.parsed.get("title") or "").lower()
        self.assertNotIn("1000", title)
        self.assertNotIn("least", title)
        self.assertNotIn("essay", title)
        self.assertTrue(
            "problem" in title or "evolution" in title or "solving" in title,
            msg=f"expected topic title, got {title!r}",
        )

    def test_title_essay_prefers_markdown_heading(self) -> None:
        user = (
            "Write a detailed essay of at least 500 words on renewable energy policy."
        )
        assistant = (
            "# Renewable Energy Policy\n\n"
            "Governments worldwide are revisiting subsidies and grid integration rules."
        )
        r = parse_task_output(
            SidecarTask.title,
            "Essay Least 500 Words",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        self.assertIn("renewable", (r.parsed.get("title") or "").lower())

    def test_title_prompt_mentions_writing_task_examples(self) -> None:
        prompt = build_prompt_for_task(
            SidecarTask.title,
            user_prompt="Write an essay on climate change",
            assistant_reply="Climate change affects weather patterns globally.",
        )
        self.assertIn("Climate Change", prompt)
        self.assertIn("ignore word counts", prompt)

    def test_title_qa_prefers_model_over_assistant_topic(self) -> None:
        user = "who won the NBA finals"
        assistant = (
            "The New York Knicks defeated the Boston Celtics in the 2025 NBA Finals."
        )
        r = parse_task_output(
            SidecarTask.title,
            "NBA Finals",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        title = (r.parsed.get("title") or "").lower()
        self.assertIn("nba", title)
        self.assertNotIn("knicks", title)
        selection = r.parsed.get("selection") or {}
        self.assertEqual(selection.get("path"), "model_line")

    def test_title_tcp_ip_prefers_model_topic_not_answer_opening(self) -> None:
        user = "explain to me how TCP/IP works"
        assistant = (
            "TCP/IP works by dividing network communication into layers. "
            "The Internet Protocol handles routing."
        )
        r = parse_task_output(
            SidecarTask.title,
            "TCP/IP",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        title = r.parsed.get("title") or ""
        self.assertNotIn("dividing", title.lower())
        self.assertIn("TCP", title.upper())
        selection = r.parsed.get("selection") or {}
        self.assertEqual(selection.get("path"), "model_line")

    def test_title_nginx_setup_uses_model_label(self) -> None:
        user = (
            "Can you walk me through setting up a reverse proxy with nginx on Ubuntu?"
        )
        assistant = "Start by installing nginx and enabling the site config."
        r = parse_task_output(
            SidecarTask.title,
            "Nginx Reverse Proxy",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.parsed.get("title"), "Nginx Reverse Proxy")
        self.assertNotIn("installing", (r.parsed.get("title") or "").lower())

    def test_title_accepts_single_token_oauth(self) -> None:
        user = "How does OAuth work?"
        assistant = (
            "OAuth is an authorization framework that allows third-party applications "
            "to access user resources."
        )
        r = parse_task_output(
            SidecarTask.title,
            "OAuth",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.parsed.get("title"), "OAuth")
        selection = r.parsed.get("selection") or {}
        self.assertEqual(selection.get("path"), "model_line")

    def test_title_explain_prompt_rejects_truncated_model_word(self) -> None:
        user = "Please explain to me Actor-Network Theory"
        assistant = (
            "Actor-Network Theory (ANT) is a sociological framework developed by "
            "Bruno Latour and others."
        )
        r = parse_task_output(
            SidecarTask.title,
            "Actors",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        title = r.parsed.get("title") or ""
        self.assertIn("network", title.lower())
        self.assertIn("theory", title.lower())
        self.assertNotEqual(title.lower(), "actors")
        selection = r.parsed.get("selection") or {}
        self.assertNotEqual(selection.get("path"), "model_line")

    def test_title_selection_includes_fallback_scores(self) -> None:
        r = parse_task_output(
            SidecarTask.title,
            "<Think>\nplanning title\n",
            user_prompt="Hey there, can you help me with something quick?",
            assistant_reply="Quantum tunneling lets particles cross barriers.",
        )
        self.assertTrue(r.ok)
        selection = r.parsed.get("selection") or {}
        self.assertEqual(selection.get("path"), "fallback_tournament")
        self.assertGreater(float(selection.get("winner_score") or 0.0), 0.0)
        self.assertTrue(selection.get("winner_source"))

    def test_title_debate_prompt_uses_quoted_topic_not_assistant_opening(self) -> None:
        user = (
            'Play devil\'s advocate and steelman both sides of the argument: '
            '"Remote work always hurts productivity"'
        )
        assistant = (
            "Remote work can indeed hurt productivity when teams lack clear "
            "communication protocols, leading to isolation and blurred boundaries "
            "that erode focus. However, steelmanning the counter-argument reveals "
            "that for many roles, remote work significantly boosts output by "
            "eliminating commuting time and reducing office distractions."
        )
        r = parse_task_output(
            SidecarTask.title,
            "Remote Work Indeed Hurt Productivity",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        title = (r.parsed.get("title") or "").lower()
        self.assertIn("remote", title)
        self.assertIn("productivity", title)
        self.assertNotIn("indeed", title)
        self.assertNotIn("hurt", title)
        selection = r.parsed.get("selection") or {}
        self.assertEqual(selection.get("winner_source"), "quoted_topic")

    def test_title_debate_think_only_fallback_prefers_quoted_topic(self) -> None:
        user = (
            'Steelman both sides: "Remote work always hurts productivity"'
        )
        assistant = (
            "Remote work can indeed hurt productivity when communication is weak, "
            "but it can also boost focus for many knowledge workers."
        )
        r = parse_task_output(
            SidecarTask.title,
            "<Think>\nplanning title\n",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.parsed.get("title"), "Remote Work Productivity")
        selection = r.parsed.get("selection") or {}
        self.assertEqual(selection.get("path"), "quoted_topic")

    def test_title_prompt_mentions_debate_example(self) -> None:
        prompt = build_prompt_for_task(
            SidecarTask.title,
            user_prompt=(
                'Steelman both sides: "Remote work always hurts productivity"'
            ),
            assistant_reply="Remote work can help or hurt depending on context.",
        )
        self.assertIn("Remote Work Productivity", prompt)
        self.assertIn("devil's-advocate", prompt)

    def test_companion_line_parses_json(self) -> None:
        raw = '{"line":"Still here.","kind":"idle_quip"}'
        r = parse_task_output(SidecarTask.companion_line, raw)
        self.assertTrue(r.ok)
        self.assertEqual(r.text, "Still here.")
        self.assertEqual(r.parsed.get("kind"), "idle_quip")

    def test_companion_line_skip(self) -> None:
        r = parse_task_output(SidecarTask.companion_line, '{"line":"","kind":"skip"}')
        self.assertFalse(r.ok)
        self.assertEqual(r.error, "skip")

    def test_companion_line_truncates_long_line(self) -> None:
        long_line = "x" * 100
        raw = f'{{"line":"{long_line}","kind":"idle_quip"}}'
        r = parse_task_output(SidecarTask.companion_line, raw)
        self.assertTrue(r.ok)
        self.assertLessEqual(len(r.text), 72)

    def test_companion_line_v2_rewrite_prompt(self) -> None:
        from core.sidecar_prompts import build_prompt_for_task

        prompt = build_prompt_for_task(
            SidecarTask.companion_line,
            model_path="/models/cognition/Qwen3-1.7B-Q6_K.gguf",
            expression_level=2,
            thought={"intent": "wellbeing", "mood": "warm", "energy": "low"},
            observation={"type": "settings_preview", "facts": {}},
            seed_line="Still here if you need me.",
            trigger="test",
        )
        self.assertIn("seed_line", prompt)
        self.assertIn("Rephrase", prompt)
        self.assertIn("/no_think", prompt)

    def test_companion_line_rejects_low_quality_json(self) -> None:
        raw = '{"line":"Maybe something about the companion","kind":"idle_quip"}'
        r = parse_task_output(SidecarTask.companion_line, raw, trigger="idle")
        self.assertFalse(r.ok)
        self.assertEqual(r.error, "low_quality")

    def test_companion_line_partial_json_line_field(self) -> None:
        raw = '{"line":"Still here if you need me'
        r = parse_task_output(SidecarTask.companion_line, raw, trigger="test")
        self.assertTrue(r.ok)
        self.assertIn("Still here", r.text)

    def test_companion_line_rejects_tutorial_only_output(self) -> None:
        raw = '"Welcome to the Qube desktop companion, where you can customize your Qube set'
        r = parse_task_output(SidecarTask.companion_line, raw, trigger="test")
        self.assertFalse(r.ok)
        self.assertEqual(r.error, "parse_fail")

    def test_companion_line_fallback_salvages_prose(self) -> None:
        raw = (
            '"Welcome to the settings preview. Here\'s a sample: "Hello, world!"'
        )
        r = parse_task_output(
            SidecarTask.companion_line,
            raw,
            trigger="test",
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.text, "Hello, world!")

    def test_normalize_title_user_prompt_strips_composer_tokens(self) -> None:
        raw = (
            "@[tool:internet] @[skill:interview_preparation]\n\n"
            "I am a mechanical engineer applying to UVX Technologies."
        )
        cleaned = normalize_title_user_prompt(raw)
        self.assertNotIn("@[", cleaned)
        self.assertNotIn("tool:internet", cleaned)
        self.assertIn("mechanical engineer", cleaned)

    def test_title_accepts_year_in_sidecar_output(self) -> None:
        user = "Who won the NBA Finals in 2026?"
        assistant = "The New York Knicks won the 2026 NBA Finals. [1]"
        r = parse_task_output(
            SidecarTask.title,
            "NBA Finals 2026",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.parsed.get("title"), "NBA Finals 2026")

    def test_title_accepts_numbered_standard_in_sidecar_output(self) -> None:
        user = "Explain ISO 14001 environmental management to me"
        assistant = "ISO 14001 is an international standard for environmental management systems."
        r = parse_task_output(
            SidecarTask.title,
            "ISO 14001 Explanation",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.parsed.get("title"), "ISO 14001 Explanation")

    def test_title_web_meta_prompt_fallback_uses_topic_not_meta(self) -> None:
        user = (
            "Can you look online for which countries played in the first day "
            "of the World Cup this year?"
        )
        assistant = "South Korea defeated Czechia on the opening day. [1]"
        parsed = instrument_title_parse(
            "",
            user_prompt=user,
            assistant_reply=assistant,
        )
        title = (parsed.final_title or "").lower()
        self.assertNotIn("look online", title)
        self.assertNotIn("search the", title)
        self.assertIn("world cup", title)

    def test_title_web_meta_sidecar_output_not_rejected(self) -> None:
        user = (
            "Can you look online for which countries played in the first day "
            "of the World Cup this year?"
        )
        assistant = "South Korea defeated Czechia on the opening day. [1]"
        r = parse_task_output(
            SidecarTask.title,
            "World Cup 2026 Participants",
            user_prompt=user,
            assistant_reply=assistant,
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.parsed.get("title"), "World Cup 2026 Participants")

    def test_build_title_task_parts_strips_composer_at_titling_boundary(self) -> None:
        raw = "@[tool:internet] @[skill:research_synthesis] Who won the NBA Finals?"
        _system, user_content = build_title_task_parts(raw)
        self.assertNotIn("@[", user_content)
        self.assertIn("Who won the NBA Finals", user_content)


def _title(raw: str, user: str, assistant: str = "") -> tuple[str, str]:
    r = parse_task_output(SidecarTask.title, raw, user_prompt=user, assistant_reply=assistant)
    return r.parsed.get("title") or "", (r.parsed.get("selection") or {}).get("path") or ""


class TestTitlePostProcessing(unittest.TestCase):
    """Post-processing keeps a valid model title as written (title barrage, step 3)."""

    def test_keeps_acronyms_and_mixed_case(self) -> None:
        cases = [
            ("NATO expansion history", "How did NATO grow after 1990?", "NATO Expansion History"),
            ("TCP vs UDP", "Explique-moi la différence entre TCP et UDP", "TCP vs UDP"),
            ("iPhone battery drain", "My iPhone battery drains overnight", "iPhone Battery Drain"),
            ("OCR for scanned PDFs", "How do I extract text from a scanned PDF?", "OCR for Scanned PDFs"),
            ("Artemis II launch date", "Look online for the latest Artemis II launch date", "Artemis II Launch Date"),
            ("Python GIL", "Explain Python's GIL like I'm a junior dev", "Python GIL"),
            ("macOS window tiling", "snap windows to halves of the screen on macOS?", "macOS Window Tiling"),
            ("unique_ptr vs shared_ptr", "C++ smart pointers: unique_ptr or shared_ptr?", "unique_ptr vs shared_ptr"),
        ]
        for raw, user, expected in cases:
            with self.subTest(raw=raw):
                title, path = _title(raw, user)
                self.assertEqual(title, expected)
                self.assertEqual(path, "model_line")

    def test_keeps_apostrophes_inside_words(self) -> None:
        for raw, expected in (
            ("Dragon's Library", "Dragon's Library"),
            ("Python's GIL", "Python's GIL"),
            ("Alzheimer’s Disease Causes", "Alzheimer’s Disease Causes"),
            ("'Sky Color'", "Sky Color"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(_title(raw, "a question")[0], expected)

    def test_common_topic_words_are_not_banned(self) -> None:
        cases = [
            ("Search Engine Optimization", "How do I improve my site's ranking on Google?"),
            ("User Authentication Storage", "How should I store passwords for user login?"),
            ("Message Queue Comparison", "Kafka vs RabbitMQ for our event bus?"),
            ("Python 3.13 New Features", "What's new in Python 3.13?"),
            ("Extract Text From PDF", "How do I extract text from a scanned PDF?"),
            ("Novel Title Ideas", "Give me some title ideas for my novel"),
            ("Pixel Art Platformer Engine", "Which game engine for a 2D platformer?"),
            ("Web Development Basics", "Where do I start with making websites?"),
        ]
        for raw, user in cases:
            with self.subTest(raw=raw):
                title, path = _title(raw, user)
                self.assertEqual(title, raw)
                self.assertEqual(path, "model_line")

    def test_short_topic_prompt_can_be_its_own_title(self) -> None:
        cases = [
            ("Sourdough Starter Tips", "Sourdough starter tips"),
            ("Taxes", "taxes"),
            ("taxes", "taxes"),
            ("Hiking Trails Near Denver", "Best hiking trails near Denver"),
            ("Rotator Cuff Tear", "@[tool:pubmed] Rotator cuff tear treatments"),
        ]
        for raw, user in cases:
            with self.subTest(raw=raw):
                title, path = _title(raw, user, "Here are some details.")
                self.assertEqual(title.lower(), raw.lower())
                self.assertEqual(path, "model_line")

    def test_still_rejects_copied_requests(self) -> None:
        title, path = _title(
            "Tell Me About Black Holes",
            "tell me about black holes",
            "Black holes are regions of spacetime where gravity is so strong...",
        )
        self.assertNotEqual(path, "model_line")
        self.assertNotIn("tell me", title.lower())

    def test_strips_decoration_around_the_title(self) -> None:
        for raw, expected in (
            ("Rust Borrow Checker.", "Rust Borrow Checker"),
            ("**Kafka vs RabbitMQ**", "Kafka vs RabbitMQ"),
            ("Title: Sourdough Basics", "Sourdough Basics"),
            ("# Docker Compose Networking", "Docker Compose Networking"),
            ("What's New in Python 3.13?", "What's New in Python 3.13"),
            ("Moving to Washington D.C.", "Moving to Washington D.C."),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(_title(raw, "a question")[0], expected)

    def test_rejects_meta_commentary_and_cut_off_fragments(self) -> None:
        for raw in (
            "The user wants a title about sourdough",
            "Here is a title",
            "Taxes a Broad Topic a",
            "Guide to the",
        ):
            with self.subTest(raw=raw):
                _title_text, path = _title(raw, "Sourdough starter tips?")
                self.assertNotEqual(path, "model_line")

    def test_web_search_echo_still_rejected(self) -> None:
        title, path = _title(
            "Search For Framework Laptop Reviews",
            "Search the web for reviews of the Framework Laptop 13",
            "Reviewers generally praise the Framework Laptop 13's repairability.",
        )
        self.assertNotEqual(path, "model_line")
        self.assertFalse(title.lower().startswith("search"))


if __name__ == "__main__":
    unittest.main()
