"""Memory v7 MMR + temporal decay."""
import time

from core.memory_retrieval_policy import apply_mmr, temporal_decay_multiplier


def test_mmr_reduces_near_duplicate_top_results():
    items = [
        {"score": 0.9, "content": "User prefers dark roast coffee every morning."},
        {"score": 0.88, "content": "User prefers dark roast coffee each morning."},
        {"score": 0.5, "content": "User commutes by bicycle to work."},
    ]
    out = apply_mmr(items, top_k=2)
    assert len(out) == 2
    texts = [i["content"] for i in out]
    assert any("bicycle" in t for t in texts)


def test_mmr_normalizes_different_score_scales():
    items = [
        {"score": 100.0, "content": "Alpha topic one."},
        {"score": 99.0, "content": "Alpha topic one duplicate."},
        {"score": 1.0, "content": "Beta topic two."},
    ]
    out = apply_mmr(items, top_k=2)
    assert len(out) == 2
    assert any("Beta" in i["content"] for i in out)


def test_preference_tier_skips_temporal_decay():
    mult = temporal_decay_multiplier("preference", {"last_used_at": int(time.time()) - 86400 * 100})
    assert mult == 1.0


def test_context_tier_decays_with_age():
    mult = temporal_decay_multiplier(
        "context",
        {"last_used_at": int(time.time()) - 86400 * 30},
    )
    assert mult < 1.0


def _mmr_comparing_with_every_pick(items: list[dict], top_k: int, compare) -> list[dict]:
    """The rule written out: each round compares every candidate with every pick."""
    scores = [float(c.get("score") or 0.0) for c in items]
    lo, span = min(scores), max(scores) - min(scores)
    selected: list[dict] = []
    remaining = list(items)
    while remaining and len(selected) < top_k:
        ranked = []
        for idx, cand in enumerate(remaining):
            rel = (scores[idx] - lo) / span if span > 1e-9 else float(scores[idx] > 0)
            sim = max((compare(cand["content"], p["content"]) for p in selected), default=0.0)
            ranked.append((idx, 0.7 * rel - (1.0 - 0.7) * sim, sim))
        ranked.sort(key=lambda r: r[1], reverse=True)
        pick = next((i for i, _mmr, sim in ranked if not selected or sim < 0.85), ranked[0][0])
        selected.append(remaining.pop(pick))
    return selected


def test_mmr_compares_each_candidate_with_each_pick_once(monkeypatch) -> None:
    """Comparing with every pick again in every round brought the help check to its time limit in CI."""
    import difflib
    import random

    from core import memory_retrieval_policy as policy

    calls = []

    class Counting(difflib.SequenceMatcher):
        def ratio(self) -> float:
            calls.append(1)
            return super().ratio()

    rng = random.Random(3)
    words = "river stone kiln glaze clay firing wheel slip cone ash".split()
    for _ in range(40):
        items = [
            {"id": i, "content": " ".join(rng.choices(words, k=rng.choice([2, 4, 9]))), "score": rng.choice([0.2, 0.5, rng.random()])}
            for i in range(24)
        ]
        expected = _mmr_comparing_with_every_pick(
            items, 12, lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()
        )
        calls.clear()
        with monkeypatch.context() as m:
            m.setattr(policy.difflib, "SequenceMatcher", Counting)
            out = apply_mmr(items, top_k=12)
        assert [x["id"] for x in out] == [x["id"] for x in expected]
        assert len(calls) == sum(24 - picked for picked in range(1, 12))
