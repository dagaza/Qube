"""Overall progress of one bootstrap download run, weighted by size.

The splash's main bar shows this fraction while models download. Each model
counts by the bytes it still has to fetch (``weights``), so a 5 GB language
model moves the bar more than a 90 MB reranker, and a model already on disk
(weight 0) does not move it at all. Within a model, the bytes of all its files
add up: a model made of several files (Whisper, Balanced search) fills its share
once instead of restarting for each file.

The fraction never goes backwards. A model counts as finished when its turn ends,
whether or not its download succeeded, since the run then moves on.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping

OverallProgressCallback = Callable[[float], None]

# A model's share stays just short of full until its last file is in place.
_MODEL_CAP = 0.99
# Report at most once per 0.1 % of the run (the bar shows whole percent).
_REPORT_STEPS = 1000


class BootstrapDownloadProgress:
    """Size-weighted, forward-only fraction (0.0–1.0) across a download run."""

    def __init__(
        self,
        weights: Mapping[Hashable, int],
        on_change: OverallProgressCallback | None = None,
    ) -> None:
        self._weights = {key: int(w) for key, w in weights.items() if int(w) > 0}
        self._total = sum(self._weights.values())
        self._on_change = on_change
        self._finished: set[Hashable] = set()
        self._finished_weight = 0
        self._current: Hashable | None = None
        self._bytes_before_file = 0
        self._file_done = 0
        self._file_total = 0
        self._fraction = 0.0
        self._reported_step = -1

    @property
    def fraction(self) -> float:
        return self._fraction

    def begin_model(self, key: Hashable) -> None:
        """Start counting bytes toward ``key`` (ignored when it has no weight)."""
        self._current = key if key in self._weights and key not in self._finished else None
        self._bytes_before_file = 0
        self._file_done = 0
        self._file_total = 0

    def file_started(self, total_bytes: int) -> None:
        """A new file of the current model starts; ``total_bytes`` is 0 when unknown."""
        if self._current is None:
            return
        self._bytes_before_file += self._file_done
        self._file_done = 0
        self._file_total = max(0, int(total_bytes))

    def file_given_up(self) -> None:
        """What came of this file doesn't count: it is fetched again from its beginning."""
        self._file_done = 0
        self._file_total = 0

    def add_bytes(self, count: int) -> None:
        if self._current is None or count <= 0:
            return
        self._file_done += int(count)
        self._publish()

    def finish_model(self, key: Hashable) -> None:
        if key in self._weights and key not in self._finished:
            self._finished.add(key)
            self._finished_weight += self._weights[key]
        if self._current == key:
            self._current = None
        self._publish()

    def _current_share(self) -> float:
        if self._current is None:
            return 0.0
        weight = self._weights[self._current]
        received = self._bytes_before_file + self._file_done
        # The weight is an estimate; when the server says the files are larger,
        # follow the real size so the bar does not stall at the model's cap.
        expected = max(weight, self._bytes_before_file + max(self._file_total, self._file_done))
        return weight * min(received / expected, _MODEL_CAP)

    def _publish(self) -> None:
        if self._total <= 0:
            return
        raw = (self._finished_weight + self._current_share()) / self._total
        self._fraction = max(self._fraction, min(1.0, raw))
        step = int(self._fraction * _REPORT_STEPS)
        if step != self._reported_step:
            self._reported_step = step
            if self._on_change is not None:
                self._on_change(self._fraction)
