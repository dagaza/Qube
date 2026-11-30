"""Calibration of the multilingual cross-encoder onto MiniLM-L-6's scale (plan S39, D86).

The multilingual reranker (``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1``, int8,
256-token cap) scores on a different scale from the English MiniLM-L-6, whose raw
logits every gate's thresholds are calibrated on (S4, S7, S35). Rather than a
second set of thresholds in every gate, its scores are mapped onto MiniLM-L-6's
scale, one map per path, so the gates, ``relevance_probability`` and the
web gate's rank prior see one scale whichever model scored.

Each map is monotone and label-free: on S38's English pairs (S24's 63
knowledge-quality fixtures, S33's library and memory pools on all three
embedders) both models scored the same (question, passage) pairs; the knots are
the two models' score quantiles at k/40 (k = 0..40). A multilingual score maps
to the MiniLM-L-6 score at the same rank among that path's pairs. Between knots
the map is linear; beyond the end knots it continues with slope 1. S39 checked
the maps on S37's non-English fixtures through today's gates (V-rows in
docs/knowledge_retrieval_followups.md).

Paths: ``scientific`` (the scientific gate, deep-research merge, citation
grounding), ``web`` (general web results and their fetched sections),
``trusted_finance`` (the trusted-knowledge and finance gates), ``library``
(plain-chat library and @library) and ``memory`` (memory recall).
"""

from __future__ import annotations

import bisect

CALIBRATION_SCIENTIFIC = "scientific"
CALIBRATION_WEB = "web"
CALIBRATION_TRUSTED_FINANCE = "trusted_finance"
CALIBRATION_LIBRARY = "library"
CALIBRATION_MEMORY = "memory"
CALIBRATIONS = (
    CALIBRATION_SCIENTIFIC,
    CALIBRATION_WEB,
    CALIBRATION_TRUSTED_FINANCE,
    CALIBRATION_LIBRARY,
    CALIBRATION_MEMORY,
)

# (multilingual score, MiniLM-L-6 score) at the k/40 quantiles of each path's pairs.
_KNOTS: dict[str, tuple[tuple[float, float], ...]] = {
    "scientific": (  # 589 pairs
        (-10.559, -11.459), (-10.366, -11.375), (-10.193, -11.337), (-10.014, -11.274),
        (-9.892, -11.230), (-9.671, -11.169), (-9.429, -11.064), (-8.983, -10.971),
        (-8.602, -10.742), (-8.182, -10.154), (-7.935, -9.186), (-7.647, -8.282),
        (-6.845, -6.859), (-6.290, -5.704), (-5.820, -4.350), (-5.238, -3.544),
        (-4.550, -2.854), (-3.885, -1.912), (-2.969, -0.935), (-2.178, 0.044),
        (-1.500, 1.038), (-0.917, 1.947), (-0.038, 2.452), (0.821, 3.152),
        (1.310, 3.643), (2.012, 4.033), (2.687, 4.323), (3.229, 4.626),
        (4.044, 4.865), (4.411, 5.366), (4.710, 5.545), (5.234, 5.734),
        (5.750, 6.076), (6.175, 6.388), (6.949, 6.812), (7.529, 7.061),
        (8.040, 7.545), (8.880, 7.770), (9.738, 8.182), (10.477, 9.049),
        (10.885, 10.394),
    ),
    "web": (  # 312 pairs
        (-10.604, -11.485), (-9.688, -11.345), (-7.484, -9.149), (-6.075, -6.421),
        (-5.044, -2.676), (-4.572, -1.849), (-4.086, -0.102), (-2.448, 0.885),
        (-1.181, 1.793), (-0.720, 2.379), (-0.200, 2.911), (0.156, 3.418),
        (1.187, 4.288), (1.636, 4.638), (2.163, 4.881), (2.417, 5.125),
        (3.004, 5.536), (3.410, 5.756), (3.742, 5.962), (4.259, 6.138),
        (4.649, 6.341), (5.070, 6.524), (5.590, 6.647), (5.883, 6.826),
        (6.275, 6.925), (6.829, 7.161), (7.317, 7.446), (7.702, 7.606),
        (8.483, 7.844), (8.949, 8.210), (9.514, 8.473), (9.780, 8.819),
        (10.080, 8.945), (10.278, 9.102), (10.435, 9.287), (10.562, 9.550),
        (10.656, 9.791), (10.775, 9.911), (10.822, 10.167), (10.883, 10.564),
        (10.920, 11.223),
    ),
    "trusted_finance": (  # 73 pairs
        (-10.598, -11.367), (-10.513, -11.263), (-10.450, -11.197), (-10.204, -11.073),
        (-9.794, -11.018), (-8.899, -10.947), (-8.577, -10.783), (-8.021, -10.689),
        (-7.501, -10.132), (-7.068, -9.746), (-6.702, -9.005), (-6.473, -7.844),
        (-5.930, -6.886), (-5.300, -5.115), (-4.894, -3.704), (-4.157, -1.233),
        (-3.041, -1.004), (-2.435, -0.300), (-2.020, 0.947), (-1.882, 1.733),
        (-1.538, 1.817), (-0.821, 1.904), (-0.120, 1.950), (0.358, 2.535),
        (0.767, 3.931), (1.296, 4.726), (1.344, 4.904), (2.841, 5.446),
        (3.805, 6.128), (5.773, 6.240), (6.510, 6.494), (7.130, 7.281),
        (7.450, 7.513), (8.728, 7.715), (9.679, 7.777), (9.782, 8.088),
        (10.232, 8.405), (10.494, 8.492), (10.647, 8.951), (10.848, 9.203),
        (10.903, 9.440),
    ),
    "library": (  # 1400 pairs
        (-10.586, -11.523), (-10.425, -11.476), (-10.232, -11.454), (-10.053, -11.440),
        (-9.944, -11.422), (-9.752, -11.406), (-9.594, -11.386), (-9.455, -11.371),
        (-9.315, -11.357), (-9.123, -11.343), (-8.968, -11.329), (-8.795, -11.316),
        (-8.619, -11.299), (-8.478, -11.286), (-8.344, -11.278), (-8.169, -11.264),
        (-8.002, -11.245), (-7.859, -11.230), (-7.678, -11.208), (-7.498, -11.181),
        (-7.336, -11.148), (-7.155, -11.100), (-6.976, -11.023), (-6.803, -10.906),
        (-6.649, -10.753), (-6.479, -10.575), (-6.245, -10.410), (-6.005, -10.184),
        (-5.746, -9.698), (-5.437, -8.957), (-5.208, -8.267), (-4.865, -7.647),
        (-4.522, -6.646), (-4.241, -5.391), (-3.700, -3.793), (-3.129, -2.406),
        (-2.237, -0.616), (-1.028, 1.385), (0.815, 3.161), (3.485, 5.396),
        (10.646, 8.874),
    ),
    "memory": (  # 748 pairs
        (-10.554, -11.508), (-10.316, -11.466), (-10.066, -11.449), (-9.902, -11.435),
        (-9.776, -11.424), (-9.642, -11.416), (-9.506, -11.408), (-9.417, -11.399),
        (-9.320, -11.391), (-9.191, -11.383), (-9.073, -11.377), (-8.948, -11.372),
        (-8.863, -11.365), (-8.756, -11.357), (-8.668, -11.349), (-8.524, -11.343),
        (-8.392, -11.336), (-8.278, -11.330), (-8.145, -11.322), (-8.059, -11.314),
        (-7.884, -11.308), (-7.799, -11.300), (-7.640, -11.294), (-7.489, -11.282),
        (-7.285, -11.275), (-7.086, -11.261), (-6.949, -11.249), (-6.834, -11.236),
        (-6.677, -11.219), (-6.528, -11.204), (-6.413, -11.186), (-6.259, -11.163),
        (-6.124, -11.129), (-5.958, -11.078), (-5.801, -11.034), (-5.617, -10.945),
        (-5.369, -10.854), (-5.009, -10.543), (-4.424, -9.781), (-2.991, -6.941),
        (8.701, 9.173),
    ),
}

_XS = {p: tuple(x for x, _y in knots) for p, knots in _KNOTS.items()}
_YS = {p: tuple(y for _x, y in knots) for p, knots in _KNOTS.items()}


def calibrate_multilingual_score(score: float, path: str = CALIBRATION_SCIENTIFIC) -> float:
    """Map a multilingual cross-encoder score onto MiniLM-L-6's scale for ``path``.

    An unknown path uses the scientific map.
    """
    key = path if path in _KNOTS else CALIBRATION_SCIENTIFIC
    xs, ys = _XS[key], _YS[key]
    v = float(score)
    if v <= xs[0]:
        return ys[0] + (v - xs[0])
    if v >= xs[-1]:
        return ys[-1] + (v - xs[-1])
    i = bisect.bisect_right(xs, v)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (v - x0) / (x1 - x0)


__all__ = [
    "CALIBRATIONS",
    "CALIBRATION_LIBRARY",
    "CALIBRATION_MEMORY",
    "CALIBRATION_SCIENTIFIC",
    "CALIBRATION_TRUSTED_FINANCE",
    "CALIBRATION_WEB",
    "calibrate_multilingual_score",
]
