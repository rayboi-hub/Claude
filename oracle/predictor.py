"""
ORACLE — Core predictor: given two player feature dicts, produce PMF and best pick.
"""
import numpy as np
from typing import Optional

from engines import latent_to_set_prob
from markov import (
    score_pmf_bo3,
    score_pmf_bo5,
    p_win_set,
)

# Platt scaling calibration params (fitted on 2021-2022 training data)
# Corrects systematic under-confidence at high p_set values
CALIB_A = 1.5971
CALIB_B = -0.1322


def _calibrate_p_set(p_raw: float) -> float:
    """Apply Platt scaling to correct set probability."""
    logit_p = np.log(p_raw / (1 - p_raw))
    return float(1.0 / (1.0 + np.exp(-(CALIB_A * logit_p + CALIB_B))))


def predict_match(
    feat_A: dict,
    feat_B: dict,
    best_of: int = 3,
    surface: str = "Hard",
) -> dict:
    """
    Given feature dicts for player A (favourite) and B (underdog),
    return full prediction dict.
    """
    latent_A = feat_A["latent"]
    latent_B = feat_B["latent"]

    # P(A wins a set) from latent state difference
    p_set_A = latent_to_set_prob(latent_A, latent_B)

    # Also compute Markov-derived set probability directly
    p_serve_A  = feat_A["p_serve"]
    p_return_A = feat_A["p_return"]
    p_serve_B  = feat_B["p_serve"]
    p_return_B = feat_B["p_return"]

    # When A serves against B: A's serve stats vs B's return ability
    # p_A_serve_point considers both players' quality
    # Adjust serve win probability by opponent's return quality
    # p_return_B = P(B wins point when B returns) => P(A loses serve point when A serves vs B)
    # Actually: p_return_B = P(B wins point on B's own serve) — that's wrong variable name
    # In our data: p_return = P(player wins point when RETURNING (opponent serving))
    # So if A's p_return = 0.40, A wins 40% of points when returning
    # If B's p_serve = 0.65, B wins 65% of points on their serve
    # When A serves: A's natural serve win rate p_serve_A
    #   adjusted by B's return ability: B wins (1 - p_serve_B_return_from_A)
    # Blend: use average of A's serve quality and (1 - B's return quality)
    # p_A_serve_actual = 0.5 * p_serve_A + 0.5 * (1 - p_return_B)
    # This accounts for both server skill and returner skill

    p_A_serve_vs_B = 0.5 * p_serve_A + 0.5 * (1.0 - p_return_B)
    p_A_return_vs_B = 0.5 * p_return_A + 0.5 * (1.0 - p_serve_B)

    # Clamp
    p_A_serve_vs_B  = float(np.clip(p_A_serve_vs_B,  0.35, 0.85))
    p_A_return_vs_B = float(np.clip(p_A_return_vs_B, 0.15, 0.65))

    p_set_markov = p_win_set(p_A_serve_vs_B, p_A_return_vs_B)

    # Blend latent-based and Markov-based set prob (weighted)
    # Markov is grounded in real stats; latent adds psychological/fatigue adjustments
    p_set_blended = 0.5 * p_set_A + 0.5 * p_set_markov
    p_set_blended = float(np.clip(p_set_blended, 0.05, 0.95))

    # Apply Platt scaling calibration (fitted on 2021-2022 training set)
    p_set_calibrated = _calibrate_p_set(p_set_blended)
    p_set_calibrated = float(np.clip(p_set_calibrated, 0.05, 0.95))

    # Generate PMF using calibrated set probability
    if best_of == 5:
        pmf = _adjust_pmf_by_set_prob(None, p_set_calibrated, best_of=5)
    else:
        pmf = _adjust_pmf_by_set_prob(None, p_set_calibrated, best_of=3)

    # Sort by probability descending
    sorted_pmf = dict(sorted(pmf.items(), key=lambda x: x[1], reverse=True))

    # Best pick = highest probability score
    best_score = max(pmf, key=pmf.get)
    best_prob  = pmf[best_score]

    # Confidence: ratio of best to second-best
    probs_sorted = sorted(pmf.values(), reverse=True)
    confidence = probs_sorted[0] / probs_sorted[1] if len(probs_sorted) > 1 and probs_sorted[1] > 0 else 1.0

    # Engine attribution: which engine drove the prediction
    driver = _engine_driver(feat_A, feat_B)

    return {
        "player_A": feat_A["name"],
        "player_B": feat_B["name"],
        "surface": surface,
        "best_of": best_of,
        "p_set_A_wins": p_set_calibrated,
        "p_set_raw": p_set_blended,
        "p_set_markov": p_set_markov,
        "p_set_latent": p_set_A,
        "pmf": sorted_pmf,
        "best_score": f"{best_score[0]}-{best_score[1]}",
        "best_prob": best_prob,
        "confidence": confidence,
        "engine_driver": driver,
        "latent_A": latent_A,
        "latent_B": latent_B,
        "p_A_serve_vs_B": p_A_serve_vs_B,
        "p_A_return_vs_B": p_A_return_vs_B,
    }


def _adjust_pmf_by_set_prob(pmf: dict, target_p_set: float, best_of: int) -> dict:
    """
    Rescale the PMF so that the marginal P(A wins a set) = target_p_set.
    We do this by recomputing PMF from the adjusted set probability directly.
    """
    from markov import score_pmf_bo3, score_pmf_bo5, p_win_set
    # Use target_p_set as direct set probability input for PMF computation
    # We need to back-solve for (p_serve, p_return) that gives this set prob,
    # OR we can directly compute the score PMF from set-level probability.
    # Simpler: compute PMF analytically from p_set (treating sets as iid Bernoulli):
    ps = target_p_set
    qs = 1.0 - ps

    if best_of == 3:
        return {
            (2, 0): ps**2,
            (2, 1): 2 * ps**2 * qs,
            (0, 2): qs**2,
            (1, 2): 2 * ps * qs**2,
        }
    else:
        from math import comb
        result = {}
        for aw in range(3):
            bw = 3
            n = aw + bw
            ways = comb(n - 1, aw)
            result[(aw, bw)] = ways * ps**aw * qs**bw
        for bw in range(3):
            aw = 3
            n = aw + bw
            ways = comb(n - 1, bw)
            result[(aw, bw)] = ways * ps**aw * qs**bw
        return result


def _engine_driver(feat_A: dict, feat_B: dict) -> str:
    """Identify which engine shows the largest differential."""
    diffs = {
        "markov":   abs(feat_A["markov_skill"] - feat_B["markov_skill"]),
        "banister": abs(feat_A["readiness"]    - feat_B["readiness"]),
        "psych":    abs(feat_A["clutch_score"] - feat_B["clutch_score"]),
        "surface":  abs(feat_A["surface_wr"]   - feat_B["surface_wr"]),
    }
    return max(diffs, key=diffs.get)


def fmt_pmf(pmf: dict) -> str:
    lines = []
    for (aw, bw), p in sorted(pmf.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(p * 40)
        lines.append(f"  {aw}-{bw}: {p:.4f}  {bar}")
    return "\n".join(lines)
