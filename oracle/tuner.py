"""
ORACLE — Weight tuner.

Grid-search engine weights to maximise top-1 accuracy on training set (2021-2022),
then validate on 2023-2024.
"""
import numpy as np
import pandas as pd
import itertools
from typing import Optional

from data_loader import load_all, parse_score
from player_profiles import player_features
from predictor import predict_match
from engines import compute_latent_state, latent_to_set_prob, ENGINE_WEIGHTS
import engines


def evaluate_weights(
    df: pd.DataFrame,
    weights: dict,
    start_date: str,
    end_date: str,
    min_matches: int = 10,
    sample_frac: float = 1.0,
) -> float:
    """Evaluate a weight configuration. Returns top-1 accuracy."""
    start_dt = pd.Timestamp(start_date)
    end_dt   = pd.Timestamp(end_date)

    test = df[(df["tourney_date"] >= start_dt) & (df["tourney_date"] <= end_dt)].copy()
    if sample_frac < 1.0:
        test = test.sample(frac=sample_frac, random_state=42)

    correct = 0
    total   = 0

    for _, row in test.iterrows():
        match_date  = pd.to_datetime(row["tourney_date"])
        winner_name = row["winner_name"]
        loser_name  = row["loser_name"]
        surface     = str(row.get("surface", "Hard"))
        best_of     = int(row.get("best_of", 3))

        feat_w = player_features(df, winner_name, match_date, surface, min_matches)
        feat_l = player_features(df, loser_name,  match_date, surface, min_matches)

        if feat_w is None or feat_l is None:
            continue

        # Recompute latent states with this weight config
        for feat in [feat_w, feat_l]:
            feat["latent"] = compute_latent_state(
                feat["markov_skill"],
                feat["readiness"],
                feat["clutch_score"],
                feat["surface_wr"],
                weights=weights,
            )

        if feat_w["latent"] >= feat_l["latent"]:
            feat_A, feat_B = feat_w, feat_l
        else:
            feat_A, feat_B = feat_l, feat_w

        pred = predict_match(feat_A, feat_B, best_of=best_of, surface=surface)

        actual_score = parse_score(str(row.get("score", "")))
        if actual_score is None:
            continue

        actual_w_sets, actual_l_sets = actual_score
        fav_is_winner = (feat_A["name"] == winner_name)

        if fav_is_winner:
            actual_key = f"{actual_w_sets}-{actual_l_sets}"
        else:
            actual_key = f"{actual_l_sets}-{actual_w_sets}"

        total += 1
        if pred["best_score"] == actual_key:
            correct += 1

    return correct / total if total > 0 else 0.0


def tune_weights(df: pd.DataFrame, n_grid: int = 4) -> dict:
    """
    Grid search over engine weights.
    n_grid: number of steps per dimension (total candidates = n_grid^3 approx).
    Returns best weight dict.
    """
    print("Tuning engine weights on 2021-2022 data (sampled 40%)...")

    # Grid: markov gets [0.3..0.6], rest shared
    # Constrain to sum=1
    best_acc = 0.0
    best_weights = dict(ENGINE_WEIGHTS)

    steps = np.linspace(0.1, 0.5, n_grid)

    configs = []
    for m in steps:
        for b in steps:
            for p in steps:
                s = 1.0 - m - b - p
                if s < 0.05 or s > 0.6:
                    continue
                configs.append({"markov": m, "banister": b, "psych": p, "surface": s})

    print(f"  Evaluating {len(configs)} weight configurations...")

    results = []
    for i, w in enumerate(configs):
        acc = evaluate_weights(
            df, w,
            start_date="2021-01-01",
            end_date="2022-12-31",
            sample_frac=0.4,  # fast evaluation
        )
        results.append((acc, w))
        if acc > best_acc:
            best_acc = acc
            best_weights = w
            print(f"  [{i+1}/{len(configs)}] New best: {acc:.4f}  {w}")

    results.sort(key=lambda x: -x[0])
    print(f"\nTop-5 weight configurations:")
    for acc, w in results[:5]:
        print(f"  acc={acc:.4f}  {w}")

    return best_weights


if __name__ == "__main__":
    df = load_all()
    best_w = tune_weights(df, n_grid=4)
    print("\nBest weights:", best_w)

    # Apply best weights and re-evaluate
    print("\nValidation on 2023-2024 with tuned weights:")
    acc = evaluate_weights(df, best_w, "2023-01-01", "2024-12-31")
    print(f"  Top-1 accuracy: {acc:.4f}")

    print("\nValidation on 2023-2024 with DEFAULT weights:")
    acc_default = evaluate_weights(df, ENGINE_WEIGHTS, "2023-01-01", "2024-12-31")
    print(f"  Top-1 accuracy: {acc_default:.4f}")
