"""
ORACLE — Backtester.

Iterates chronologically, builds player profiles from prior data only,
generates predictions, records outcomes.
"""
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from typing import Optional

from data_loader import load_all, parse_score
from player_profiles import player_features
from predictor import predict_match


def run_backtest(
    df: pd.DataFrame,
    start_date: str = "2023-01-01",
    end_date: str   = "2024-12-31",
    min_matches: int = 10,
    verbose: bool    = False,
) -> tuple[pd.DataFrame, dict]:
    """
    Run backtest over matches from start_date to end_date.
    Returns (per_match_df, summary_dict).
    """
    start_dt = pd.Timestamp(start_date)
    end_dt   = pd.Timestamp(end_date)

    test_matches = df[
        (df["tourney_date"] >= start_dt) &
        (df["tourney_date"] <= end_dt)
    ].copy()

    print(f"Backtesting {len(test_matches):,} matches ({start_date} → {end_date})")

    records = []
    skipped = 0

    for i, (idx, row) in enumerate(test_matches.iterrows()):
        if i % 500 == 0 and i > 0:
            print(f"  [{i}/{len(test_matches)}] processed...", end="\r")

        match_date = pd.to_datetime(row["tourney_date"])
        winner_name = row["winner_name"]
        loser_name  = row["loser_name"]
        surface     = str(row.get("surface", "Hard"))
        best_of     = int(row.get("best_of", 3))
        round_      = str(row.get("round", ""))

        # Build features (strictly prior data)
        feat_w = player_features(df, winner_name, match_date, surface, min_matches)
        feat_l = player_features(df, loser_name,  match_date, surface, min_matches)

        if feat_w is None or feat_l is None:
            skipped += 1
            continue

        # Determine favourite (higher latent state = predicted stronger)
        if feat_w["latent"] >= feat_l["latent"]:
            feat_A, feat_B = feat_w, feat_l
            fav_is_winner = True
        else:
            feat_A, feat_B = feat_l, feat_w
            fav_is_winner = False

        pred = predict_match(feat_A, feat_B, best_of=best_of, surface=surface)

        # Actual score
        actual_score = parse_score(str(row.get("score", "")))
        if actual_score is None:
            skipped += 1
            continue

        actual_w_sets, actual_l_sets = actual_score

        # Map actual score to (fav_sets, dog_sets) if fav was winner
        if fav_is_winner:
            actual_fav = (actual_w_sets, actual_l_sets)
        else:
            actual_fav = (actual_l_sets, actual_w_sets)

        actual_key = f"{actual_fav[0]}-{actual_fav[1]}"

        # Was actual score in the PMF?
        pmf = pred["pmf"]
        pmf_str = {f"{k[0]}-{k[1]}": v for k, v in pmf.items()}

        # Top-1 accuracy: did we pick the right score?
        top1_correct = (pred["best_score"] == actual_key)

        # Top-2 coverage: was actual score in top-2?
        top2_scores = list(pmf_str.keys())[:2]
        top2_correct = actual_key in top2_scores

        # Probability assigned to actual score
        p_actual = pmf_str.get(actual_key, 1e-6)

        # Brier score: sum of (p - outcome)^2 over all outcomes
        brier = sum(
            (v - (1.0 if k == actual_key else 0.0))**2
            for k, v in pmf_str.items()
        )

        # Log score
        log_score = np.log(max(p_actual, 1e-6))

        # Rank gap
        w_rank = row.get("winner_rank", np.nan)
        l_rank = row.get("loser_rank",  np.nan)
        if pd.notna(w_rank) and pd.notna(l_rank):
            rank_gap = abs(float(w_rank) - float(l_rank))
        else:
            rank_gap = np.nan

        # Fav/dog rank
        fav_rank = row.get("winner_rank" if fav_is_winner else "loser_rank", np.nan)
        dog_rank = row.get("loser_rank"  if fav_is_winner else "winner_rank", np.nan)

        # Naive baseline: always pick straight sets (2-0 or 3-0)
        naive_pick = f"{'3' if best_of==5 else '2'}-0"
        naive_correct = (naive_pick == actual_key)

        records.append({
            "match_date":     match_date,
            "surface":        surface,
            "round":          round_,
            "best_of":        best_of,
            "winner":         winner_name,
            "loser":          loser_name,
            "fav":            feat_A["name"],
            "dog":            feat_B["name"],
            "fav_is_winner":  fav_is_winner,
            "actual_score":   actual_key,
            "pred_score":     pred["best_score"],
            "p_set_A":        pred["p_set_A_wins"],
            "p_actual":       p_actual,
            "top1_correct":   top1_correct,
            "top2_correct":   top2_correct,
            "naive_correct":  naive_correct,
            "brier":          brier,
            "log_score":      log_score,
            "engine_driver":  pred["engine_driver"],
            "rank_gap":       rank_gap,
            "fav_rank":       fav_rank,
            "dog_rank":       dog_rank,
            "latent_A":       feat_A["latent"],
            "latent_B":       feat_B["latent"],
            "conf":           pred["confidence"],
        })

        if verbose:
            print(f"\n{feat_A['name']} vs {feat_B['name']} [{surface}, BO{best_of}, {round_}]")
            print(f"  Actual: {actual_key}  Pred: {pred['best_score']}  ({'✓' if top1_correct else '✗'})")
            print(f"  p_set={pred['p_set_A_wins']:.3f}  p_actual={p_actual:.4f}")

    result_df = pd.DataFrame(records)
    print(f"\n  Done. Evaluated {len(result_df):,} matches, skipped {skipped:,}")

    summary = compute_summary(result_df)
    return result_df, summary


def compute_summary(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {}

    n = len(df)
    top1 = df["top1_correct"].mean()
    top2 = df["top2_correct"].mean()
    brier = df["brier"].mean()
    log_s = df["log_score"].mean()
    naive = df["naive_correct"].mean()

    # By surface
    surface_stats = {}
    for surf in df["surface"].unique():
        s = df[df["surface"] == surf]
        surface_stats[surf] = {
            "n": len(s),
            "top1": s["top1_correct"].mean(),
            "top2": s["top2_correct"].mean(),
            "brier": s["brier"].mean(),
            "naive_top1": s["naive_correct"].mean(),
        }

    # By round
    round_stats = {}
    for r in df["round"].unique():
        s = df[df["round"] == r]
        round_stats[r] = {
            "n": len(s),
            "top1": s["top1_correct"].mean(),
        }

    # By rank gap bucket
    df2 = df.copy()
    df2["rank_gap_bucket"] = pd.cut(
        df2["rank_gap"].fillna(999),
        bins=[0, 25, 75, 150, 999],
        labels=["0-25", "25-75", "75-150", "150+"],
    )
    rank_stats = {}
    for rb in df2["rank_gap_bucket"].cat.categories:
        s = df2[df2["rank_gap_bucket"] == rb]
        if len(s) > 0:
            rank_stats[str(rb)] = {
                "n": len(s),
                "top1": s["top1_correct"].mean(),
                "top2": s["top2_correct"].mean(),
            }

    # Score distribution
    score_dist = df["actual_score"].value_counts(normalize=True).to_dict()

    return {
        "n_matches": n,
        "top1_accuracy": top1,
        "top2_coverage": top2,
        "brier_score": brier,
        "log_score": log_s,
        "naive_top1": naive,
        "edge_vs_naive": top1 - naive,
        "surface_stats": surface_stats,
        "round_stats": round_stats,
        "rank_gap_stats": rank_stats,
        "score_distribution": score_dist,
    }


def print_report(summary: dict):
    print("\n" + "="*60)
    print("  ORACLE BACKTEST REPORT")
    print("="*60)
    print(f"  Matches evaluated : {summary['n_matches']:,}")
    print(f"  Top-1 accuracy    : {summary['top1_accuracy']:.4f} ({summary['top1_accuracy']*100:.1f}%)")
    print(f"  Top-2 coverage    : {summary['top2_coverage']:.4f} ({summary['top2_coverage']*100:.1f}%)")
    print(f"  Brier score       : {summary['brier_score']:.4f}  (lower=better)")
    print(f"  Log score         : {summary['log_score']:.4f}  (higher=better)")
    print(f"  Naive baseline    : {summary['naive_top1']:.4f} ({summary['naive_top1']*100:.1f}%)  [always pick straight sets]")
    print(f"  Edge vs naive     : {summary['edge_vs_naive']:+.4f} ({summary['edge_vs_naive']*100:+.1f}pp)")
    print()

    print("  BY SURFACE:")
    for surf, s in summary.get("surface_stats", {}).items():
        print(f"    {surf:<10} n={s['n']:>4}  top1={s['top1']:.3f}  top2={s['top2']:.3f}  naive={s['naive_top1']:.3f}")
    print()

    print("  BY ROUND:")
    for r, s in sorted(summary.get("round_stats", {}).items(), key=lambda x: -x[1]['n']):
        print(f"    {r:<10} n={s['n']:>4}  top1={s['top1']:.3f}")
    print()

    print("  BY RANK GAP:")
    for bucket, s in summary.get("rank_gap_stats", {}).items():
        print(f"    Gap {bucket:<8} n={s['n']:>4}  top1={s['top1']:.3f}  top2={s['top2']:.3f}")
    print()

    print("  ACTUAL SCORE DISTRIBUTION:")
    for score, freq in sorted(summary.get("score_distribution", {}).items(), key=lambda x: -x[1]):
        bar = "█" * int(freq * 30)
        print(f"    {score}  {freq:.3f}  {bar}")
    print("="*60)


if __name__ == "__main__":
    df = load_all()

    print("\n--- TRAINING PHASE: 2021-2022 (for weight tuning) ---")
    train_df, train_summary = run_backtest(df, "2021-01-01", "2022-12-31")
    print_report(train_summary)

    print("\n--- VALIDATION PHASE: 2023-2024 (out-of-sample) ---")
    val_df, val_summary = run_backtest(df, "2023-01-01", "2024-12-31")
    print_report(val_summary)

    # Save per-match CSV
    output_path = Path(__file__).parent / "backtest_results.csv"
    val_df.to_csv(output_path, index=False)
    print(f"\nPer-match CSV saved to: {output_path}")
