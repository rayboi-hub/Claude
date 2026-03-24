"""
ORACLE — Match picker CLI.

Usage:
  python cli.py predict
  python cli.py parlay
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

from data_loader import load_all
from player_profiles import player_features
from predictor import predict_match, fmt_pmf


def find_player(df: pd.DataFrame, name_query: str) -> list[str]:
    """Fuzzy match player name."""
    query = name_query.lower().strip()
    all_players = set(df["winner_name"].tolist() + df["loser_name"].tolist())
    matches = [p for p in all_players if query in p.lower()]
    # Sort by match frequency
    freq = pd.concat([df["winner_name"], df["loser_name"]]).value_counts()
    matches.sort(key=lambda p: -freq.get(p, 0))
    return matches[:10]


def predict_interactive(df: pd.DataFrame):
    print("\n=== ORACLE: Match Predictor ===\n")

    # Player A
    while True:
        a_input = input("Player A (favourite) name: ").strip()
        candidates = find_player(df, a_input)
        if not candidates:
            print(f"  No players found matching '{a_input}'. Try again.")
            continue
        if len(candidates) == 1:
            player_a = candidates[0]
        else:
            print(f"  Found {len(candidates)} matches:")
            for i, p in enumerate(candidates[:8]):
                print(f"    [{i}] {p}")
            choice = input("  Select (0-7): ").strip()
            try:
                player_a = candidates[int(choice)]
            except:
                player_a = candidates[0]
        print(f"  → {player_a}")
        break

    # Player B
    while True:
        b_input = input("Player B (underdog) name: ").strip()
        candidates = find_player(df, b_input)
        if not candidates:
            print(f"  No players found matching '{b_input}'. Try again.")
            continue
        if len(candidates) == 1:
            player_b = candidates[0]
        else:
            print(f"  Found {len(candidates)} matches:")
            for i, p in enumerate(candidates[:8]):
                print(f"    [{i}] {p}")
            choice = input("  Select (0-7): ").strip()
            try:
                player_b = candidates[int(choice)]
            except:
                player_b = candidates[0]
        print(f"  → {player_b}")
        break

    # Surface
    surface_map = {"1": "Hard", "2": "Clay", "3": "Grass", "h": "Hard", "c": "Clay", "g": "Grass"}
    surface_in  = input("Surface [Hard/Clay/Grass] (default: Hard): ").strip() or "h"
    surface     = surface_map.get(surface_in.lower()[:1], surface_in.capitalize())
    if surface not in ["Hard", "Clay", "Grass"]:
        surface = "Hard"
    print(f"  → {surface}")

    # Best of
    bo_in  = input("Best of [3/5] (default: 3): ").strip() or "3"
    best_of = 5 if bo_in.strip() == "5" else 3
    print(f"  → Best of {best_of}")

    # Match date (for feature building)
    date_in = input("Match date [YYYY-MM-DD] (default: today): ").strip()
    if not date_in:
        from datetime import date
        match_date = pd.Timestamp(date.today())
    else:
        try:
            match_date = pd.Timestamp(date_in)
        except:
            from datetime import date
            match_date = pd.Timestamp(date.today())
    print(f"  → Date: {match_date.date()}")

    print("\nComputing player profiles...")

    feat_a = player_features(df, player_a, match_date, surface, min_matches=10)
    feat_b = player_features(df, player_b, match_date, surface, min_matches=10)

    if feat_a is None:
        print(f"  ⚠ Insufficient data for {player_a} (need 10+ matches before {match_date.date()})")
        return None
    if feat_b is None:
        print(f"  ⚠ Insufficient data for {player_b} (need 10+ matches before {match_date.date()})")
        return None

    pred = predict_match(feat_a, feat_b, best_of=best_of, surface=surface)

    # Print result
    print("\n" + "═"*55)
    print(f"  ORACLE PREDICTION")
    print(f"  {player_a} vs {player_b}")
    print(f"  [{surface}, Best of {best_of}]")
    print("═"*55)

    print(f"\n  PLAYER PROFILES:")
    print(f"  {'':25s}  {'A':>8}  {'B':>8}")
    print(f"  {'Matches in data':25s}  {feat_a['n_matches']:>8}  {feat_b['n_matches']:>8}")
    print(f"  {'Serve win %':25s}  {feat_a['p_serve']:.3f}    {feat_b['p_serve']:.3f}")
    print(f"  {'Return win %':25s}  {feat_a['p_return']:.3f}    {feat_b['p_return']:.3f}")
    print(f"  {'Readiness (Banister)':25s}  {feat_a['readiness']:.3f}    {feat_b['readiness']:.3f}")
    print(f"  {'Clutch score':25s}  {feat_a['clutch_score']:.3f}    {feat_b['clutch_score']:.3f}")
    print(f"  {'Surface win %':25s}  {feat_a['surface_wr']:.3f}    {feat_b['surface_wr']:.3f}")
    print(f"  {'LATENT STATE':25s}  {feat_a['latent']:.3f}    {feat_b['latent']:.3f}")

    print(f"\n  P(A wins a set)    : {pred['p_set_A_wins']:.4f}")
    print(f"    from Markov alone : {pred['p_set_markov']:.4f}")
    print(f"    from latent model : {pred['p_set_latent']:.4f}")

    print(f"\n  FULL SCORE PMF:")
    pmf = pred["pmf"]
    for k, v in sorted(pmf.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(v * 35)
        print(f"    {k[0]}-{k[1]}: {v:.4f}  {bar}")

    print(f"\n  ▶ BEST PICK       : {pred['best_score']}")
    print(f"  ▶ PROBABILITY     : {pred['best_prob']:.4f} ({pred['best_prob']*100:.1f}%)")
    print(f"  ▶ CONFIDENCE RATIO: {pred['confidence']:.2f}x vs next best")
    print(f"  ▶ DRIVEN BY       : {pred['engine_driver'].upper()} engine")
    print("═"*55)

    return pred


def parlay_builder(picks: list[dict]):
    """Build a parlay from a list of prediction dicts."""
    print("\n" + "═"*55)
    print("  ORACLE PARLAY BUILDER")
    print("═"*55)

    combined_prob = 1.0
    for i, p in enumerate(picks):
        print(f"\n  Pick {i+1}: {p['player_A']} beats {p['player_B']}  {p['best_score']}")
        print(f"          P={p['best_prob']:.4f}  ({p['best_prob']*100:.1f}%)")
        combined_prob *= p["best_prob"]

    # Approximate fair parlay odds (decimal)
    fair_decimal_odds = 1.0 / combined_prob if combined_prob > 0 else 0
    # Typical bookmaker margin (~10%)
    margin = 0.10
    approx_decimal_odds = fair_decimal_odds * (1 - margin)
    approx_fractional   = fair_decimal_odds - 1

    print(f"\n  {'─'*45}")
    print(f"  Combined model probability : {combined_prob:.6f} ({combined_prob*100:.3f}%)")
    print(f"  Fair decimal odds          : {fair_decimal_odds:.1f}x")
    print(f"  Approx offered odds (~10%  : {approx_decimal_odds:.1f}x")
    print(f"  margin baked in)")
    print()

    # Expected value
    # Assume we're offered the fair odds (conservative)
    # EV = p * (odds - 1) - (1-p) * 1  for £1 stake
    ev_per_unit = combined_prob * (fair_decimal_odds - 1) - (1 - combined_prob) * 1
    print(f"  Expected value @ fair odds : {ev_per_unit:+.4f} per unit staked")
    print(f"  (negative EV after margin) : {combined_prob * approx_decimal_odds - 1:+.4f} per unit")

    if combined_prob * approx_decimal_odds > 1.0:
        print(f"\n  ✓ POSITIVE EV PARLAY (after margin)")
    else:
        print(f"\n  ✗ Negative EV after margin (as expected for most parlays)")

    print("═"*55)


def parlay_interactive(df: pd.DataFrame):
    print("\n=== ORACLE: Parlay Builder ===")
    picks = []
    n_picks = int(input("How many matches in parlay? [4-5]: ").strip() or "4")

    for i in range(n_picks):
        print(f"\n--- Match {i+1} ---")
        pred = predict_interactive(df)
        if pred:
            picks.append(pred)

    if picks:
        parlay_builder(picks)


def main():
    print("Loading ORACLE data (this takes ~30s on first run)...")
    df = load_all()

    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
    else:
        mode = input("\nMode: [predict / parlay]: ").strip().lower()

    if mode == "parlay":
        parlay_interactive(df)
    else:
        pred = predict_interactive(df)
        if pred and input("\nAdd to parlay? [y/n]: ").strip().lower() == "y":
            picks = [pred]
            more = int(input("How many more picks to add? ").strip() or "0")
            for _ in range(more):
                p = predict_interactive(df)
                if p:
                    picks.append(p)
            if picks:
                parlay_builder(picks)


if __name__ == "__main__":
    main()
