"""
ORACLE — Player profile builder.

For a given player and match date, builds their complete feature vector
from strictly prior matches only (no lookahead).
"""
import numpy as np
import pandas as pd
from typing import Optional

from engines import (
    banister_readiness,
    psychological_profile,
    surface_win_rate,
    compute_latent_state,
    latent_to_set_prob,
)
from markov import (
    compute_serve_return_probs,
    p_win_set,
    score_pmf_bo3,
    score_pmf_bo5,
)


def build_player_history(df: pd.DataFrame, player_name: str, before_date: pd.Timestamp) -> pd.DataFrame:
    """
    Build a per-player match history dataframe from prior matches only.
    Includes both wins and losses.
    Returns DataFrame with engineered columns.
    """
    # Matches as winner
    w_mask = (df["winner_name"] == player_name) & (df["tourney_date"] < before_date)
    # Matches as loser
    l_mask = (df["loser_name"] == player_name) & (df["tourney_date"] < before_date)

    rows = []

    for _, row in df[w_mask].iterrows():
        # Determine if this was a deciding set
        score = str(row.get("score", ""))
        best_of = int(row.get("best_of", 3))
        sets_played = count_sets_played(score)
        was_deciding = (best_of == 3 and sets_played == 3) or (best_of == 5 and sets_played == 5)

        # Won first set?
        won_first = score_first_set_winner(score)  # True = first set went to winner

        rows.append({
            "tourney_date": row["tourney_date"],
            "tourney_name": row.get("tourney_name", ""),
            "surface": row.get("surface", "Hard"),
            "round": row.get("round", ""),
            "best_of": best_of,
            "is_winner": True,
            "minutes": row.get("minutes", np.nan),
            # Serve stats (as server = winner side)
            "svpt": row.get("w_svpt", np.nan),
            "first_in": row.get("w_1stIn", np.nan),
            "first_won": row.get("w_1stWon", np.nan),
            "second_won": row.get("w_2ndWon", np.nan),
            "bp_saved": row.get("w_bpSaved", np.nan),
            "bp_faced": row.get("w_bpFaced", np.nan),
            # Return stats (opponent's serve stats)
            "opp_svpt": row.get("l_svpt", np.nan),
            "opp_first_in": row.get("l_1stIn", np.nan),
            "opp_first_won": row.get("l_1stWon", np.nan),
            "opp_second_won": row.get("l_2ndWon", np.nan),
            "was_deciding_set": was_deciding,
            "won_first_set": won_first,
            "rank": row.get("winner_rank", np.nan),
            "opp_rank": row.get("loser_rank", np.nan),
        })

    for _, row in df[l_mask].iterrows():
        score = str(row.get("score", ""))
        best_of = int(row.get("best_of", 3))
        sets_played = count_sets_played(score)
        was_deciding = (best_of == 3 and sets_played == 3) or (best_of == 5 and sets_played == 5)
        won_first = not score_first_set_winner(score)  # loser perspective

        rows.append({
            "tourney_date": row["tourney_date"],
            "tourney_name": row.get("tourney_name", ""),
            "surface": row.get("surface", "Hard"),
            "round": row.get("round", ""),
            "best_of": best_of,
            "is_winner": False,
            "minutes": row.get("minutes", np.nan),
            # Serve stats (player is loser side)
            "svpt": row.get("l_svpt", np.nan),
            "first_in": row.get("l_1stIn", np.nan),
            "first_won": row.get("l_1stWon", np.nan),
            "second_won": row.get("l_2ndWon", np.nan),
            "bp_saved": row.get("l_bpSaved", np.nan),
            "bp_faced": row.get("l_bpFaced", np.nan),
            # Return stats (opponent = winner)
            "opp_svpt": row.get("w_svpt", np.nan),
            "opp_first_in": row.get("w_1stIn", np.nan),
            "opp_first_won": row.get("w_1stWon", np.nan),
            "opp_second_won": row.get("w_2ndWon", np.nan),
            "was_deciding_set": was_deciding,
            "won_first_set": won_first,
            "rank": row.get("loser_rank", np.nan),
            "opp_rank": row.get("winner_rank", np.nan),
        })

    if not rows:
        return pd.DataFrame()

    hist = pd.DataFrame(rows)
    hist = hist.sort_values("tourney_date").reset_index(drop=True)
    return hist


def count_sets_played(score: str) -> int:
    """Count number of sets in a score string."""
    if pd.isna(score):
        return 0
    parts = score.strip().split()
    count = 0
    for p in parts:
        p = p.split("(")[0]
        if "-" in p:
            try:
                a, b = p.split("-")
                int(a); int(b)
                count += 1
            except:
                pass
    return count


def score_first_set_winner(score: str) -> Optional[bool]:
    """
    Returns True if the match winner won the first set,
    False if loser won first set, None if unknown.
    """
    if pd.isna(score):
        return None
    parts = score.strip().split()
    for p in parts:
        p = p.split("(")[0]
        if "-" in p:
            try:
                a, b = p.split("-")
                a, b = int(a), int(b)
                return a > b  # winner's games > loser's games in set 1
            except:
                pass
    return None


def compute_serve_stats(hist: pd.DataFrame, window: int = 20) -> tuple[float, float]:
    """
    Compute average serve-point-win and return-point-win probabilities
    from the last `window` matches that have serve data.
    Returns (p_serve, p_return).
    """
    sub = hist.dropna(subset=["svpt", "first_in", "first_won", "second_won"]).tail(window)

    if len(sub) == 0:
        return 0.62, 0.38  # ATP averages

    p_serves = []
    for _, row in sub.iterrows():
        svpt     = row["svpt"]
        first_in = row["first_in"]
        first_won= row["first_won"]
        second_svpt = max(0, svpt - first_in)
        second_won  = row["second_won"]
        if svpt > 0:
            p = compute_serve_return_probs(svpt, first_in, first_won, second_svpt, second_won)
            p_serves.append(p)

    # Return point win: opponent's serve stats
    sub2 = hist.dropna(subset=["opp_svpt","opp_first_in","opp_first_won","opp_second_won"]).tail(window)
    p_returns = []
    for _, row in sub2.iterrows():
        svpt      = row["opp_svpt"]
        first_in  = row["opp_first_in"]
        first_won = row["opp_first_won"]
        second_svpt = max(0, svpt - first_in)
        second_won  = row["opp_second_won"]
        if svpt > 0:
            p_opp_serve = compute_serve_return_probs(svpt, first_in, first_won, second_svpt, second_won)
            # Player's return win rate = 1 - opp serve win rate
            p_returns.append(1 - p_opp_serve)

    p_serve  = float(np.mean(p_serves))  if p_serves  else 0.62
    p_return = float(np.mean(p_returns)) if p_returns else 0.38

    # Clamp to realistic range
    p_serve  = float(np.clip(p_serve,  0.50, 0.80))
    p_return = float(np.clip(p_return, 0.20, 0.55))

    return p_serve, p_return


def player_features(
    df: pd.DataFrame,
    player_name: str,
    target_date: pd.Timestamp,
    surface: str,
    min_matches: int = 10,
) -> Optional[dict]:
    """
    Compute full feature vector for a player before target_date.
    Returns None if player has < min_matches.
    """
    hist = build_player_history(df, player_name, target_date)

    if len(hist) < min_matches:
        return None

    # Engine 1: Markov serve/return probabilities
    p_serve, p_return = compute_serve_stats(hist)

    # Normalise serve skill to [0,1] (0.5=avg, 0.8=elite)
    markov_skill = (p_serve - 0.50) / (0.80 - 0.50)
    markov_skill = float(np.clip(markov_skill, 0.0, 1.0))

    # Engine 2: Banister readiness
    readiness = banister_readiness(hist, target_date, player_name)

    # Engine 3: Psychological profile
    psych = psychological_profile(hist)

    # Engine 4: Surface win rate
    surf_wr = surface_win_rate(hist, surface)

    # Collapse to latent state
    latent = compute_latent_state(
        markov_skill=markov_skill,
        banister_score=readiness,
        psych_score=psych["clutch_score"],
        surface_wr=surf_wr,
    )

    return {
        "name": player_name,
        "n_matches": len(hist),
        "p_serve": p_serve,
        "p_return": p_return,
        "markov_skill": markov_skill,
        "readiness": readiness,
        "bp_save_pct": psych["bp_save_pct"],
        "deciding_set_wr": psych["deciding_set_win_rate"],
        "first_set_wr": psych["first_set_win_rate"],
        "clutch_score": psych["clutch_score"],
        "surface_wr": surf_wr,
        "latent": latent,
    }
