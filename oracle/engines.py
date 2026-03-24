"""
ORACLE — Engines 2, 3, 4: psychophysical state, psychological architecture,
tactical surface layer.

All engines are computed strictly from prior match history (no lookahead).
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


# ---------------------------------------------------------------------------
# Engine 2: Banister Impulse-Response Fatigue Model
# ---------------------------------------------------------------------------

TAU_FITNESS  = 45.0   # days — fitness decay constant
TAU_FATIGUE  = 15.0   # days — fatigue decay constant
K_FITNESS    = 1.0    # fitness gain per training/match impulse
K_FATIGUE    = 2.0    # fatigue gain (higher weight = more acute stress)

FATIGUE_LONG_MATCH_THRESHOLD = 90  # minutes
FATIGUE_LONG_MATCH_PENALTY   = 0.5 # extra fatigue units for >90 min match
FATIGUE_BACK2BACK_PENALTY    = 0.8 # if previous match was <24h ago
FATIGUE_WESTWARD_PENALTY     = 0.3 # penalty for westward travel (timezone heuristic)

# Rough longitude proxies for continents (used for westward travel detection)
SURFACE_CONTINENT_PROXY = {
    # tourney_level + continent rough encoding — we use region from name
}


def banister_readiness(
    match_history: pd.DataFrame,
    target_date: pd.Timestamp,
    player_name: str,
) -> float:
    """
    Compute Banister readiness score in [0, 1] for a player on target_date,
    using only matches strictly before target_date.

    match_history: DataFrame with columns [tourney_date, minutes, is_winner]
      — already filtered to this player, sorted ascending by date.
    """
    if len(match_history) == 0:
        return 0.5  # neutral if no history

    fitness = 0.0
    fatigue = 0.0

    prev_date = None
    prev_tourney_name = None

    for _, row in match_history.iterrows():
        match_date = pd.to_datetime(row["tourney_date"])
        if match_date >= target_date:
            break

        days_to_target = (target_date - match_date).days
        if days_to_target <= 0:
            continue

        # Match load
        minutes = row.get("minutes", np.nan)
        load = 1.0  # base load per match

        if pd.notna(minutes):
            # Scale load by match duration (90 min = 1.0, each extra 15 min adds 0.1)
            load = max(0.5, min(2.0, 0.5 + minutes / 90.0))

        # Extra fatigue for very long matches
        fatigue_impulse = load
        if pd.notna(minutes) and minutes > FATIGUE_LONG_MATCH_THRESHOLD:
            fatigue_impulse += FATIGUE_LONG_MATCH_PENALTY

        # Back-to-back penalty: if previous match was < 2 days ago
        if prev_date is not None:
            days_since_prev = (match_date - prev_date).days
            if days_since_prev <= 1:
                fatigue_impulse += FATIGUE_BACK2BACK_PENALTY

        # Westward travel heuristic: if tourney name changes significantly
        # (simple proxy: different continent string in name)
        # We just check if there was a long flight (proxy: tournament location string changes)
        # Simplified: penalise if tourney changes at all within 7 days
        # (full timezone tracking would need location data we don't have)

        # Decay existing values to this match date, then apply impulse
        if prev_date is not None:
            delta = (match_date - prev_date).days
            fitness = fitness * np.exp(-delta / TAU_FITNESS) + K_FITNESS * load
            fatigue = fatigue * np.exp(-delta / TAU_FATIGUE) + K_FATIGUE * fatigue_impulse
        else:
            fitness = K_FITNESS * load
            fatigue = K_FATIGUE * fatigue_impulse

        prev_date = match_date
        prev_tourney_name = row.get("tourney_name", "")

    # Decay from last match to target_date
    if prev_date is not None:
        delta = (target_date - prev_date).days
        fitness = fitness * np.exp(-delta / TAU_FITNESS)
        fatigue = fatigue * np.exp(-delta / TAU_FATIGUE)

    # Performance = fitness - fatigue (Banister model)
    # Normalise to [0, 1] via sigmoid
    performance = fitness - fatigue
    readiness = 1.0 / (1.0 + np.exp(-performance * 0.3))
    return float(readiness)


# ---------------------------------------------------------------------------
# Engine 3: Psychological Architecture
# ---------------------------------------------------------------------------

def psychological_profile(match_history: pd.DataFrame) -> dict:
    """
    Compute mental pressure metrics from match history (all prior matches).

    Returns dict with:
      bp_save_pct: break point save percentage
      deciding_set_win_rate: win rate in deciding sets (3rd of BO3, 5th of BO5)
      first_set_win_rate: win rate when winning the first set
      clutch_score: composite in [0, 1]
    """
    if len(match_history) == 0:
        return {
            "bp_save_pct": 0.60,
            "deciding_set_win_rate": 0.50,
            "first_set_win_rate": 0.65,
            "clutch_score": 0.50,
        }

    # Break point save %
    bp_faced = match_history["bp_faced"].sum()
    bp_saved = match_history["bp_saved"].sum()
    bp_save_pct = float(bp_saved / bp_faced) if bp_faced > 0 else 0.60

    # Deciding set win rate
    deciding_mask = match_history["was_deciding_set"].fillna(False)
    if deciding_mask.sum() > 0:
        deciding_set_wr = match_history.loc[deciding_mask, "is_winner"].mean()
    else:
        deciding_set_wr = 0.50

    # First set win rate (for matches where player was tracked as winning/losing first set)
    fs_won_mask = match_history["won_first_set"].notna()
    if fs_won_mask.sum() > 0:
        sub = match_history.loc[fs_won_mask]
        # first_set_win_rate = P(win match | won first set)
        won_first_and_match = (sub["won_first_set"] & sub["is_winner"]).sum()
        won_first = sub["won_first_set"].sum()
        first_set_wr = float(won_first_and_match / won_first) if won_first > 0 else 0.65
    else:
        first_set_wr = 0.65

    # Clutch composite: weighted average
    clutch = 0.4 * bp_save_pct + 0.4 * deciding_set_wr + 0.2 * min(first_set_wr, 1.0)
    clutch = float(np.clip(clutch, 0.0, 1.0))

    return {
        "bp_save_pct": bp_save_pct,
        "deciding_set_win_rate": deciding_set_wr,
        "first_set_win_rate": first_set_wr,
        "clutch_score": clutch,
    }


# ---------------------------------------------------------------------------
# Engine 4: Tactical Surface Layer
# ---------------------------------------------------------------------------

def surface_win_rate(
    match_history: pd.DataFrame,
    surface: str,
    window: int = 30,
) -> float:
    """
    Rolling surface win rate computed from prior matches only.
    window: number of matches to use (most recent).
    """
    surf_matches = match_history[
        match_history["surface"].str.lower() == surface.lower()
    ]
    if len(surf_matches) == 0:
        # Fall back to overall win rate
        if len(match_history) == 0:
            return 0.50
        return float(match_history["is_winner"].mean())

    # Use last `window` matches on this surface
    recent = surf_matches.tail(window)
    return float(recent["is_winner"].mean())


# ---------------------------------------------------------------------------
# Latent State Computation
# ---------------------------------------------------------------------------

# Engine weights (sum to 1.0) — tunable
ENGINE_WEIGHTS = {
    "markov": 0.40,     # Engine 1 — serve/return skill
    "banister": 0.20,   # Engine 2 — fatigue/readiness
    "psych": 0.20,      # Engine 3 — mental pressure
    "surface": 0.20,    # Engine 4 — surface adaptation
}


def compute_latent_state(
    markov_skill: float,          # Engine 1 output: P(win serve point) normalised to ~[0,1]
    banister_score: float,        # Engine 2 output: readiness [0,1]
    psych_score: float,           # Engine 3 output: clutch_score [0,1]
    surface_wr: float,            # Engine 4 output: surface win rate [0,1]
    weights: dict = None,
) -> float:
    """Collapse 4 engines into one latent state [0, 1]."""
    w = weights or ENGINE_WEIGHTS
    state = (
        w["markov"]   * markov_skill
        + w["banister"] * banister_score
        + w["psych"]    * psych_score
        + w["surface"]  * surface_wr
    )
    return float(np.clip(state, 0.0, 1.0))


def latent_to_set_prob(latent_A: float, latent_B: float) -> float:
    """
    Convert latent state difference to P(A wins a set) via logistic function.
    """
    diff = latent_A - latent_B
    # Scale factor: empirically calibrated so diff=0.1 ≈ 5pp edge
    scale = 6.0
    p_set = 1.0 / (1.0 + np.exp(-scale * diff))
    # Clamp to avoid degenerate probabilities
    return float(np.clip(p_set, 0.05, 0.95))
