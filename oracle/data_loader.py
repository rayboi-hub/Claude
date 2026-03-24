"""
ORACLE — Data loading and preprocessing from Jeff Sackmann ATP dataset.
"""
import os
import requests
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

YEARS = [2021, 2022, 2023, 2024]
BASE_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master"

NEEDED_COLS = [
    "tourney_id", "tourney_name", "surface", "draw_size", "tourney_level",
    "tourney_date", "match_num", "winner_id", "winner_name", "winner_rank",
    "loser_id", "loser_name", "loser_rank", "score", "best_of", "round",
    "minutes",
    # Serve stats — winner
    "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_SvGms",
    "w_bpSaved", "w_bpFaced",
    # Serve stats — loser
    "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_SvGms",
    "l_bpSaved", "l_bpFaced",
]


def download_data():
    for year in YEARS:
        path = DATA_DIR / f"atp_matches_{year}.csv"
        if path.exists():
            print(f"  {year}: cached")
            continue
        url = f"{BASE_URL}/atp_matches_{year}.csv"
        print(f"  {year}: downloading from {url}...")
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
        print(f"  {year}: saved ({len(r.content)//1024}KB)")


def load_raw() -> pd.DataFrame:
    frames = []
    for year in YEARS:
        path = DATA_DIR / f"atp_matches_{year}.csv"
        df = pd.read_csv(path, low_memory=False)
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    return raw


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Parse date
    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")

    # Drop retirements, walkovers, defaults
    mask_score = df["score"].notna()
    bad_patterns = ["W/O", "RET", "DEF", "ABN", "UNP"]
    for pat in bad_patterns:
        mask_score &= ~df["score"].astype(str).str.contains(pat, na=False)
    df = df[mask_score].copy()

    # Parse best_of
    df["best_of"] = pd.to_numeric(df["best_of"], errors="coerce").fillna(3).astype(int)

    # Parse minutes
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")

    # Numeric serve stats
    serve_cols = [
        "w_svpt","w_1stIn","w_1stWon","w_2ndWon","w_bpSaved","w_bpFaced",
        "l_svpt","l_1stIn","l_1stWon","l_2ndWon","l_bpSaved","l_bpFaced",
    ]
    for c in serve_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Ranks
    df["winner_rank"] = pd.to_numeric(df["winner_rank"], errors="coerce")
    df["loser_rank"]  = pd.to_numeric(df["loser_rank"],  errors="coerce")

    # Sort chronologically
    df = df.sort_values(["tourney_date", "match_num"], na_position="last").reset_index(drop=True)

    return df


def parse_score(score_str: str) -> tuple[int, int] | None:
    """
    Return (winner_sets, loser_sets) from a score string like '6-3 6-4' or '7-6(5) 3-6 6-2'.
    Returns None if unparseable.
    """
    if pd.isna(score_str) or not isinstance(score_str, str):
        return None
    parts = score_str.strip().split()
    w_sets = 0
    l_sets = 0
    for p in parts:
        # Remove tiebreak notation e.g. 7-6(5)
        p = p.split("(")[0]
        if "-" not in p:
            continue
        try:
            a, b = p.split("-")
            a, b = int(a), int(b)
        except ValueError:
            continue
        if a > b:
            w_sets += 1
        elif b > a:
            l_sets += 1
        # ties shouldn't happen in sets but skip
    if w_sets == 0 and l_sets == 0:
        return None
    return (w_sets, l_sets)


def load_all() -> pd.DataFrame:
    print("Loading ATP data...")
    download_data()
    raw = load_raw()
    df  = clean(raw)
    print(f"  Loaded {len(df):,} matches after cleaning")
    return df


if __name__ == "__main__":
    df = load_all()
    print(df[["tourney_date","winner_name","loser_name","score","surface"]].head(10))
