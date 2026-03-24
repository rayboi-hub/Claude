"""
ORACLE — Calibration analysis and correction.

Analyses whether p_set is systematically over/under-confident,
and computes a Platt scaling correction.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize_scalar, minimize

from data_loader import load_all, parse_score
from player_profiles import player_features
from predictor import predict_match
from engines import ENGINE_WEIGHTS


def collect_calibration_data(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
    min_matches: int = 10,
) -> pd.DataFrame:
    """Collect (p_set, actual_fav_win) pairs for calibration analysis."""
    start_dt = pd.Timestamp(start_date)
    end_dt   = pd.Timestamp(end_date)
    test = df[(df["tourney_date"] >= start_dt) & (df["tourney_date"] <= end_dt)]

    rows = []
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

        if feat_w["latent"] >= feat_l["latent"]:
            feat_A, feat_B = feat_w, feat_l
            fav_is_winner = True
        else:
            feat_A, feat_B = feat_l, feat_w
            fav_is_winner = False

        pred = predict_match(feat_A, feat_B, best_of=best_of, surface=surface)
        actual_score = parse_score(str(row.get("score", "")))
        if actual_score is None:
            continue

        actual_w_sets, actual_l_sets = actual_score
        if fav_is_winner:
            actual_key = f"{actual_w_sets}-{actual_l_sets}"
        else:
            actual_key = f"{actual_l_sets}-{actual_w_sets}"

        # Did the fav win the match overall?
        fav_won = fav_is_winner

        rows.append({
            "p_set": pred["p_set_A_wins"],
            "fav_won": float(fav_won),
            "actual_score": actual_key,
            "best_of": best_of,
            "surface": surface,
        })

    return pd.DataFrame(rows)


def analyse_calibration(cal_df: pd.DataFrame, n_bins: int = 10):
    """Print calibration table and compute ECE."""
    print("\n  CALIBRATION ANALYSIS:")
    print(f"  {'Pred p_set':>12}  {'Actual WR':>10}  {'n':>5}  {'Δ (over-conf)':>14}")
    print(f"  {'─'*12}  {'─'*10}  {'─'*5}  {'─'*14}")

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    cal_df["bin"] = pd.cut(cal_df["p_set"], bins=bins)
    ece = 0.0
    n_total = len(cal_df)

    for b in cal_df["bin"].cat.categories:
        sub = cal_df[cal_df["bin"] == b]
        if len(sub) == 0:
            continue
        avg_pred = sub["p_set"].mean()
        actual_wr = sub["fav_won"].mean()
        delta = avg_pred - actual_wr
        bar_len = int(abs(delta) * 30)
        sign = "▲" if delta > 0 else "▼"
        bar = sign * bar_len
        print(f"  {avg_pred:>12.3f}  {actual_wr:>10.3f}  {len(sub):>5}  {delta:>+14.3f}  {bar}")
        ece += abs(delta) * len(sub) / n_total

    print(f"\n  Expected Calibration Error (ECE): {ece:.4f}")
    return ece


def fit_platt_scaling(cal_df: pd.DataFrame) -> tuple[float, float]:
    """
    Fit Platt scaling: logit(p_corrected) = a * logit(p_raw) + b
    Returns (a, b) parameters.
    """
    from scipy.optimize import minimize

    p_raw = cal_df["p_set"].clip(1e-6, 1 - 1e-6).values
    y     = cal_df["fav_won"].values

    def neg_log_likelihood(params):
        a, b = params
        logit_p = np.log(p_raw / (1 - p_raw))
        p_cal = expit(a * logit_p + b)
        p_cal = np.clip(p_cal, 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(p_cal) + (1 - y) * np.log(1 - p_cal))

    result = minimize(neg_log_likelihood, [1.0, 0.0], method="Nelder-Mead")
    a, b = result.x
    print(f"\n  Platt scaling: a={a:.4f}, b={b:.4f}")
    print(f"  (a≈1, b≈0 means well-calibrated; a<1 means overconfident)")
    return a, b


def apply_calibration(p_raw: float, a: float, b: float) -> float:
    """Apply Platt scaling correction."""
    logit_p = np.log(p_raw / (1 - p_raw))
    return float(expit(a * logit_p + b))


if __name__ == "__main__":
    print("Loading data...")
    df = load_all()

    print("Collecting calibration data on 2021-2022 training set...")
    cal_train = collect_calibration_data(df, "2021-01-01", "2022-12-31")
    ece_before = analyse_calibration(cal_train)

    a, b = fit_platt_scaling(cal_train)

    # Apply correction and re-evaluate
    cal_train["p_set_corrected"] = cal_train["p_set"].apply(lambda p: apply_calibration(p, a, b))
    cal_train2 = cal_train.copy()
    cal_train2["p_set"] = cal_train2["p_set_corrected"]
    print("\nAfter Platt scaling (training set):")
    ece_after_train = analyse_calibration(cal_train2)

    print("\nCollecting calibration data on 2023-2024 validation set...")
    cal_val = collect_calibration_data(df, "2023-01-01", "2024-12-31")
    print("\nBefore correction (validation set):")
    ece_val_before = analyse_calibration(cal_val)

    cal_val["p_set_corrected"] = cal_val["p_set"].apply(lambda p: apply_calibration(p, a, b))
    cal_val2 = cal_val.copy()
    cal_val2["p_set"] = cal_val2["p_set_corrected"]
    print("\nAfter Platt scaling (validation set):")
    ece_val_after = analyse_calibration(cal_val2)

    print(f"\n  ECE summary:")
    print(f"    Train before: {ece_before:.4f}  after: {ece_after_train:.4f}")
    print(f"    Val   before: {ece_val_before:.4f}  after: {ece_val_after:.4f}")
    print(f"\n  Calibration params to use: a={a:.4f}, b={b:.4f}")
