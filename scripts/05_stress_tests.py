import os
import numpy as np
import pandas as pd
from scipy import stats

INPUT_PATH = "data/processed/dreams_pilot_ready.csv"
OUTPUT_PATH = "data/processed/stress_tests_summary.csv"

def parse_and_sanitize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """ממיר תאריכים ומסנן חריגים בלתי אפשריים (כגון שנת 1900 שמקורה בקוד כותרת)"""
    df = df.copy()
    
    def to_dt(val):
        if pd.isna(val):
            return pd.NaT
        s = str(val).strip()
        if len(s) == 4 and s.isdigit():
            return pd.to_datetime(f"{s}-06-15", errors="coerce")
        return pd.to_datetime(s, errors="coerce")

    df["parsed_date"] = df["date_extracted"].apply(to_dt)
    
    # סינון שנות קצה לא סבירות (DreamBank מכיל רשומות מ-1940 עד 2025)
    invalid_mask = (df["parsed_date"].dt.year < 1940) | (df["parsed_date"].dt.year > 2025)
    n_invalid = invalid_mask.sum()
    if n_invalid > 0:
        print(f"[ניקוי תאריכים] זוהו ונוקו {n_invalid} רשומות עם שנת קצה חריגה (לפני 1940 או אחרי 2025).")
        df.loc[invalid_mask, "parsed_date"] = pd.NaT
        
    return df

def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray):
    """
    מחשב מתאם ספירמן חלקי (Partial Spearman Correlation) בין x ל-y
    תוך ניקוי ההשפעה של משתני בקרה (covariates) באמצעות רגרסיה על הדרגות (Ranks).
    """
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rcov = np.column_stack([stats.rankdata(covariates[:, i]) for i in range(covariates.shape[1])])
    
    # הוספת עמודת חותך (Intercept)
    design = np.column_stack([np.ones(len(rx)), rcov])
    
    # חישוב שאריות (Residuals) של rx ו-ry לאחר ניקוי המשתנים המתערבים
    res_x = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    res_y = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    
    return stats.pearsonr(res_x, res_y)

def compute_multiscale_lag1(df_sub: pd.DataFrame, freq: str):
    """דוגם מחדש (Resample) לחלונות זמן קבועים (שבועי 'W' או חודשי 'ME') ובודק Lag-1"""
    valid = df_sub.dropna(subset=["parsed_date"]).set_index("parsed_date").sort_index()
    if len(valid) < 20:
        return np.nan, np.nan, 0
        
    # ממוצע ציון הציר בכל חלון זמן; הסרת חלונות שבהם לא נרשמו חלומות כלל
    resampled = valid["z_axis_clean"].resample(freq).mean().dropna()
    n_bins = len(resampled)
    if n_bins < 15:
        return np.nan, np.nan, n_bins
        
    vals = resampled.values
    r, p = stats.pearsonr(vals[:-1], vals[1:])
    return r, p, n_bins

def run_stress_tests(name: str, df_sub: pd.DataFrame) -> dict:
    df_sub = df_sub.sort_values(["parsed_date", "clean_seq_index"], na_position="last").reset_index(drop=True)
    x = df_sub["z_axis_clean"].values
    words = df_sub["word_count"].values
    ttr = df_sub["lexical_diversity_ttr"].values
    n = len(x)

    # טווח שנים מתוקן
    valid_dates = df_sub["parsed_date"].dropna()
    if len(valid_dates) > 1:
        min_yr = valid_dates.min().year
        max_yr = valid_dates.max().year
        span_years = round((valid_dates.max() - valid_dates.min()).days / 365.25, 1)
    else:
        min_yr, max_yr, span_years = 0, 0, 0.0

    # מבחן 1: רב-סקאלות (שבועי וחודשי)
    w_r, w_p, w_bins = compute_multiscale_lag1(df_sub, "W")
    m_r, m_p, m_bins = compute_multiscale_lag1(df_sub, "ME")

    # מבחן 2: חסינות דעיכת המשרעת לניקוי אורך טקסט ועושר לקסיקלי
    win_size = max(30, min(100, n // 8))
    roll_std = pd.Series(x).rolling(window=win_size).std()
    roll_words = pd.Series(words).rolling(window=win_size).mean()
    roll_ttr = pd.Series(ttr).rolling(window=win_size).mean()
    
    valid_roll = pd.DataFrame({
        "t": np.arange(n),
        "std": roll_std,
        "words": roll_words,
        "ttr": roll_ttr
    }).dropna()

    raw_amp_rho, raw_amp_p = stats.spearmanr(valid_roll["t"], valid_roll["std"])
    covs = valid_roll[["words", "ttr"]].values
    part_amp_rho, part_amp_p = partial_spearman(valid_roll["t"].values, valid_roll["std"].values, covs)

    return {
        "series": name,
        "N": n,
        "years_range": f"{min_yr}-{max_yr}" if min_yr else "N/A",
        "clean_span_years": span_years,
        "weekly_bins": w_bins,
        "weekly_lag1_r": w_r,
        "weekly_lag1_p": w_p,
        "monthly_bins": m_bins,
        "monthly_lag1_r": m_r,
        "monthly_lag1_p": m_p,
        "raw_amp_rho": raw_amp_rho,
        "raw_amp_p": raw_amp_p,
        "partial_amp_rho": part_amp_rho,
        "partial_amp_p": part_amp_p
    }

def main():
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"לא נמצא קובץ הקלט: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    df = parse_and_sanitize_dates(df)

    results = []
    for series_name, grp in df.groupby("series"):
        results.append(run_stress_tests(series_name, grp))

    barb_combined = df[df["series"].isin(["Barb_Sanders", "Barb_Sanders_2"])]
    if len(barb_combined) > 0:
        results.append(run_stress_tests("Barb_Sanders_FULL", barb_combined))

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 75)
    print("דו\"ח מבחני לחץ והפרכה (שלב 5): רב-סקאלות ובקרת משתנים מתערבים")
    print("=" * 75)

    for _, r in res_df.iterrows():
        print(f"\n>>> סדרה: {r['series']} (N={int(r['N'])}, שנים: {r['years_range']}, טווח נקי: {r['clean_span_years']} שנים)")
        
        w_str = f"r = {r['weekly_lag1_r']:+.4f} (p={r['weekly_lag1_p']:.4f}, חלונות={int(r['weekly_bins'])})" if not np.isnan(r['weekly_lag1_r']) else "אין מספיק חלונות"
        m_str = f"r = {r['monthly_lag1_r']:+.4f} (p={r['monthly_lag1_p']:.4f}, חלונות={int(r['monthly_bins'])})" if not np.isnan(r['monthly_lag1_r']) else "אין מספיק חלונות"
        print(f"  1. רב-סקאלות (פיצוי מול אינרציה):")
        print(f"     - רזולוציה שבועית (Lag-1): {w_str}")
        print(f"     - רזולוציה חודשית (Lag-1): {m_str}")
        
        print(f"  2. מבחן חסינות דעיכת המשרעת (ניקוי אורך טקסט ועושר מילים):")
        print(f"     - מגמה גולמית:  rho = {r['raw_amp_rho']:+.4f} (p = {r['raw_amp_p']:.4f})")
        print(f"     - מגמה נקייה (Partial): rho = {r['partial_amp_rho']:+.4f} (p = {r['partial_amp_p']:.4f})")

    print(f"\nהתוצאות המלאות נשמרו לקובץ: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()