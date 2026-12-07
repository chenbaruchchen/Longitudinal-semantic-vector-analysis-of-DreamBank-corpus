import os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, acf

INPUT_PATH = "data/processed/dreams_pilot_ready.csv"
OUTPUT_REPORT_PATH = "data/processed/time_series_summary.csv"
RANDOM_SEED = 42

def parse_flexible_date(date_val):
    """ממיר מחרוזות תאריך מגוונות (YYYY-MM-DD או YYYY) לאובייקט תאריך לצורך מיון כרונולוגי"""
    if pd.isna(date_val):
        return pd.NaT
    s = str(date_val).strip()
    if len(s) == 4 and s.isdigit():
        return pd.to_datetime(f"{s}-06-15", errors="coerce")
    return pd.to_datetime(s, errors="coerce")

def estimate_ou_parameters(x: np.ndarray):
    """
    אומד פרמטרים של תהליך אורנשטיין-אולנבק (AR(1) בדיד):
    X_{t+1} - X_t = alpha + beta * X_t + eps
    כאשר theta = -ln(1 + beta) מייצג את קצב החזרה לשיווי משקל (Mean Reversion).
    """
    x_t = x[:-1]
    dx = np.diff(x)
    slope, intercept, r_val, p_val, std_err = stats.linregress(x_t, dx)
    
    # phi הוא מקדם האוטורגרסיה AR(1)
    phi = 1.0 + slope
    if 0 < phi < 1:
        theta = -np.log(phi)
        half_life = np.log(2) / theta
    else:
        theta = max(0.0, -slope)
        half_life = np.inf
        
    return theta, phi, half_life, p_val

def compute_shuffled_baseline(x: np.ndarray, n_shuffles: int = 500, seed: int = 42):
    """מייצר התפלגות ביקורת על ידי ערבוב אקראי של סדר החלומות"""
    rng = np.random.default_rng(seed)
    lag1_null = []
    for _ in range(n_shuffles):
        shuffled = rng.permutation(x)
        lag1_null.append(np.corrcoef(shuffled[:-1], shuffled[1:])[0, 1])
    return np.mean(lag1_null), np.std(lag1_null)

def analyze_series(name: str, df_sub: pd.DataFrame) -> dict:
    # מיון כרונולוגי קפדני לפי תאריך ואינדקס מקורי
    df_sub = df_sub.copy()
    df_sub["parsed_date"] = df_sub["date_extracted"].apply(parse_flexible_date)
    df_sub = df_sub.sort_values(["parsed_date", "clean_seq_index"], na_position="last").reset_index(drop=True)
    
    x = df_sub["z_axis_clean"].values
    ego = df_sub["ego_localization"].values
    n = len(x)
    t_idx = np.arange(n)

    # 1. אוטוקורלציה קצרת-טווח (Lag-1 של הסדרה ושל ההפרשים)
    acf_vals = acf(x, nlags=3, fft=True)
    lag1_r = acf_vals[1]
    lag2_r = acf_vals[2]
    
    # אוטוקורלציה של ההפרשים (בודקת תנודת מטוטלת / תיקון יתר)
    dx = np.diff(x)
    diff_lag1_r = np.corrcoef(dx[:-1], dx[1:])[0, 1]

    # השוואה לסדרת ביקורת מעורבבת (Shuffled Surrogate)
    null_mean, null_std = compute_shuffled_baseline(x, n_shuffles=500, seed=RANDOM_SEED)
    z_vs_shuffle = (lag1_r - null_mean) / max(null_std, 1e-9)

    # 2. מבחן סטציונריות (ADF) ופרמטרי Ornstein-Uhlenbeck
    adf_stat, adf_p, _, _, _, _ = adfuller(x, autolag="AIC")
    theta, phi, half_life, ou_p = estimate_ou_parameters(x)

    # 3. בדיקת דעיכת משרעת לאורך זמן (Rolling Window Volatility)
    win_size = max(30, min(100, n // 8))
    rolling_std = pd.Series(x).rolling(window=win_size).std().dropna()
    amp_rho, amp_p = stats.spearmanr(np.arange(len(rolling_std)), rolling_std.values)

    # 4. בדיקת מגמת אינטגרציה של האגו מול פרויקציה לאורך זמן
    ego_rho, ego_p = stats.spearmanr(t_idx, ego)

    # טווח שנים משוער
    valid_dates = df_sub["parsed_date"].dropna()
    span_years = round((valid_dates.max() - valid_dates.min()).days / 365.25, 1) if len(valid_dates) > 1 else 0.0

    return {
        "series": name,
        "N": n,
        "span_years": span_years,
        "lag1_r": lag1_r,
        "lag2_r": lag2_r,
        "z_vs_shuffle": z_vs_shuffle,
        "diff_lag1_r": diff_lag1_r,
        "adf_p": adf_p,
        "ou_theta": theta,
        "half_life_dreams": half_life,
        "ou_p": ou_p,
        "window_size": win_size,
        "amplitude_trend_rho": amp_rho,
        "amplitude_trend_p": amp_p,
        "ego_trend_rho": ego_rho,
        "ego_trend_p": ego_p
    }

def main():
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"לא נמצא קובץ הקלט: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    results = []

    # הרצה על כל סדרה בנפרד
    for series_name, grp in df.groupby("series"):
        results.append(analyze_series(series_name, grp))

    # הרצה נוספת על איחוד כרונולוגי מלא של Barb Sanders (סדרה 1 + 2)
    barb_combined = df[df["series"].isin(["Barb_Sanders", "Barb_Sanders_2"])]
    if len(barb_combined) > 0:
        results.append(analyze_series("Barb_Sanders_FULL", barb_combined))

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUTPUT_REPORT_PATH, index=False, encoding="utf-8-sig")

    print("=" * 75)
    print("דו\"ח ממצאי שלב 4: ניתוח סדרות עיתיות — פיצוי יונגיאני מול סחף")
    print("=" * 75)

    for _, r in res_df.iterrows():
        print(f"\n>>> סדרה: {r['series']} (N={int(r['N'])}, טווח: ~{r['span_years']} שנים)")
        print(f"  1. זיכרון קצר-טווח (Lag-1): r = {r['lag1_r']:+.4f} (Z מול ערבוב אקראי: {r['z_vs_shuffle']:+.2f}) | Lag-2: {r['lag2_r']:+.4f}")
        print(f"     אוטוקורלציית הפרשים (תיקון מטוטלת): r = {r['diff_lag1_r']:+.4f}")
        print(f"  2. הומאוסטזיס (Ornstein-Uhlenbeck): theta = {r['ou_theta']:.4f} (p={r['ou_p']:.2e}) | זמן מחצית חיים: {r['half_life_dreams']:.2f} חלומות")
        print(f"     מבחן סטציונריות ADF: p = {r['adf_p']:.4f} ({'סטציונרי / חוזר למרכז' if r['adf_p'] < 0.05 else 'סחף / לא-סטציונרי'})")
        print(f"  3. דעיכת משרעת לאורך זמן (חלון {int(r['window_size'])}): Spearman rho = {r['amplitude_trend_rho']:+.4f} (p = {r['amplitude_trend_p']:.4f})")
        print(f"  4. מגמת מיקוד האגו (אינטגרציה מול פרויקציה): Spearman rho = {r['ego_trend_rho']:+.4f} (p = {r['ego_trend_p']:.4f})")

    print(f"\nהטבלה המלאה נשמרה לקובץ: {OUTPUT_REPORT_PATH}")

if __name__ == "__main__":
    main()