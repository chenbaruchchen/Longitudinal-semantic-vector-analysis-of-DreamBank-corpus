import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

INPUT_PATH = "data/processed/dreams_pilot_ready.csv"
FIGURES_DIR = "figures"

def parse_and_sanitize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    def to_dt(val):
        if pd.isna(val):
            return pd.NaT
        s = str(val).strip()
        if len(s) == 4 and s.isdigit():
            return pd.to_datetime(f"{s}-06-15", errors="coerce")
        return pd.to_datetime(s, errors="coerce")

    df["parsed_date"] = df["date_extracted"].apply(to_dt)
    invalid_mask = (df["parsed_date"].dt.year < 1940) | (df["parsed_date"].dt.year > 2025)
    df.loc[invalid_mask, "parsed_date"] = pd.NaT
    return df

def plot_longitudinal_trajectory(df: pd.DataFrame):
    """גרף 1: סדרת הזמן החודשית של Barb_Sanders_FULL על פני 41.4 שנים"""
    barb = df[df["series"].isin(["Barb_Sanders", "Barb_Sanders_2"])].dropna(subset=["parsed_date"]).copy()
    barb = barb.set_index("parsed_date").sort_index()
    
    monthly = barb["z_axis_clean"].resample("ME").mean().dropna()
    rolling_12m = monthly.rolling(window=12, min_periods=4).mean()

    plt.figure(figsize=(13, 5.5))
    plt.axhline(0, color="#333333", linestyle="--", linewidth=1, alpha=0.7, label="Baseline Equilibrium (Z = 0)")
    
    # נקודות חודשיות
    plt.plot(monthly.index, monthly.values, color="#6c8ebf", alpha=0.45, linewidth=1.1, label="Monthly Mean Agency Score")
    # מגמה נעה שנתית
    plt.plot(rolling_12m.index, rolling_12m.values, color="#1f4e78", linewidth=2.4, label="12-Month Rolling Trend (Macro Inertia)")

    plt.title("Longitudinal Dream Agency vs. Helplessness Trajectory (Barb Sanders, 1960–2001, N = 4,015)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Year", fontsize=11)
    plt.ylabel("Length-Residualized Agency Axis (Z-Score)", fontsize=11)
    plt.ylim(-1.6, 1.6)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="upper right", frameon=True, fontsize=10)
    plt.tight_layout()

    out_path = os.path.join(FIGURES_DIR, "fig1_barb_sanders_41yr_trajectory.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"נשמר גרף 1: {out_path}")

def plot_multiscale_comparison(df: pd.DataFrame):
    """גרף 2: השוואת אוטוקורלציה (Lag-1) על פני סקאלות זמן (חלום בודד, שבועי, חודשי)"""
    target_series = [
        ("Barb_Sanders_FULL", df[df["series"].isin(["Barb_Sanders", "Barb_Sanders_2"])]),
        ("Izzy", df[df["series"] == "Izzy"]),
        ("Emma", df[df["series"] == "Emma"])
    ]

    labels = ["Barb Sanders\n(41.4 yrs, N=4,015)", "Izzy\n(13.7 yrs, N=3,931)", "Emma\n(48.3 yrs, N=1,142)"]
    dream_lags, week_lags, month_lags = [], [], []

    for _, sub in target_series:
        sub = sub.sort_values(["parsed_date", "clean_seq_index"], na_position="last")
        x = sub["z_axis_clean"].values
        dream_lags.append(stats.pearsonr(x[:-1], x[1:])[0])

        valid = sub.dropna(subset=["parsed_date"]).set_index("parsed_date").sort_index()
        w_vals = valid["z_axis_clean"].resample("W").mean().dropna().values
        m_vals = valid["z_axis_clean"].resample("ME").mean().dropna().values
        
        week_lags.append(stats.pearsonr(w_vals[:-1], w_vals[1:])[0])
        month_lags.append(stats.pearsonr(m_vals[:-1], m_vals[1:])[0])

    x_pos = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(10, 5.5))
    plt.axhline(0, color="#222222", linewidth=1)
    plt.axhspan(-0.35, 0, color="#f8cecc", alpha=0.25, label="Compensatory Zone (Negative Lag-1 Hypothesis)")
    plt.axhspan(0, 0.55, color="#d5e8d4", alpha=0.25, label="Continuity / Inertia Zone (Positive Lag-1)")

    rects1 = plt.bar(x_pos - width, dream_lags, width, label="Dream-to-Dream (Lag-1)", color="#8faadc")
    rects2 = plt.bar(x_pos, week_lags, width, label="Weekly Mean (Lag-1)", color="#3b6998")
    rects3 = plt.bar(x_pos + width, month_lags, width, label="Monthly Mean (Lag-1)", color="#1b365d")

    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            h = rect.get_height()
            plt.annotate(f"{h:+.2f}",
                         xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 4 if h >= 0 else -12),
                         textcoords="offset points",
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.title("Multi-Scale Autocorrelation (Lag-1): Continuity Inertia vs. Compensatory Oscillation", fontsize=12.5, fontweight="bold", pad=12)
    plt.ylabel("Lag-1 Pearson Correlation (r)", fontsize=11)
    plt.xticks(x_pos, labels, fontsize=10.5)
    plt.ylim(-0.20, 0.58)
    plt.grid(axis="y", linestyle=":", alpha=0.5)
    plt.legend(loc="upper right", frameon=True, fontsize=9.5)
    plt.tight_layout()

    out_path = os.path.join(FIGURES_DIR, "fig2_multiscale_autocorrelation.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"נשמר גרף 2: {out_path}")

def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    df = parse_and_sanitize_dates(df)
    plot_longitudinal_trajectory(df)
    plot_multiscale_comparison(df)
    print("\nכל הגרפים הופקו בהצלחה ונשמרו בתיקיית figures/.")

if __name__ == "__main__":
    main()