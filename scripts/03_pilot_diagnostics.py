import os
import re
import numpy as np
import pandas as pd

INPUT_PATH = "data/processed/dreams_scored.csv"
OUTPUT_PATH = "data/processed/dreams_pilot_ready.csv"

FIRST_PERSON_PRONOUNS = {"i", "me", "my", "myself", "mine"}
THIRD_PERSON_PRONOUNS = {"he", "him", "his", "himself", "she", "her", "hers", "herself", "they", "them", "their", "themselves"}

def compute_ego_localization(text: str) -> float:
    """
    מחשב את יחס המיקוד באגו לעומת השלכה על דמויות אחרות (בין 0 ל-1):
    1.0 = התמקדות מוחלטת בגוף ראשון (I/me)
    0.0 = התמקדות מוחלטת בדמויות אחרות (he/she/they)
    0.5 = איזון או היעדר כינויי גוף
    """
    words = re.findall(r'\b[a-zA-Z]+\b', str(text).lower())
    fp_count = sum(1 for w in words if w in FIRST_PERSON_PRONOUNS)
    tp_count = sum(1 for w in words if w in THIRD_PERSON_PRONOUNS)
    total_agents = fp_count + tp_count
    if total_agents == 0:
        return 0.5
    return round(fp_count / total_agents, 4)

def residualize_against_length(df: pd.DataFrame) -> pd.Series:
    """
    מנקה מתמטית את השפעת אורך החלום (log word_count) מתוך ציון הציר
    באמצעות רגרסיה לינארית פשוטה בתוך כל סדרה בנפרד.
    """
    clean_scores = np.zeros(len(df))
    for series_name, group in df.groupby("series"):
        idx = group.index
        x = np.log1p(group["word_count"].values)
        y = group["z_axis_score"].values
        
        # התאמת קו רגרסיה y = a*x + b
        slope, intercept = np.polyfit(x, y, 1)
        residuals = y - (slope * x + intercept)
        
        # נרמול מחדש ל-Z-score טהור (ממוצע 0, סטיית תקן 1)
        z_res = (residuals - residuals.mean()) / np.std(residuals, ddof=0)
        clean_scores[idx] = z_res
    return pd.Series(clean_scores, index=df.index)

def main():
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"לא נמצא קובץ הקלט: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    print(f"נטענו {len(df)} חלומות לאבחון מקדים.\n")

    # 1. חישוב מדד האגו מול פרויקציה
    df["ego_localization"] = df["dream_text"].apply(compute_ego_localization)

    # 2. בדיקת מתאמים (הטיות טכניות) לפני ניקוי
    corr_words = df["z_axis_score"].corr(df["word_count"])
    corr_log_words = df["z_axis_score"].corr(np.log1p(df["word_count"]))
    corr_ttr = df["z_axis_score"].corr(df["lexical_diversity_ttr"])
    corr_ego = df["z_axis_score"].corr(df["ego_localization"])

    print("=== 1. אבחון הטיות טכניות (מתאם Pearson עם z_axis_score) ===")
    print(f"- מתאם עם אורך החלום (word_count): {corr_words:.4f}")
    print(f"- מתאם עם לוג אורך החלום (log_words): {corr_log_words:.4f}")
    print(f"- מתאם עם עושר לקסיקלי (TTR): {corr_ttr:.4f}")
    print(f"- מתאם עם מיקוד באגו (ego_localization): {corr_ego:.4f}\n")

    # 3. יצירת ציון ציר מנוקה מהטיית אורך
    df["z_axis_clean"] = residualize_against_length(df)

    # 4. בדיקת התפלגות לפי סדרה (צידוד / Skewness וממוצע גולמי)
    print("=== 2. פרופיל סמנטי לפי סדרה (לפני נרמול תוך-אישי) ===")
    for series_name, grp in df.groupby("series"):
        raw_mean = grp["raw_axis_score"].mean()
        raw_std = grp["raw_axis_score"].std()
        skew = grp["z_axis_clean"].skew()
        ego_mean = grp["ego_localization"].mean()
        print(
            f"- {series_name:18s} | N={len(grp):4d} | "
            f"ציר גולמי: {raw_mean:+.4f} (±{raw_std:.4f}) | "
            f"צידוד (Skew): {skew:+.3f} | "
            f"יחס אגו ממוצע: {ego_mean:.3f}"
        )

    # 5. בדיקת הקשר שבין קיצוניות הציר לבין פרויקציה (אגו מול אחרים)
    high_agency = df[df["z_axis_clean"] > 1.5]["ego_localization"].mean()
    neutral_agency = df[df["z_axis_clean"].abs() <= 0.5]["ego_localization"].mean()
    high_helpless = df[df["z_axis_clean"] < -1.5]["ego_localization"].mean()

    print("\n=== 3. מבחן הפרויקציה: מי הסוכן בחלומות קיצון? ===")
    print(f"- יחס אגו בחלומות מסוגלות גבוהה (Z > +1.5):  {high_agency:.3f}")
    print(f"- יחס אגו בחלומות ניטרליים (|Z| <= 0.5):     {neutral_agency:.3f}")
    print(f"- יחס אגו בחלומות חוסר אונים קיצוני (Z < -1.5): {high_helpless:.3f}")

    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nהקובץ המוכן לניתוח סדרות עיתיות נשמר בנתיב: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()