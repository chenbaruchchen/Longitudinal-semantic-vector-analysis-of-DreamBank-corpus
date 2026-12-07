import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# בחירת מודל Embedding מקומי איכותי ומקובע גרסה
MODEL_NAME = "BAAI/bge-large-en-v1.5"
INPUT_PATH = "data/processed/dreams_cleaned.csv"
OUTPUT_PATH = "data/processed/dreams_scored.csv"

# הגדרת עוגני הציר הפסיכולוגי: שליטה ומסוגלות מול חוסר אונים ואיום
AGENCY_ANCHORS = [
    "I took control of the situation and solved the problem successfully.",
    "I acted decisively, overcame the obstacle, and protected myself.",
    "I felt strong, capable, confident, and in command of my actions.",
    "I navigated the danger calmly and found a way out on my own.",
    "I confronted the threat directly and achieved my goal."
]

HELPLESSNESS_ANCHORS = [
    "I was paralyzed with fear, trapped, and completely unable to move or escape.",
    "Something terrifying was chasing me and I was powerless to stop it.",
    "Everything fell apart, I lost control, and I failed helplessly.",
    "I was overwhelmed, vulnerable, and at the mercy of a threatening force.",
    "I tried to scream or run away, but my body would not respond."
]

def normalize_vectors(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.clip(norms, a_min=1e-12, a_max=None)

def main():
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"לא נמצא קובץ קלט בנתיב {INPUT_PATH}")

    print(f"טוען את הנתונים מתוך {INPUT_PATH}...")
    df = pd.read_csv(INPUT_PATH)
    print(f"נטענו {len(df)} חלומות.")

    print(f"טוען את מודל השיכון המקומי ({MODEL_NAME})...")
    model = SentenceTransformer(MODEL_NAME)

    # חישוב וקטורי העוגן של שני הקטבים
    pos_vecs = normalize_vectors(model.encode(AGENCY_ANCHORS, show_progress_bar=False))
    neg_vecs = normalize_vectors(model.encode(HELPLESSNESS_ANCHORS, show_progress_bar=False))

    # חישוב מרכז הכובד (Centroid) של כל קוטב
    pos_centroid = pos_vecs.mean(axis=0)
    pos_centroid = pos_centroid / np.linalg.norm(pos_centroid)

    neg_centroid = neg_vecs.mean(axis=0)
    neg_centroid = neg_centroid / np.linalg.norm(neg_centroid)

    # חישוב וקטור הציר הדיפרנציאלי (Agency - Helplessness)
    axis_vector = pos_centroid - neg_centroid
    axis_vector = axis_vector / np.linalg.norm(axis_vector)

    print("מחשב שיכונים וקטוריים לכל החלומות (עשוי לקחת דקה-שתיים)...")
    dream_texts = df["dream_text"].astype(str).tolist()
    dream_vecs = normalize_vectors(model.encode(dream_texts, batch_size=64, show_progress_bar=True))

    # חישוב ציוני הדמיון (Cosine Similarity) לכל קוטב בנפרד ולציר המשולב
    df["agency_score"] = np.dot(dream_vecs, pos_centroid)
    df["helplessness_score"] = np.dot(dream_vecs, neg_centroid)
    df["raw_axis_score"] = np.dot(dream_vecs, axis_vector)

    # נרמול הציון (Z-score) בתוך כל סדרה בנפרד כדי לנטרל סגנון דיבור אישי של כל חולם
    df["z_axis_score"] = df.groupby("series")["raw_axis_score"].transform(
        lambda x: (x - x.mean()) / x.std(ddof=0)
    )

    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nהציונים נשמרו בהצלחה לקובץ: {OUTPUT_PATH}")

    # הדפסת בדיקת אימות ידנית (Sanity Check)
    print("\n" + "="*60)
    print("בדיקת אימות ידנית (SANITY CHECK) - דוגמאות קיצון ומרכז")
    print("="*60)

    print("\n--- 3 החלומות עם ציון המסוגלות/שליטה הגבוה ביותר (Top Agency) ---")
    top_pos = df.sort_values("z_axis_score", ascending=False).head(3)
    for _, row in top_pos.iterrows():
        print(f"[{row['series']} | Z={row['z_axis_score']:.2f}] {row['dream_text'][:260]}...\n")

    print("\n--- 3 החלומות עם ציון חוסר האונים/איום הגבוה ביותר (Top Helplessness) ---")
    top_neg = df.sort_values("z_axis_score", ascending=True).head(3)
    for _, row in top_neg.iterrows():
        print(f"[{row['series']} | Z={row['z_axis_score']:.2f}] {row['dream_text'][:260]}...\n")

    print("\n--- 3 חלומות ניטרליים (קרובים ל-0) ---")
    neutral = df.iloc[(df["z_axis_score"].abs()).argsort()[:3]]
    for _, row in neutral.iterrows():
        print(f"[{row['series']} | Z={row['z_axis_score']:.2f}] {row['dream_text'][:260]}...\n")

if __name__ == "__main__":
    main()