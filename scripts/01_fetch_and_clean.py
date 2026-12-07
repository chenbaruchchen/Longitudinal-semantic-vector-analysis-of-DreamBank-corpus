import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup

# 1. הגדרת הסדרות והמזהים הרשמיים ב-DreamBank
SERIES_CONFIG = {
    "Barb_Sanders": "b",
    "Barb_Sanders_2": "b2",
    "Emma": "emma",
    "Merri": "merri",
    "Izzy": "izzy",
    "Natural_Scientist": "natural_scientist"
}

BASE_URL = "https://www.dreambank.net/random_sample.cgi"
MIN_WORD_COUNT = 25

def ensure_dirs():
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

def fetch_series_html(series_name: str, series_code: str) -> str:
    """שולף את החלומות של סדרה ספציפית (או טוען מהמטמון המקומי)"""
    raw_path = f"data/raw/{series_name}.html"
    if os.path.exists(raw_path):
        print(f"[Cache] טוען קובץ קיים עבור {series_name}...")
        with open(raw_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    print(f"[Download] מוריד את סדרת {series_name} מ-DreamBank...")
    params = {
        "series": series_code,
        "min": 0,
        "max": 10000,
        "n": 10000
    }
    headers = {"User-Agent": "AcademicResearchBot/1.0 (Cognitive Science Study)"}
    response = requests.get(BASE_URL, params=params, headers=headers, timeout=60)
    response.raise_for_status()
    
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(response.text)
    
    time.sleep(2)
    return response.text

def clean_dream_text(raw_text: str):
    """מפריד בין גוף החלום לבין הערות סוגריים וספירת מילים בסוף"""
    # 1. הסרת ספירת המילים בסוף הטקסט, למשל (154 words)
    text_no_count = re.sub(r'\(\d+\s+words?\)\s*$', '', raw_text.strip(), flags=re.IGNORECASE)
    
    # 2. חילוץ הערות בסוגריים מרובעים [כגון קודים או הערות חולם]
    comments = re.findall(r'\[(.*?)\]', text_no_count, flags=re.DOTALL)
    waking_commentary = " | ".join([c.strip() for c in comments if c.strip()])
    
    # 3. הסרת ההערות מגוף החלום וניקוי רווחים
    clean_body = re.sub(r'\[.*?\]', ' ', text_no_count, flags=re.DOTALL)
    clean_body = re.sub(r'\s+', ' ', clean_body).strip()
    
    return clean_body, waking_commentary

def extract_date_or_age(header_text: str):
    """מחלץ תאריך מלא, שנה או גיל מתוך כותרת החלום"""
    full_date_match = re.search(r'(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})', header_text)
    year_match = re.search(r'\b(19\d{2}|20\d{2})\b', header_text)
    age_match = re.search(r'age\s*(\d+)', header_text, flags=re.IGNORECASE)
    
    date_str = full_date_match.group(1) if full_date_match else (year_match.group(1) if year_match else None)
    age_val = int(age_match.group(1)) if age_match else None
    return date_str, age_val

def compute_text_metrics(text: str):
    """מחשב משתני בקרה: מספר מילים ומגוון לקסיקלי (Type-Token Ratio)"""
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    word_count = len(words)
    if word_count == 0:
        return 0, 0.0
    unique_words = len(set(words))
    ttr = round(unique_words / word_count, 4)
    return word_count, ttr

def parse_series_html(series_name: str, html_content: str) -> list:
    """מפרק את ה-HTML לפי תגיות span המתחילות במזהה חלום (#)"""
    soup = BeautifulSoup(html_content, "html.parser")
    records = []
    
    # חיפוש כל תגיות span רגילות (ללא class="comment")
    all_spans = soup.find_all("span")
    
    seq_idx = 0
    for span in all_spans:
        # דילוג על תגיות פנימיות של הערות
        if span.get("class") == ["comment"]:
            continue
            
        # החלפת תגיות <br> במעבר שורה כדי להפריד בקלות בין הכותרת לגוף החלום
        for br in span.find_all("br"):
            br.replace_with("\n")
            
        full_text = span.get_text().strip()
        if not full_text.startswith("#"):
            continue
            
        # פיצול לשורה ראשונה (כותרת ומטא-דאטה) ושאר הטקסט (תוכן החלום)
        lines = [line.strip() for line in full_text.split("\n") if line.strip()]
        if len(lines) < 2:
            continue
            
        header_info = lines[0]
        body_raw = " ".join(lines[1:])
        
        clean_body, commentary = clean_dream_text(body_raw)
        word_count, ttr = compute_text_metrics(clean_body)
        date_str, age_val = extract_date_or_age(header_info)
        
        seq_idx += 1
        records.append({
            "series": series_name,
            "seq_index": seq_idx,
            "raw_header": header_info,
            "date_extracted": date_str,
            "age_extracted": age_val,
            "dream_text": clean_body,
            "waking_commentary": commentary,
            "word_count": word_count,
            "lexical_diversity_ttr": ttr
        })
        
    return records

def main():
    ensure_dirs()
    all_dreams = []
    report_lines = ["\n=== דו\"ח סיכום איסוף וטיוב דאטה ==="]

    for series_name, series_code in SERIES_CONFIG.items():
        try:
            html = fetch_series_html(series_name, series_code)
            records = parse_series_html(series_name, html)
            df_series = pd.DataFrame(records)
            
            total_raw = len(df_series)
            if total_raw == 0:
                report_lines.append(f"- {series_name}: לא נמצאו רשומות.")
                continue
                
            # סינון חלומות קצרים מתחת לרף 25 מילים
            df_clean = df_series[df_series["word_count"] >= MIN_WORD_COUNT].copy()
            df_clean["clean_seq_index"] = range(1, len(df_clean) + 1)
            
            kept = len(df_clean)
            dropped = total_raw - kept
            has_dates = df_clean["date_extracted"].notna().sum()
            avg_words = round(df_clean["word_count"].mean(), 1) if kept > 0 else 0
            
            all_dreams.append(df_clean)
            report_lines.append(
                f"- {series_name}: נשלפו {total_raw} | נשמרו {kept} (סוננו {dropped} קצרים) | "
                f"עם תאריך/שנה: {has_dates} ({round(has_dates/max(kept,1)*100, 1)}%) | "
                f"אורך ממוצע: {avg_words} מילים"
            )
        except Exception as e:
            report_lines.append(f"- {series_name}: שגיאה בשליפה ({str(e)})")

    if all_dreams:
        final_df = pd.concat(all_dreams, ignore_index=True)
        output_path = "data/processed/dreams_cleaned.csv"
        final_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        report_lines.append(f"\nסה\"כ חלומות נקיים שנשמרו בקובץ {output_path}: {len(final_df)}")
        
        report_lines.append("\n=== דוגמה לרשומה ראשונה שנשמרה ===")
        sample = final_df.iloc[0]
        report_lines.append(f"סדרה: {sample['series']} | כותרת: {sample['raw_header']} | תאריך: {sample['date_extracted']} | מילים: {sample['word_count']}")
        report_lines.append(f"טקסט: {sample['dream_text'][:220]}...")

    print("\n".join(report_lines))

if __name__ == "__main__":
    main()