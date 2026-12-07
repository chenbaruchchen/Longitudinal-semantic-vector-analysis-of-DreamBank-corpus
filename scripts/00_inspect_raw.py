with open("data/raw/Barb_Sanders.html", "r", encoding="utf-8", errors="ignore") as f:
    html = f.read()

print(f"אורך הקובץ הכולל: {len(html)} תווים")

# חיפוש המקום שבו מתחילים החלומות (לרוב #0001 או #1)
idx = html.find("#0001")
if idx == -1:
    idx = html.find("#1 ")

if idx != -1:
    print("\n--- קטע HTML סביב החלום הראשון ---")
    print(html[max(0, idx - 300):idx + 1200])
else:
    print("\n--- לא נמצא #0001, מציג את אמצע הקובץ ---")
    mid = len(html) // 2
    print(html[mid:mid + 1500])