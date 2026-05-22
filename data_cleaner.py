import pandas as pd

RAW_FILE = "KCC_Call_Dataset.csv"
CLEAN_FILE = "clean_kcc_data.csv"

def standardize_text(text):
    text = str(text).lower()
    text = text.strip()
    while "  " in text:
        text = text.replace("  ", " ")
    return text

df = pd.read_csv(RAW_FILE)

print("=" * 50)
print("        DATA CLEANER - PROCESSING STATS")
print("=" * 50)
print(f"  Total rows loaded        : {len(df)}")

df = df.dropna(subset=["questions", "answers"])
print(f"  Rows after dropping empty: {len(df)}")

df = df.drop_duplicates()
print(f"  Rows after deduplication : {len(df)}")

df["questions"] = df["questions"].apply(standardize_text)
df["answers"] = df["answers"].apply(standardize_text)

df = df.reset_index(drop=True)

df.to_csv(CLEAN_FILE, index=False)

print(f"  Final clean records saved: {len(df)}")
print(f"  Output file              : {CLEAN_FILE}")
print("=" * 50)
print("  Data cleaning complete.")
print("=" * 50)