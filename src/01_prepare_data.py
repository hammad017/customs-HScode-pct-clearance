import csv
import os
import re
import urllib.request
import pandas as pd

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# 1. Load WCO Harmonized System CSV & attach parent heading context
wco_path = "data/raw/harmonized-system.csv"
if not os.path.exists(wco_path):
    url = "https://raw.githubusercontent.com/datasets/harmonized-system/main/data/harmonized-system.csv"
    urllib.request.urlretrieve(url, wco_path)

wco_df = pd.read_csv(wco_path, dtype={"hscode": str, "parent": str})
parent_map = dict(zip(wco_df["hscode"], wco_df["description"]))
wco_df["parent_desc"] = wco_df["parent"].map(parent_map).fillna("")
wco_df["text"] = (wco_df["parent_desc"] + " " + wco_df["description"]).str.strip()
wco_df = wco_df[["hscode", "text"]].rename(columns={"hscode": "hs_code"})
wco_df["source"] = "WCO"
print(f"Loaded WCO rows: {len(wco_df)}")

frames = [wco_df]

# 2. Load UK Exporters dataset (auto-detect delimiter & column names)
uk_path = "data/raw/exported.csv"
if os.path.exists(uk_path):
    with open(uk_path, "r", encoding="utf-8", errors="replace") as f:
        sample = f.read(4096)
    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    sep = dialect.delimiter

    header_df = pd.read_csv(uk_path, sep=sep, nrows=1)
    cols_lower = {c.strip().lower(): c for c in header_df.columns}
    print(f"Detected exported.csv separator '{sep}' with columns: {list(header_df.columns)}")

    code_col = cols_lower.get("commodity_code") or cols_lower.get("hs_code") or cols_lower.get("hscode")
    desc_col = cols_lower.get("hs_description") or cols_lower.get("description")

    if code_col and desc_col:
        uk_df = pd.read_csv(
            uk_path,
            sep=sep,
            usecols=[code_col, desc_col],
            dtype={code_col: str},
            on_bad_lines="skip",
        ).drop_duplicates()
        uk_df = uk_df.rename(columns={code_col: "hs_code", desc_col: "text"})
        uk_df["source"] = "UK_Customs"
        frames.append(uk_df)
        print(f"Loaded unique UK Customs rows: {len(uk_df)}")
    else:
        print("Warning: Could not find code/description columns in exported.csv; skipping.")

# 3. Load Custom Pakistani Invoices
pk_path = "data/raw/pk_invoices.csv"
if os.path.exists(pk_path):
    pk_df = pd.read_csv(pk_path, dtype={"hs_code": str})
    pk_df["source"] = "PK_Custom"
    frames.append(pk_df[["hs_code", "text", "source"]])
    print(f"Loaded Pakistani Invoice rows: {len(pk_df)}")

# 4. Merge, extract 2-digit Chapter, and scope to 6 Pakistani chapters
df = pd.concat(frames, ignore_index=True).dropna(subset=["hs_code", "text"])
df["hs_code"] = df["hs_code"].str.replace(r"\D", "", regex=True)
df["chapter"] = df["hs_code"].str[:2]

TARGET_CHAPTERS = {
    "39": "Ch39_Plastics",
    "52": "Ch52_Cotton_Textiles",
    "72": "Ch72_Iron_Steel",
    "84": "Ch84_Machinery",
    "85": "Ch85_Electronics_Solar",
    "87": "Ch87_Vehicles_Parts",
}

df = df[df["chapter"].isin(TARGET_CHAPTERS.keys())].copy()
df["chapter_label"] = df["chapter"].map(TARGET_CHAPTERS)

def clean_trade_text(text):
    text = str(text).lower()
    text = re.sub(r"\b\d+\s*(pcs|pieces|kg|kgs|tons|mt|ctn|cartons|boxes|bags|bales|coils|sets|pallets)\b", " ", text)
    text = re.sub(r"[^a-z0-9\s%]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_trade_text)
df = df[df["clean_text"].str.len() > 2].drop_duplicates(subset=["clean_text", "chapter"])

df.to_csv("data/processed/train_chapters.csv", index=False)
print(f"\nSaved {len(df)} cleaned records to data/processed/train_chapters.csv")
print("\nRecords per chapter:")
print(df["chapter_label"].value_counts())
print("\nRecords per source:")
print(df["source"].value_counts())