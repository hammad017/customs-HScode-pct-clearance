import csv
import glob
import os
import re
import time
import urllib.request
import chromadb
import joblib
import pdfplumber
from chromadb.utils import embedding_functions

from gatekeeper_guard import route_query

t0 = time.time()
os.makedirs("data/fbr_pdfs", exist_ok=True)
os.makedirs("chroma_db", exist_ok=True)

# 1. Locate existing PDF in data/fbr_pdfs/ or auto-download FBR Tariff FY 2026-27
existing_pdfs = glob.glob("data/fbr_pdfs/*.pdf")
if existing_pdfs:
    pdf_path = existing_pdfs[0]
    print(f"1/4 Using local FBR Tariff PDF: {pdf_path}", flush=True)
else:
    pdf_path = "data/fbr_pdfs/Tariff-2026-27.pdf"
    url = "https://download1.fbr.gov.pk/Docs/20268251181330180Tariff-2026-27.pdf"
    print("1/4 Downloading FBR Pakistan Customs Tariff FY 2026-27 PDF...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(pdf_path, "wb") as out:
        out.write(resp.read())
    print(f"Download complete -> {pdf_path}", flush=True)

TARGET_CHAPTERS = {
    "39": "Ch39_Plastics",
    "52": "Ch52_Cotton_Textiles",
    "72": "Ch72_Iron_Steel",
    "84": "Ch84_Machinery",
    "85": "Ch85_Electronics_Solar",
    "87": "Ch87_Vehicles_Parts",
}

# 2. One chunk per 8-digit PCT line: its own code, description and duty together
print("2/4 Reading tariff lines...", flush=True)


def parse_tariff(pages):
    """pages: iterable of (page_number, text). Returns {code: record}."""
    records, state = {}, {"heading": "", "parents": {}, "cur": None, "in_heading": False}

    def flush():
        cur = state["cur"]
        if cur and cur["code"][:2] in TARGET_CHAPTERS:
            records.setdefault(cur["code"], cur)  # keep first (main schedule) entry
        state["cur"] = None

    def split_duty(text):
        m = re.search(r"\s(\d{1,3})\s*%?$", text)
        return (text[:m.start()], m.group(1)) if m else (text, None)

    for page_num, text in pages:
        for line in (l.strip() for l in text.split("\n")):
            if not line or re.match(r"(?i)^(pct code|description|cd\b|\(\d\)|chapter \d+|\d+$)", line):
                continue
            code = re.match(r"^(\d{4}\.\d{4})\s*(.*)$", line)
            head = re.match(r"^(\d{2}\.\d{2})\b\s*(.*)$", line)
            dashes = re.match(r"^((?:-\s*)+)(.*)$", line)
            if code:
                flush()
                state["in_heading"] = False
                body = code.group(2)
                level = len(re.match(r"^[-\s]*", body).group(0).replace(" ", ""))
                desc, duty = split_duty(body.lstrip("- "))
                parents = [t for lv, t in sorted(state["parents"].items()) if lv < level]
                state["cur"] = {"code": code.group(1), "desc": desc, "duty": duty, "page": page_num,
                                "parents": parents, "heading": state["heading"]}
            elif head:
                flush()
                state.update(heading=head.group(2), parents={}, in_heading=True)
            elif dashes:
                flush()
                state["in_heading"] = False
                level = dashes.group(1).count("-")
                state["parents"] = {k: v for k, v in state["parents"].items() if k < level}
                state["parents"][level] = dashes.group(2)
            elif state["cur"]:
                extra, duty = split_duty(line) if state["cur"]["duty"] is None else (line, None)
                state["cur"]["desc"] += " " + extra
                state["cur"]["duty"] = state["cur"]["duty"] or duty
            elif state["in_heading"]:
                state["heading"] += " " + line
        flush()  # do not let page footers join the next page
    return records


def read_pages(path):
    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            if page_num % 100 == 0:
                print(f"   Scanned {page_num}/{len(pdf.pages)} pages...", flush=True)
            yield page_num, page.extract_text() or ""
            page.flush_cache()


records = parse_tariff(read_pages(pdf_path))
chapter_docs = {ch: [] for ch in TARGET_CHAPTERS}
for code, r in sorted(records.items()):
    ch = code[:2]
    context = "; ".join([r["desc"], *r["parents"], r["heading"]])
    duty = f"CD {r['duty']} %" if r["duty"] else "(duty not read)"
    chapter_docs[ch].append((f"[{TARGET_CHAPTERS[ch]} | Page {r['page']}] {code} {context} | {duty}", r["page"]))

# Save every line so you can check it against the PDF
with open("data/pct_lines.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["code", "desc", "duty", "page", "parents", "heading"])
    writer.writeheader()
    writer.writerows(records.values())

for code in ("8504.4090", "8507.6000", "3917.2300"):
    print(f"   CHECK {code}: {records.get(code, 'NOT FOUND')}", flush=True)

# 3. Build 6 Chapter-Isolated ChromaDB Collections with MiniLM Embeddings
print("\n3/4 Loading all-MiniLM-L6-v2 & building isolated ChromaDB collections...", flush=True)
client = chromadb.PersistentClient(path="chroma_db")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

for ch, label in TARGET_CHAPTERS.items():
    col_name = f"chapter_{ch}"
    try:
        client.delete_collection(name=col_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=col_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    docs_with_pages = chapter_docs[ch]
    if not docs_with_pages:
        print(f"   Warning: 0 entries found for {col_name}", flush=True)
        continue

    batch_size = 100
    for i in range(0, len(docs_with_pages), batch_size):
        batch = docs_with_pages[i : i + batch_size]
        collection.add(
            ids=[f"{col_name}_{i + j}" for j in range(len(batch))],
            documents=[item[0] for item in batch],
            metadatas=[{"chapter": ch, "label": label, "page": item[1]} for item in batch],
        )

    print(f"   Indexed {len(docs_with_pages):4d} PCT chunks -> '{col_name}'", flush=True)

# 4. End-to-End Layer 1 -> Layer 2 Verification Test
print("\n4/4 Testing Full Hybrid Pipeline (Gatekeeper -> Locked ChromaDB)...", flush=True)
gatekeeper = joblib.load("models/gatekeeper_svm.joblib")
test_invoice = "6kw hybrid solar inverter mppt pure sine wave"

route = route_query(gatekeeper, test_invoice)
print(f"Invoice: '{test_invoice}'")
print(f"Layer 1 Decision: {route['status']} -> {route['chapter']} (Conf: {route['confidence']:.2f})")

if route["status"] == "ROUTE":
    ch_num = route["chapter"][2:4]  # Extracts '85' from 'Ch85_Electronics_Solar'
    locked_col = client.get_collection(name=f"chapter_{ch_num}", embedding_function=embed_fn)
    rag_hits = locked_col.query(query_texts=[test_invoice], n_results=2)
    print(f"Layer 2 Locked Collection: chapter_{ch_num}")
    for rank, (doc, dist) in enumerate(zip(rag_hits["documents"][0], rag_hits["distances"][0]), start=1):
        print(f"   Match {rank} (Cosine Dist {dist:.3f}): {doc[:200]}...")

print(f"\nLayer 2 build finished in {time.time() - t0:.2f} seconds.")