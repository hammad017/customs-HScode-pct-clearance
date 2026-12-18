# Pakistan Customs Tariff (PCT) Clearance Workbench

**A Three-Layer Hybrid Machine Learning and Chapter-Locked RAG Architecture for 8-Digit HS Classification**

| Field | Details |
| :--- | :--- |
| **Institution** | Bahria University, H-11 Campus, Islamabad — Department of Computer Science |
| **Course** | Natural Language Processing (NLP) Lab (`CSC441`) — Assignment No. 2 |
| **Semester** | Fall 2026 |
| **Authors** | Hammad Ul Haq (`09-136242-017`) & Samad (`09-136242-045`) |
| **Instructor** | Sir Saad |
| **Tariff Schedule** | FBR Pakistan Customs Tariff (FY 2026–27) |

---

## Overview

The **PCT Clearance Workbench** maps noisy commercial invoice descriptions (e.g., `HYBRID INVERTER 10KW 48V MPPT`) to official 8-digit Pakistan Customs Tariff (PCT) codes (`XXXX.XXXX`) with statutory Customs Duty (CD) percentages and verbatim FBR FY 2026–27 page citations.

Instead of relying on a single flat classifier or unconstrained vector search, the system separates coarse chapter routing from subheading retrieval across three layers:

1. **Layer 1 — ML Gatekeeper & 3-Gate OOD Shield (`src/02_train_gatekeeper.py`, `src/gatekeeper_guard.py`)**
   - Uses `TfidfVectorizer(ngram_range=(1, 2))` with a Platt-calibrated `LinearSVC` (`CalibratedClassifierCV`) trained on **4,158 records** across six overlapping HS chapters (**39, 52, 72, 84, 85, 87**).
   - Benchmarked against a `RandomForestClassifier` baseline on an identical stratified **80/20 split** (3,326 train / 832 test).
   - Applies `route_query()` — a 3-gate out-of-domain (OOD) shield checking domain vocabulary coverage, raw SVM hyperplane margin (`> 0.00`), and calibrated probability (`>= 0.65`, adjustable from `0.45` to `0.95` in the UI). Queries exit as `ROUTE`, `MANUAL_REVIEW`, or `NOT_IN_CATEGORY`.
2. **Layer 2 — Chapter-Locked RAG (`src/03_build_rag.py`)**
   - Indexes the official **FBR Pakistan Customs Tariff (FY 2026–27)** PDF into six isolated ChromaDB collections (`chapter_39`–`chapter_87`) embedded with `sentence-transformers/all-MiniLM-L6-v2` (384-d).
   - Queries only the single chapter predicted by Layer 1, guaranteeing **0.0% cross-chapter leakage** and pruning **5/6 (83.3%)** of the candidate pool per query.
   - Compared against an unconstrained Global RAG baseline (top-2 hits per chapter merged globally to top-4).
3. **Layer 3 — Grounded Clearance Output (`app.py`)**
   - Formats retrieved PCT codes, CD%, FBR page citations, and CIF-based duty estimates (CD + 18% GST + 5.5% WHT) via either an optional OpenAI API (`gpt-4o-mini`, `temp=0.2`, `max_tokens=350`, 15s timeout via `urllib.request`) or a deterministic offline template engine.

---

## Key Results

| Metric | System | Result |
| :--- | :--- | :--- |
| Held-out Accuracy (`n = 832`) | Layer 1 — Calibrated `LinearSVC` | **99.28%** (826 / 832 correct) |
| Cross-Chapter Leakage | Layer 2 — Chapter-Locked RAG | **0.0%** |
| Search Space Pruned | Layer 2 — Isolated Partitions | **83.3%** (5 of 6 chapters excluded) |
| Verified Ch. 85 Probe (`AC motor`) | Layer 1 + Layer 2 (FBR Page 242) | `98.7%` prob / `+0.64` margin (`8501.4090` 15% CD at `0.349` vs. `8501.3400` 0% CD at `0.342`) |

> **Note on data:** Raw training records (`4,158` total) combine `1,982` UK Exporters descriptions (47.7%), `1,576` WCO Harmonized System entries (37.9%), and `600` custom Pakistani invoices (14.4%).

---

## Repository Structure

```text
customs-hs-router/
├── app.py                      # 4-tab Streamlit clearance workbench
├── speed.py                    # Local helper / benchmarking script (optional)
├── requirements.txt            # Python package dependencies
├── README.md                   # Project documentation & setup guide
├── src/
│   ├── 01_prepare_data.py      # Merges 3 corpora; regex cleaning & NLTK stop-word removal
│   ├── 02_train_gatekeeper.py  # 80/20 split, calibration, RF baseline, saves gatekeeper_svm.joblib
│   ├── 03_build_rag.py         # Extracts FBR PDF; builds 6 isolated MiniLM ChromaDB collections
│   └── gatekeeper_guard.py     # Implements route_query() 3-gate OOD shield
├── data/                       # Source CSVs & FBR FY 2026-27 PDF (large raw files excluded)
├── models/                     # Saved gatekeeper_svm.joblib (rebuilt by 02_train_gatekeeper.py)
└── chroma_db/                  # Generated vector store (excluded; rebuilt by 03_build_rag.py)
```

*`venv/`, `__pycache__/`, `.env`, and generated `chroma_db/` directories are intentionally excluded from this repository.*

---

## Setup & Installation

### 1. Clone or Download
Clone or download this repository, then open a terminal inside the project folder (`customs-hs-router`).

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

*Ensure you also install the PDF extraction library imported at the top of `src/03_build_rag.py` if it is commented out in `requirements.txt`.*

### 3. Prepare External Tariff Schedule (for Rebuilding ChromaDB)
Download the official **Pakistan Customs Tariff (FY 2026–27)** PDF from the Federal Board of Revenue ([fbr.gov.pk](https://www.fbr.gov.pk)) and place it where `src/03_build_rag.py` expects it inside `data/`. WCO Harmonized System nomenclature reference is available at [wcoomd.org](https://www.wcoomd.org).

### 4. Offline Evaluation Environment Flags (Recommended)
To reproduce deterministic offline evaluation once `all-MiniLM-L6-v2` is cached locally:

**Windows (PowerShell):**
```powershell
$env:USE_TF="0"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
$env:TOKENIZERS_PARALLELISM="false"
```

**macOS / Linux:**
```bash
export USE_TF=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
```

---

## Running the Pipeline

Execute the scripts in order if rebuilding data, model weights, or ChromaDB from scratch:

```bash
python src/01_prepare_data.py
python src/02_train_gatekeeper.py
python src/03_build_rag.py
```

Launch the interactive **Streamlit** workbench:

```bash
streamlit run app.py
```

The application provides four tabs:
1. **Classify & Duty Lookup** — Single invoice line classification, seven Pakistani trade presets, Top-k PCT/CD/page output, collapsible Rank #2–#5 matches, and CIF-based CD/GST/WHT estimates.
2. **Customs AI Advisor** — Chat Q&A (`st.chat_input`) grounded strictly in retrieved Layer-2 clauses plus WeBOC/PSW document checklists.
3. **ML Diagnostics & Ablation** — Live confidence, SVM margin, latency telemetry, and Global RAG vs. Chapter-Locked RAG comparison.
4. **Batch Port Manifest** — CSV batch processing (up to 1,000 rows) with downloadable cleared output.

---

## Security Note

Do **not** store or commit OpenAI API keys or `.env` files in this repository. The workbench runs in deterministic offline mode without an API key; when using optional `gpt-4o-mini` summaries, supply your key locally at runtime only.
