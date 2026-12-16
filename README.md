# ShopFloor Copilot

An intelligent, grounded SOP and Maintenance Copilot designed for manufacturing supervisors and technicians at **Kaveri Precision Components Pvt. Ltd. (Hosur Plant)**.

Built with **FastAPI**, **LangGraph (Corrective RAG)**, **LangChain (LCEL)**, **ChromaDB + BM25 Hybrid Retrieval**, and an **Active-Revision Freshness Engine**.

---

## Quickstart

### 1. Prerequisites
* [uv](https://docs.astral.sh/uv/) (recommended) or Python 3.11–3.13 (tested on Python 3.12)
* Google Chrome, Safari, or any modern web browser

### 2. Installation & Configuration (with `uv`)
```bash
# Clone the repository
git clone https://github.com/Rvish-glitch/shopfloor-copilot.git
cd shopfloor-copilot

# Create .venv and install locked dependencies
uv sync

# Configure environment variables
# Copy .env.example to .env and add your free Gemini API key (or OpenAI key)
cp .env.example .env
```

Edit `.env` and paste your Gemini API key:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
PORT=8505
```
*(You can get a free Gemini API key instantly at [aistudio.google.com](https://aistudio.google.com/)).*

### 3. Run the Copilot
To make the application accessible both on your laptop and from any phone/tablet on the same Wi-Fi network:

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8505
```

*(On Windows, you can also double-click `run_server.bat`. Fallback without `uv`: `pip install -r requirements.txt` and `python -m uvicorn app.main:app --host 0.0.0.0 --port 8505`)*

* **Laptop Browser**: Open [http://localhost:8505](http://localhost:8505)
* **Phone / Tablet**: Open `http://<YOUR_LOCAL_IP>:8505`

---

## Key Capabilities & Architecture

1. **Multi-Turn Shop Floor Chat UI**: Clean, mobile-responsive conversational UI with starter questions, session-based follow-up memory (`thread_id`), and hands-free voice input.
2. **LangGraph Corrective RAG Orchestrator**:
   - Stateful `StateGraph` across `normalize_and_route` -> `hybrid_retrieve` -> `grade_documents` -> conditional `rewrite_query` -> `generate_answer` -> `verify_grounding` (with `MemorySaver` checkpointer and `graph_path` execution tracing).
3. **Hybrid Vector DB Retrieval (ChromaDB + BM25)**:
   - Persists Gemini embeddings (`models/gemini-embedding-001`) in `./chroma_db/` with manifest caching and fuses dense semantic hits with LangChain `BM25Retriever` via Reciprocal Rank Fusion (RRF).
4. **Revision-Aware Freshness Engine**:
   - Automatically detects superseding relationships (`QC-SOP-014 Rev 04` supersedes `Rev 03`), filters out superseded documents at the vector metadata layer by default, and flags historical references.
5. **Zero-Hallucination Guardrail**:
   - Out-of-scope queries and ungrounded responses trigger a safe refusal: *"Not found in documents."*
6. **LangChain LCEL Providers**:
   - Built-in microphone button (Web Speech API) and LangChain LCEL chains (`ChatGoogleGenerativeAI` with automatic fallback + `ChatOpenAI` support via `.env`).

---

## Evaluation Questions & Copilot Answers

### Core Verification Questions
| # | Question | Copilot Answer & Citation |
|---|:---|:---|
| **1** | *What is the recommended coolant concentration for the TX-200 CNC turning centre?* | **6 - 8 %** (Refractometer reading × 1.0 factor). Checked weekly by the machine Operator.<br>*(Source: `MNT-MAN-CNC-02 Rev 02`, Section 3 & 4, Page 1)* |
| **2** | *The machine is showing alarm AL-104. What does it mean and what should the operator do?* | **Meaning**: Way lube oil level low.<br>**Action**: Top up with ISO VG 68 oil to the MAX mark, then press RESET. Machine can continue after reset.<br>*(Source: `MNT-MAN-CNC-02 Rev 02`, Section 6, Page 2)* |
| **3** | *Who is allowed to remove a lockout lock from a machine?* | Each authorised person removes **only their own lock**. Nobody may remove another person's lock.<br>*Absentee rule*: If owner has left the plant, removal requires joint authorization from **both Production Manager and Safety Officer** (Section 6).<br>*(Source: `SAF-SOP-003 Rev 05`, Section 5 & 6, Page 1)* |
| **4** | *What is the outer diameter tolerance for the BH-220 bearing housing?* | Nominal: **90.000 mm**, Tolerance: **+/- 0.050 mm** (Range: 89.950 mm to 90.050 mm). Checked with digital caliper. Defect class: Major.<br>*(Source: `QC-SOP-014 Rev 04`, Section 6, Page 2)* |
| **5** | *How often should spindle runout be checked, and who does it?* | Checked **Monthly** by the **Maintenance technician** (limit: 0.005 mm max at chuck face using dial indicator).<br>*(Source: `MNT-MAN-CNC-02 Rev 02`, Section 3 & 4, Page 1)* |

---

### Additional Test Questions (Including Out-of-Scope Guardrail)

| # | Test Question | Type | Copilot Answer & Citation |
|---|:---|:---|:---|
| **1** | *Where should rejected incoming material be moved, and who keeps the key?* | **Revision Check (Rev 04 vs 03)** | Tagged with a **RED tag** and moved to **Quarantine Cage Q1, Stores Bay 3**. The cage is locked; the key is held by the **Shift QC Supervisor**. Supervisor informs SQE within 4 hours to raise SCAR. Form QF-07A.<br>*(Source: `QC-SOP-014 Rev 04`, Section 5 & 8, Page 2)* |
| **2** | *What torque and tightening pattern should be used when re-mounting the chuck on the TX-200 CNC?* | **Mechanical PM** | Tighten mounting bolts in a **criss-cross sequence** to **110 Nm** using a calibrated torque wrench.<br>*(Source: `MNT-MAN-CNC-02 Rev 02`, Section 5, Page 1)* |
| **3** | *If a lot of 200 bought-out components arrives at receiving, how many samples must be inspected, and when is the lot rejected?* | **Sampling Plan** | For lot size 91 - 500 pieces: inspect **13 samples**. Accept if minor defects are **0**, reject if minor defects are **1 or more** (or if any single critical or major defect is found).<br>*(Source: `QC-SOP-014 Rev 04`, Section 4, Page 1)* |
| **4** | *What steps must be followed if an operator leaves the plant with their lockout lock still attached?* | **Emergency LOTO Escalation** | 1. Attempt contact by phone. 2. If unreachable, **both Production Manager and Safety Officer** must authorise removal. 3. Physical inspection confirms safe to re-energise. 4. Record on form **SF-12 Lock Removal Record**. 5. Inform owner before next shift.<br>*(Source: `SAF-SOP-003 Rev 05`, Section 6, Page 1-2)* |
| **5** | *What is the recommended feed rate and spindle speed for cutting aluminium on the TX-200?* | **Out-of-Scope (Unanswerable)** | **Not found in documents.** The provided plant SOPs and manuals do not contain information regarding this request. Please check with your Shift Supervisor, Maintenance Manager, or refer to the machine's OEM operations manual and CAM programming sheets. |

---

## Automated Testing

The repository includes a `pytest` test suite verifying document extraction, ChromaDB indexing, LangGraph routing, multi-turn memory, revision priority, and out-of-scope guardrails:

```bash
uv run pytest tests/ -v
```

All 21 unit, LangGraph state-transition, and FastAPI integration tests pass.

---

## Docker & Render Deployment

To run in a containerized environment:

```bash
# Build and run with Docker Compose
docker-compose up --build
```
Access at `http://localhost:8000`.

For cloud deployment on **Render**, use the included `render.yaml` Blueprint (`uv sync --frozen --no-dev` + `$PORT` binding) and set `GEMINI_API_KEY` in the Render dashboard.

---

## Project Structure

```
shopfloor-copilot/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI endpoints (/api/query, /api/documents, /api/reindex, /health)
│   ├── graph.py             # LangGraph Corrective RAG StateGraph + MemorySaver checkpointer
│   ├── rag.py               # PyPDFLoader, cross-page chunker, ChromaDB + BM25 hybrid retrieval
│   ├── llm.py               # LangChain LCEL chains (ChatGoogleGenerativeAI / ChatOpenAI)
│   ├── static/
│   │   ├── css/style.css    # Clean, high-contrast, responsive shop-floor styling
│   │   └── js/app.js        # Multi-turn chat logic, session thread_id, speech-to-text, citations
│   └── templates/
│       └── index.html       # Multi-turn chat UI with starter prompts
├── data/                    # Plant SOPs and manuals (PDFs)
│   ├── MNT-MAN-CNC-02_TX-200_Preventive_Maintenance.pdf
│   ├── QC-SOP-014_Rev03_Incoming_Material_Inspection.pdf
│   ├── QC-SOP-014_Rev04_Incoming_Material_Inspection.pdf
│   ├── SAF-SOP-003_Lockout_Tagout_Procedure.pdf
│   └── Sample_Questions.pdf
├── tests/
│   ├── test_rag.py          # Automated tests for ChromaDB, LangGraph flows, and guardrails
│   └── test_api.py          # FastAPI endpoint integration tests
├── Dockerfile               # Production Docker container (uv-powered)
├── docker-compose.yml       # One-command compose setup
├── render.yaml              # Render Blueprint deployment config
├── run_server.bat           # Windows local launcher
├── pyproject.toml           # Project & uv dependency configuration
├── uv.lock                  # Locked reproducible dependency graph
├── .python-version          # Pinned Python 3.12 runtime
├── requirements.txt         # Pip-compatible dependency export
├── THINKING.md              # Strategic & technical architecture write-up
└── README.md                # Project documentation & answer key
```
