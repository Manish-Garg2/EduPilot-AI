# EduPilot AI — Streamlit Community Cloud Deployment Guide

This guide covers deploying **EduPilot AI** from the public GitHub repository (`https://github.com/Manish-Garg2/EduPilot-AI`) to **Streamlit Community Cloud** with Public Demo Mode, CPU-only PyTorch dependencies, and per-session API quota protection.

---

## 1. Recommended Community Cloud Settings

| Setting | Value | Notes |
| :--- | :--- | :--- |
| **Repository** | `Manish-Garg2/EduPilot-AI` | Public portfolio repository |
| **Branch** | `main` | Default branch |
| **Main file path** | `app.py` | Root Streamlit entrypoint |
| **Python version** | `3.12` (recommended) or `3.13` | `3.12` offers the broadest Linux wheel support; both were dependency-verified |

---

## 2. CPU-Only Dependency Setup (`requirements.txt`)

[`requirements.txt`](../requirements.txt) includes:
```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.15.0+cpu; platform_system == "Linux"
```
- On Linux containers (Streamlit Community Cloud), `pip` resolves `torch==2.15.0+cpu` from the PyTorch CPU index instead of downloading multi-gigabyte CUDA/NVIDIA GPU libraries.
- On local Windows environments, `pip` installs the standard Windows PyTorch wheel cleanly without manual index flags.
- **Measured Footprint Note:** Local RSS memory reaches `~538.4 MB` after loading `all-MiniLM-L6-v2` and ChromaDB (`~31.6s` initial weight load). Streamlit `@st.cache_resource` ensures the embedding model and ChromaDB `PersistentClient` load once per container lifecycle rather than per user rerun.

---

## 3. Exact Streamlit Community Cloud Secrets Format

In your Streamlit Community Cloud dashboard, open **App Settings → Secrets** and paste the following TOML configuration:

```toml
# Enable read-only public portfolio mode (recommended for public URLs)
EDUPILOT_PUBLIC_DEMO_MODE = "true"

# Per-session live Gemini request limit (basic demo quota protection)
EDUPILOT_SESSION_LLM_LIMIT = "15"

# LLM provider & model configuration
EDUPILOT_LLM_PROVIDER = "gemini"
GEMINI_API_KEY = "your_actual_gemini_api_key"
EDUPILOT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Optional RAG & governance parameters
EDUPILOT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EDUPILOT_CHUNK_SIZE = "800"
EDUPILOT_CHUNK_OVERLAP = "120"
EDUPILOT_TOP_K = "5"
EDUPILOT_RELEVANCE_THRESHOLD = "0.32"
EDUPILOT_TEMPERATURE = "0.2"
EDUPILOT_MAX_FILE_SIZE_MB = "20"
```

### Key Precedence & Demo Mode Without Keys
`AppConfig` resolves configuration in strict priority order:
1. OS environment variables (`os.environ`)
2. Local `.env` file (`dotenv_values`)
3. Streamlit Secrets (`st.secrets`, supporting both top-level keys and nested TOML tables)

To deploy in **zero-cost Demo Mode** (no live LLM charges), simply omit `GEMINI_API_KEY` and `OPENAI_API_KEY` from Secrets. The RAG pipeline, embeddings, ChromaDB retrieval, citations, insufficient-evidence fallbacks, and analytics dashboard continue working cleanly with clearly labelled Demo Mode previews.

> **Gemini Model Availability Note:** `gemini-3.8-flash` is configured as the repository default (replacing retired `gemini-2.5-flash`). During verification, `gemini-3.8-flash` experienced temporary `503 UNAVAILABLE` high-demand errors while `gemini-3.5-flash-lite` responded reliably (`1.64s–3.61s`).

---

## 4. Public Demo Mode & Per-Session Quota Limitations

When `EDUPILOT_PUBLIC_DEMO_MODE = "true"` is enabled:
- Public document uploads, document deletion, and reprocessing are disabled.
- Governance and runtime Settings forms are read-only, and administrator connection probes are hidden.
- Shared SQLite tables (`query_logs`, `feedback`, `evaluation_results`) are not mutated by public visitor interactions.
- Multi-case RAG Evaluation runs in local Retrieval & Fallback Mode (no live LLM calls) to protect quota.
- The three fictional *Northbridge Metropolitan University* sample PDFs (`data/sample_data/`) are automatically and idempotently indexed once at startup (`10` vectors).

> **Important Security Limitation:** Per-session request limits (`EDUPILOT_SESSION_LLM_LIMIT`) are stored in per-browser `st.session_state` as basic demonstration quota protection—refreshing or opening a new browser session resets the counter. It is **not** robust authentication or global IP-level abuse prevention.

---

## 5. Ephemeral Cloud Storage Limitations

Streamlit Community Cloud containers use an **ephemeral local filesystem**:
- Any runtime SQLite database (`data/edupilot.db`), ChromaDB index (`data/chroma_db/`), or temporary files (`data/uploads/`) are **not permanently persisted** across container sleeps, restarts, or redeployments.
- Only the three committed synthetic PDFs in `data/sample_data/` persist in Git and are automatically re-indexed on cold boot.
- For production university deployments, replace local SQLite + embedded ChromaDB with managed PostgreSQL + pgvector (or managed vector storage) behind institutional SSO authentication.

---

## 6. Running Locally (Demo Mode vs. Gemini Mode)

### Local Demo Mode (No API Key)
```powershell
cd EduPilot-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Local Live Gemini Mode
```powershell
Copy-Item .env.example .env
# Set GEMINI_API_KEY and EDUPILOT_GEMINI_MODEL=gemini-3.5-flash-lite in .env
streamlit run app.py
```
