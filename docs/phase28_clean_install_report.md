# Phase 28 — Clean Install & Fresh Clone Verification Report

- **Repository Cloned:** `https://github.com/PAUL-OP/NEXUS.git`
- **Clone Path (Isolated Test):** `scratch/nexus_fresh_clone`
- **Python Environment:** Python `3.11.9` with dependencies from `requirements.txt` (`pandas`, `numpy`, `scipy`, `yfinance`, `xgboost`, `scikit-learn`, `joblib`, `PyYAML`, `streamlit`, `plotly`, `pytest`).

## Verified Artifact Availability in Fresh Clone
| Artifact | Present? | Purpose |
|---|---|---|
| `data/processed/market_data.csv` | **Yes** | Clean offline market dataset |
| `data/processed/features.csv` | **Yes** | Five-factor dataset |
| `models/checkpoints/v1_base/ensemble.joblib` | **Yes** | Frozen production ensemble |
| `models/v2_research/reliance_regime_classifier.joblib` | **Yes** | Frozen v2 regime classifier (research only) |
| `models/v2_research/reliance_quantile_estimator.joblib` | **Yes** | Frozen v2 quantile estimator |
| `data/raw/` | **No (Excluded)** | Excluded via `.gitignore`; reproducible via `src/data/ingestion.py` |

## Test Results on Fresh Clone
- **`pytest tests/ -v`:** **28 / 28 passed** (`18.68s`).
- **Streamlit `AppTest`:** Timed out once at `20s` on cold start; succeeded with `timeout=45` (`9` tabs, zero exceptions).
- **Offline Capability:** Verified 100% runnable without Yahoo Finance network access.

## Manual Steps for a New User
```powershell
git clone https://github.com/PAUL-OP/NEXUS.git
cd NEXUS
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest tests/ -v
streamlit run app.py
```
