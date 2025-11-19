# RecSys — MovieLens Implicit ALS Recommender

A production-style recommender built on MovieLens 100K with implicit feedback, leave-last-out evaluation, and ready-to-use artifacts. Includes training, evaluation, and a CLI demo for top-N recommendations.

## Highlights
- **End-to-end pipeline:** download → preprocess → leave-last-out split → train implicit ALS → compute Recall@10/NDCG@10 → save artifacts.
- **Portfolio-ready assets:** pickled model (`als_model.pkl`), user/item maps, item titles, metrics JSON.
- **Fast demo CLI:** `python recommend.py --user-id 42` prints top movies for that user.
- **Extensible:** swap in BPR/LightFM, add re-rankers, or wrap with FastAPI for serving.

## Results (default config)
- `Recall@10`: **0.1283**
- `NDCG@10`: **0.0689**
- Artifacts saved under `artifacts/`.

## Quickstart
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # PowerShell on Windows
pip install -r requirements.txt

# Train & evaluate (downloads MovieLens 100K to ./data if missing)
python train.py

# Get recommendations for a MovieLens user id (e.g., 42)
python recommend.py --user-id 42
```

## Repository layout
- `train.py` — runs the full pipeline and writes artifacts.
- `recommend.py` — loads artifacts and prints top-N recs for a user.
- `src/data_prep.py` — download/load MovieLens, encode ids, build sparse matrices.
- `src/models.py` — implicit ALS training, recommend wrapper, save/load helpers.
- `src/eval.py` — Recall@K, NDCG@K.
- `artifacts/` — precomputed model, mappings, and metrics from the latest run.

## Implementation notes
- **Split:** leave-last-out per user (timestamp order) to approximate next-item prediction.
- **Implicit feedback:** ratings are log-scaled to confidence then scaled by `alpha` (default 40).
- **Filtering:** during eval we filter previously seen items from recs.
- **Threading:** implicit emits OpenBLAS thread warnings; set `OPENBLAS_NUM_THREADS=1` if you see contention.

## Ideas for next iterations
1) Add a FastAPI/Streamlit UI to browse recs and capture feedback.  
2) Add re-ranking (e.g., LightGBM) over ALS candidates with side features (genres).  
3) Add experiment tracking (Weights & Biases/MLflow) in `train.py`.  
4) Swap in session-based models for sequence-aware recs.
