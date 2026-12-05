# Explainable Network-Based Parkinson's Disease Gene Prioritisation (CIS313 / CIS313L)

A working system that follows the architecture in `assets/architecture.png`:

| Architecture block | Where it lives |
|---|---|
| INPUT: STRING links, BioGRID gene list + interactions, new gene query | `data/` (raw files), **Gene query** page |
| PREPROCESSING: ID mapping, human physical links, remove duplicates / self-loops, STRING filter (score >= 400, weight = score/1000) | `build_data.py` (step 1-2) |
| NETWORK & FEATURES: STRING PPI network (17,828 genes, 430,638 edges) + 7 features | `build_data.py` (step 3) |
| PREDICTION MODEL: Random Forest (balanced class weights) | `app_data/random_forest.pkl` |
| DECISION & OUTPUT: score + predicted class, rank & prioritise, SHAP | **Gene query**, **Candidate gene explorer**, **Explainable AI** |
| USER INTERFACE: researcher dashboard | `app.py` (Streamlit), 6 pages |
| RESEARCH OUTPUT: ranked candidate list, gene-level evidence, CSV / PDF export | **Research output** page |

## Folder contents
```
app.py                  the interface (Streamlit)
build_data.py           rebuilds everything from data/ into app_data/ (no notebook needed)
app_data/               ready-made output of build_data.py (models, tables, ranking)
data/                   the 4 raw BioGRID / STRING files
assets/architecture.png architecture figure
reference_notebook_model/random_forest_from_notebook.pkl   your original notebook model (reference only)
requirements.txt, run_app.bat, run_app.sh
```

## Run it (step by step)
1. Install Python 3.10-3.12 (tick "Add Python to PATH" on Windows).
2. Open a terminal in this folder and run: `pip install -r requirements.txt`
3. Start the interface: `python -m streamlit run app.py`  (or double-click `run_app.bat`).
   `app_data/` is already included, so this works immediately.
4. Optional, to rebuild everything from the raw files (about 5-10 minutes): `python build_data.py`
   It is resumable: if interrupted, run it again. Delete `.build_cache/` to force a full rebuild.

## The 6 pages
1. **Research dashboard** - counts, model comparison, PR/ROC curves, learning curves, top-20 candidates, responsible-use notes.
2. **Gene query** - symbol / STRING ID / Entrez ID -> features, ranking score, predicted class, rank, SHAP, strongest neighbours.
3. **Interactive gene network** - STRING or integrated network around a gene; project genes highlighted in red.
4. **Candidate gene explorer** - search, filter and sort all ranked genes; CSV download.
5. **Explainable AI** - global SHAP importance and local SHAP for two genes side by side.
6. **Research output** - top-N ranked list with gene-level evidence (links to Parkinson's project genes, top SHAP feature) as CSV / PDF, plus a one-gene evidence report as CSV / PDF.

## Important notes
- **Scores are ranking scores, not probabilities.** The list is for research prioritisation only, never for decisions about patients.
- **The numbers in `app_data/` come from a fresh deterministic re-run** (genes sorted, tied STRING scores ordered by name), so they can differ slightly from your notebook, whose tie order depended on the computer it ran on. The network sizes, 132 positives and 660 comparison genes match the report. Compare `app_data/model_comparison.csv` with Table 9 before quoting numbers.
- The models were saved with scikit-learn 1.6.1 (pinned in requirements.txt, same as Kaggle). If you use another version, run `python build_data.py` to regenerate them.
- No independent validation has been run and unlabelled genes are not confirmed negatives (see the report, Q10-Q11).
