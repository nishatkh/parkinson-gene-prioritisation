"""
build_data.py  -  Parkinson's Disease Gene Prioritisation (CIS313 / CIS313L)

Rebuilds the whole pipeline from the four raw BioGRID / STRING files and writes
everything the Streamlit app needs into ./app_data. No notebook is required.

    python build_data.py                 # raw files are read from ./data
    python build_data.py path/to/data    # or from another folder

The script is RESUMABLE: every slow step is cached in ./.build_cache, so if it is
interrupted you can simply run it again and it continues where it stopped.
Delete ./.build_cache to force a full rebuild.

Pipeline (same as the notebook):
  1 clean + map identifiers      4 degree-matched labelled dataset (792 genes)
  2 STRING / BioGRID networks    5 Logistic Regression + Random Forest (+ tuning)
  3 seven network features       6 repeats, learning curves, 10-forest candidate ranking, SHAP
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, learning_curve,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")      # hide harmless library warnings
RANDOM_STATE = 42
STRING_CUTOFF = 400

ap = argparse.ArgumentParser()
ap.add_argument("data", nargs="?", default="data", help="folder with the 4 raw files")
ap.add_argument("--out", default="app_data", help="output folder for the app")
args = ap.parse_args()

DATA = Path(args.data)
OUT = Path(args.out)
CACHE = Path(".build_cache")
OUT.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

FILES = {
    "biogrid": DATA / "BIOGRID-PROJECT-parkinsons_disease_project-INTERACTIONS-5.0.263.tab3.txt",
    "genes": DATA / "BIOGRID-PROJECT-parkinsons_disease_project-GENES-5.0.263.projectindex.txt",
    "info": DATA / "9606.protein.info.v12.5.txt",
    "links": DATA / "9606.protein.physical.links.v12.5.txt",
}
T0 = time.time()


def log(msg):
    print(f"[build {time.time() - T0:6.0f}s] {msg}", flush=True)


def cached(name, fn):
    """Run fn() once and keep the result on disk so a re-run can skip it."""
    path = CACHE / f"{name}.pkl"
    if path.exists():
        return joblib.load(path)
    value = fn()
    joblib.dump(value, path)
    return value


for key, f in FILES.items():
    if not f.exists():
        sys.exit(f"File not found: {f}\nPut the four raw data files in the '{DATA}' folder.")


# ======================================================================
# 1. Load, clean and map identifiers
# ======================================================================
def prepare():
    log("Reading raw files ...")
    biogrid = pd.read_csv(FILES["biogrid"], sep="\t", low_memory=False)
    project = pd.read_csv(FILES["genes"], sep="\t")
    info = pd.read_csv(FILES["info"], sep="\t")
    info.columns = ["protein_id", "gene", "protein_size", "annotation"]

    links = pd.read_csv(FILES["links"], sep=" ")
    if links.shape[1] == 1:                       # fallback: tab or other whitespace
        links = pd.read_csv(FILES["links"], sep=r"\s+")
    links.columns = links.columns.str.strip()
    links["combined_score"] = pd.to_numeric(links["combined_score"], errors="coerce")
    links = links.dropna(subset=["protein1", "protein2", "combined_score"])

    stats = {"biogrid_rows": len(biogrid), "string_links_raw": len(links),
             "string_proteins": len(info), "project_rows": len(project)}

    info["gene"] = info["gene"].astype(str).str.upper().str.strip()
    info = info.dropna(subset=["protein_id", "gene"]).drop_duplicates("protein_id")
    p2g = dict(zip(info["protein_id"], info["gene"]))
    links["gene_a"] = links["protein1"].map(p2g)
    links["gene_b"] = links["protein2"].map(p2g)

    # BioGRID: human physical interactions only
    human = (biogrid["Organism ID Interactor A"] == 9606) & (biogrid["Organism ID Interactor B"] == 9606)
    physical = biogrid["Experimental System Type"].astype(str).str.lower() == "physical"
    bg = biogrid.loc[human & physical, ["Official Symbol Interactor A",
                                        "Official Symbol Interactor B"]].copy()
    bg.columns = ["gene_a", "gene_b"]
    for c in ["gene_a", "gene_b"]:
        bg[c] = bg[c].astype(str).str.upper().str.strip()
    bg = bg[bg["gene_a"] != bg["gene_b"]].drop_duplicates()

    # project (positive) genes; two outdated symbols are updated
    project = project[project["ORGANISM ID"] == 9606].copy()
    rename = {"PARK2": "PRKN", "SEPT5": "SEPTIN5"}
    project["gene"] = (project["OFFICIAL SYMBOL"].astype(str).str.upper().str.strip()
                       .map(lambda g: rename.get(g, g)))
    project_info = project[["gene", "ENTREZ GENE ID", "INTERACTION COUNT", "CATEGORY VALUES"]].copy()
    project_info.columns = ["gene", "entrez_id", "biogrid_interaction_count", "category"]
    project_genes = sorted(set(project["gene"]))

    # STRING network edges (score >= cutoff)
    strong = links[links["combined_score"] >= STRING_CUTOFF].dropna(subset=["gene_a", "gene_b"])
    strong = strong[strong["gene_a"] != strong["gene_b"]].copy()
    strong["weight"] = strong["combined_score"] / 1000
    strong["pa"] = strong[["gene_a", "gene_b"]].min(axis=1)
    strong["pb"] = strong[["gene_a", "gene_b"]].max(axis=1)
    # sort on weight AND gene names so tied scores are ordered the same on every computer
    strong = (strong.sort_values(["weight", "pa", "pb"], ascending=[False, True, True])
              .drop_duplicates(["pa", "pb"]))
    strong = strong[["gene_a", "gene_b", "weight"]].reset_index(drop=True)

    return {"strong": strong, "biogrid_edges": bg.reset_index(drop=True),
            "project_genes": project_genes, "project_info": project_info,
            "protein_info": info[["protein_id", "gene", "protein_size", "annotation"]],
            "stats": stats}


prep = cached("prep", prepare)
project_genes = set(prep["project_genes"])
log(f"Prepared: {len(prep['strong']):,} STRING edges, {len(prep['biogrid_edges']):,} BioGRID pairs, "
    f"{len(project_genes)} project genes")

# ======================================================================
# 2. Networks
# ======================================================================
G_string = nx.from_pandas_edgelist(prep["strong"], "gene_a", "gene_b", edge_attr="weight")
bg = prep["biogrid_edges"].copy()
bg["weight"] = 1.0
G_biogrid = nx.from_pandas_edgelist(bg, "gene_a", "gene_b", edge_attr="weight")
log(f"STRING network {G_string.number_of_nodes():,} nodes / {G_string.number_of_edges():,} edges; "
    f"BioGRID network {G_biogrid.number_of_nodes():,} / {G_biogrid.number_of_edges():,}")

# ======================================================================
# 3. Seven network features (each cached separately because some are slow)
# ======================================================================
feature_fns = {
    "degree": lambda: dict(G_string.degree()),
    "weighted_degree": lambda: dict(G_string.degree(weight="weight")),
    "pagerank": lambda: nx.pagerank(G_string, weight="weight"),
    "core_number": lambda: nx.core_number(G_string),
    "avg_neighbor_degree": lambda: nx.average_neighbor_degree(G_string),
    "clustering": lambda: nx.clustering(G_string),
    "betweenness": lambda: nx.betweenness_centrality(G_string, k=100, seed=RANDOM_STATE),
}
feat_values = {}
for name, fn in feature_fns.items():
    log(f"Feature: {name}")
    feat_values[name] = cached(f"feat_{name}", fn)

order = ["degree", "weighted_degree", "clustering", "pagerank",
         "core_number", "avg_neighbor_degree", "betweenness"]
net_features = pd.DataFrame({k: feat_values[k] for k in order})
net_features = net_features.sort_index()           # fixed gene order -> reproducible sampling
net_features.index.name = "gene"
features = list(net_features.columns)
X_all = np.log1p(net_features.clip(lower=0))        # same transform as the notebook

# ======================================================================
# 4. Labels: positives and degree-matched unlabelled comparison genes
# ======================================================================
positives = sorted(set(net_features.index) & project_genes)
bins = pd.qcut(net_features["degree"], q=10, duplicates="drop")
positives_per_bin = bins[positives].value_counts()

neg_sets = {}
for seed in range(10):
    rng = np.random.RandomState(seed)
    negs = []
    for b, n in positives_per_bin.items():
        if n == 0:
            continue
        pool = bins[(bins == b) & (~bins.index.isin(positives))].index.tolist()
        take = min(len(pool), n * 5)
        if take > 0:
            negs.extend(rng.choice(pool, size=take, replace=False).tolist())
    neg_sets[seed] = sorted(set(negs))
log(f"{len(positives)} positive genes, {len(neg_sets[0])} comparison genes in sample 0")

genes0 = positives + neg_sets[0]
y = pd.Series([1] * len(positives) + [0] * len(neg_sets[0]), index=genes0)
X = X_all.loc[genes0]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ======================================================================
# 5. Main models: Logistic Regression, Random Forest, degree-only baseline
# ======================================================================
def train_main():
    log("Tuning Logistic Regression ...")
    lr_search = GridSearchCV(
        Pipeline([("scaler", StandardScaler()),
                  ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        param_grid={"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="average_precision", cv=cv)
    lr_search.fit(X_train, y_train)

    log("Tuning Random Forest (18 settings x 5 folds) ...")
    rf_search = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        param_grid={"n_estimators": [200, 400], "max_depth": [3, 5, 8],
                    "min_samples_leaf": [5, 10, 20]},
        scoring="average_precision", cv=cv)
    rf_search.fit(X_train, y_train)

    base = Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(class_weight="balanced"))])
    base.fit(X_train[["degree"]], y_train)
    return {"lr": lr_search, "rf": rf_search, "base": base}


main = cached("main_models", train_main)
lr_model, rf_model, base_model = main["lr"].best_estimator_, main["rf"].best_estimator_, main["base"]
log(f"Best LR {main['lr'].best_params_} | best RF {main['rf'].best_params_}")

models_for_eval = [("Degree only", base_model, ["degree"]),
                   ("Logistic Regression", lr_model, features),
                   ("Random Forest", rf_model, features)]
rows, cm_rows, curves = [], [], {}
for name, model, cols in models_for_eval:
    pred = model.predict(X_test[cols])
    prob = model.predict_proba(X_test[cols])[:, 1]
    rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred, zero_division=0),
                 "Recall": recall_score(y_test, pred, zero_division=0),
                 "F1": f1_score(y_test, pred, zero_division=0),
                 "MCC": matthews_corrcoef(y_test, pred),
                 "AUROC": roc_auc_score(y_test, prob),
                 "AUPRC": average_precision_score(y_test, prob)})
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    cm_rows.append({"Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    p, r, _ = precision_recall_curve(y_test, prob)
    fpr, tpr, _ = roc_curve(y_test, prob)
    curves[name] = {"pr_precision": p.tolist(), "pr_recall": r.tolist(),
                    "fpr": fpr.tolist(), "tpr": tpr.tolist()}
results = pd.DataFrame(rows)
print(results.round(3).to_string(index=False), flush=True)

# SHAP importance for the evaluated Random Forest
explainer = shap.TreeExplainer(rf_model)
sv = explainer.shap_values(X_test)
if isinstance(sv, list):
    sv = sv[1]
elif getattr(sv, "ndim", 0) == 3:
    sv = sv[:, :, 1]
shap_importance = pd.Series(np.abs(sv).mean(axis=0), index=features, name="mean_abs_shap")


# ======================================================================
# 6. Repeats, learning curves, 10-forest candidate ranking
# ======================================================================
def fit_tuned_rf(Xtr, ytr, seed):
    n_splits = min(5, int(ytr.value_counts().min()))
    inner = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    s = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1),
        param_grid={"n_estimators": [200, 400], "max_depth": [3, 5], "min_samples_leaf": [5, 10]},
        scoring="average_precision", cv=inner)
    s.fit(Xtr, ytr)
    return s.best_estimator_, s.best_params_, s.best_score_


def one_repeat(seed):
    g = positives + neg_sets[seed]
    lab = pd.Series([1] * len(positives) + [0] * len(neg_sets[seed]), index=g)
    Xtr, Xte, ytr, yte = train_test_split(X_all.loc[g], lab, test_size=0.2,
                                          random_state=seed, stratify=lab)
    m, bp, cvs = fit_tuned_rf(Xtr, ytr, seed)
    p = m.predict_proba(Xte)[:, 1]
    return [seed, average_precision_score(yte, p), roc_auc_score(yte, p), cvs, str(bp)]


rep_rows = []
for seed in range(5):
    log(f"Repeat {seed + 1}/5")
    rep_rows.append(cached(f"repeat_{seed}", lambda s=seed: one_repeat(s)))
repeats = pd.DataFrame(rep_rows, columns=["Seed", "AUPRC", "AUROC", "CV AUPRC", "Best parameters"])


def learning():
    out = []
    for name, model in [("Logistic Regression", lr_model), ("Random Forest", rf_model)]:
        sizes, tr, va = learning_curve(model, X_train, y_train, cv=cv, scoring="average_precision",
                                       train_sizes=np.linspace(0.2, 1.0, 6), shuffle=True,
                                       random_state=RANDOM_STATE)
        for i, s in enumerate(sizes):
            out.append({"Model": name, "Train size": int(s), "Train AUPRC": tr[i].mean(),
                        "CV AUPRC": va[i].mean(), "CV std": va[i].std()})
    return pd.DataFrame(out)


log("Learning curves ...")
learning_df = cached("learning", learning)


def one_ranking(seed):
    tg = positives + neg_sets[seed]
    lab = pd.Series([1] * len(positives) + [0] * len(neg_sets[seed]), index=tg)
    m, _, _ = fit_tuned_rf(X_all.loc[tg], lab, seed + 200)
    others = net_features.index.difference(tg)
    return pd.Series(m.predict_proba(X_all.loc[others])[:, 1], index=others)


scores = pd.DataFrame(np.nan, index=net_features.index, columns=range(10))
for seed in range(10):
    log(f"Candidate ranking forest {seed + 1}/10")
    scores[seed] = cached(f"rank_{seed}", lambda s=seed: one_ranking(s))

candidates = pd.DataFrame({"mean_score": scores.mean(axis=1), "std_score": scores.std(axis=1),
                           "times_scored": scores.notna().sum(axis=1),
                           "degree": net_features["degree"]})
candidates = candidates[~candidates.index.isin(project_genes)].dropna(subset=["mean_score"])
candidates = candidates.sort_values("mean_score", ascending=False)
candidates.insert(0, "rank", range(1, len(candidates) + 1))
candidates.index.name = "gene"

# ======================================================================
# 7. Save everything for the app
# ======================================================================
log("Saving app_data ...")
joblib.dump(rf_model, OUT / "random_forest.pkl")
joblib.dump(lr_model, OUT / "logistic_regression.pkl")
joblib.dump(features, OUT / "feature_columns.pkl")

net_features.to_csv(OUT / "net_features.csv")
candidates.to_csv(OUT / "candidates.csv")
prep["project_info"].to_csv(OUT / "project_genes.csv", index=False)
results.round(4).to_csv(OUT / "model_comparison.csv", index=False)
pd.DataFrame(cm_rows).to_csv(OUT / "confusion_matrices.csv", index=False)
repeats.round(4).to_csv(OUT / "repeats.csv", index=False)
learning_df.round(4).to_csv(OUT / "learning_curve.csv", index=False)
shap_importance.to_csv(OUT / "shap_importance.csv")
prep["protein_info"].to_csv(OUT / "gene_ids.csv", index=False)
(OUT / "curves.json").write_text(json.dumps(curves))

# integrated (STRING + BioGRID) edge table with the source of each edge
str_pairs = {frozenset(e) for e in G_string.edges()}
bio_pairs = {frozenset(e) for e in G_biogrid.edges()}
rows = []
for u, v in set(map(tuple, map(sorted, list(G_string.edges()) + list(G_biogrid.edges())))):
    k = frozenset((u, v))
    w = max(G_string[u][v]["weight"] if k in str_pairs else 0,
            G_biogrid[u][v]["weight"] if k in bio_pairs else 0)
    rows.append((u, v, w, k in str_pairs, k in bio_pairs))
edges = pd.DataFrame(rows, columns=["source", "target", "weight", "in_string", "in_biogrid"])
edges.to_csv(OUT / "edges.csv.gz", index=False)

meta = {"scikit_learn": sklearn.__version__, "networkx": nx.__version__,
        "random_state": RANDOM_STATE, "string_cutoff": STRING_CUTOFF,
        "biogrid_release": "5.0.263", "string_version": "v12.5",
        "n_genes_string": int(G_string.number_of_nodes()),
        "n_string_edges": int(G_string.number_of_edges()),
        "n_integrated_nodes": int(len(set(edges.source) | set(edges.target))),
        "n_integrated_edges": int(len(edges)),
        "n_project_genes": len(project_genes), "n_positives": len(positives),
        "n_comparison_genes": len(neg_sets[0]), "n_candidates": int(len(candidates)),
        "test_size": int(len(y_test)), "test_positives": int(y_test.sum()),
        "rf_best_params": main["rf"].best_params_, "lr_best_params": main["lr"].best_params_,
        "raw_stats": prep["stats"]}
(OUT / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
log("DONE. Next:  python -m streamlit run app.py")
