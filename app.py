"""
app.py  -  Explainable Network-Based Parkinson's Disease Gene Prioritisation (Streamlit)

Implements the system architecture from the paper:
  INPUT (new gene query)  ->  NETWORK & FEATURES (7 features)  ->  PREDICTION MODEL (Random Forest)
  ->  DECISION & OUTPUT (score + class, rank & prioritise, SHAP)  ->  USER INTERFACE (this app)
  ->  RESEARCH OUTPUT (ranked candidate list, gene-level evidence, CSV / PDF export)

Run  `python build_data.py`  once (creates ./app_data), then:
    python -m streamlit run app.py
"""
import datetime
import io
import json
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    HAVE_PDF = True
except ImportError:                                   # PDF export is optional
    HAVE_PDF = False

HERE = Path(__file__).resolve().parent
D = HERE / "app_data"
ARCH_IMG = HERE / "assets" / "architecture.png"

st.set_page_config(page_title="Parkinson's Gene Prioritisation", page_icon="🧬", layout="wide")

NOTE = ("Scores are **ranking scores, not probabilities**. The list is for research "
        "prioritisation only. It is not evidence that a gene causes Parkinson's disease, "
        "and it must never be used for any decision about a patient.")


# ----------------------------------------------------------------------------- loading
@st.cache_resource
def load_model():
    rf = joblib.load(D / "random_forest.pkl")
    cols = joblib.load(D / "feature_columns.pkl")
    return rf, cols, shap.TreeExplainer(rf)


@st.cache_data
def load_tables():
    nf = pd.read_csv(D / "net_features.csv", index_col=0)
    cand = pd.read_csv(D / "candidates.csv", index_col=0)
    pinfo = pd.read_csv(D / "project_genes.csv")
    res = pd.read_csv(D / "model_comparison.csv")
    cms = pd.read_csv(D / "confusion_matrices.csv")
    rep = pd.read_csv(D / "repeats.csv")
    lc = pd.read_csv(D / "learning_curve.csv")
    edges = pd.read_csv(D / "edges.csv.gz")
    shap_imp = pd.read_csv(D / "shap_importance.csv", index_col=0).iloc[:, 0]
    ids = pd.read_csv(D / "gene_ids.csv")
    curves = json.loads((D / "curves.json").read_text())
    meta = json.loads((D / "metadata.json").read_text())
    return nf, cand, pinfo, res, cms, rep, lc, edges, shap_imp, ids, curves, meta


if not (D / "random_forest.pkl").exists():
    st.error("The folder app_data/ is missing. Run `python build_data.py` first.")
    st.stop()

rf, COLS, explainer = load_model()
(nf, cand, pinfo, results, cms, repeats, lcurve, edges,
 shap_imp, ids, curves, meta) = load_tables()
project_genes = set(pinfo["gene"])
ID_TO_GENE = dict(zip(ids["protein_id"].str.upper(), ids["gene"]))
GENE_INFO = ids.drop_duplicates("gene").set_index("gene")
ENTREZ_TO_GENE = {str(e): g for g, e in zip(pinfo["gene"], pinfo["entrez_id"])}


# ----------------------------------------------------------------------------- helpers
def resolve_gene(query):
    """Gene symbol, STRING protein ID (9606.ENSP...) or Entrez ID -> gene symbol."""
    q = query.strip().upper()
    if not q:
        return None
    if q in nf.index:
        return q
    if q in ID_TO_GENE and ID_TO_GENE[q] in nf.index:
        return ID_TO_GENE[q]
    if q.startswith("ENSP") and f"9606.{q}" in ID_TO_GENE:
        return ID_TO_GENE[f"9606.{q}"]
    if q in ENTREZ_TO_GENE and ENTREZ_TO_GENE[q] in nf.index:
        return ENTREZ_TO_GENE[q]
    return None


def model_input(genes):
    return np.log1p(nf.loc[genes, COLS].clip(lower=0))          # same transform as training


def shap_matrix(x):
    sv = explainer.shap_values(x)
    if isinstance(sv, list):
        sv = sv[1]
    elif getattr(sv, "ndim", 0) == 3:
        sv = sv[:, :, 1]
    return np.asarray(sv)


def score_gene(gene):
    x = model_input([gene])
    score = float(rf.predict_proba(x)[0, 1])
    cls = int(rf.predict(x)[0])
    sh = pd.Series(shap_matrix(x)[0], index=COLS)
    return score, cls, sh


@st.cache_data
def pd_links():
    """Every integrated-network link between a gene and a Parkinson's project gene."""
    a = edges[edges.target.isin(project_genes)][["source", "target", "weight"]]
    a.columns = ["gene", "pd_gene", "weight"]
    b = edges[edges.source.isin(project_genes)][["target", "source", "weight"]]
    b.columns = ["gene", "pd_gene", "weight"]
    out = pd.concat([a, b]).sort_values("weight", ascending=False)
    return out.drop_duplicates(["gene", "pd_gene"])


def pd_evidence(genes):
    """Per gene: number of project-gene neighbours and the strongest three."""
    L = pd_links()
    L = L[L.gene.isin(genes)]
    g = L.groupby("gene").agg(pd_neighbours=("pd_gene", "nunique"),
                              strongest_pd_neighbours=("pd_gene", lambda s: ", ".join(s.head(3))))
    return g.reindex(genes).fillna({"pd_neighbours": 0, "strongest_pd_neighbours": ""})


def neighbours_of(gene, network, n):
    e = edges if network.startswith("Integrated") else edges[edges.in_string]
    sub = e[(e.source == gene) | (e.target == gene)].copy()
    sub["neighbour"] = np.where(sub.source == gene, sub.target, sub.source)
    sub = sub.sort_values("weight", ascending=False).head(n)
    return sub[["neighbour", "weight", "in_string", "in_biogrid"]].reset_index(drop=True)


def build_graph(gene, network, n):
    e = edges if network.startswith("Integrated") else edges[edges.in_string]
    nb = neighbours_of(gene, network, n)
    nodes = set(nb["neighbour"]) | {gene}
    inner = e[e.source.isin(nodes) & e.target.isin(nodes)]
    G = nx.from_pandas_edgelist(inner, "source", "target", "weight")
    G.add_node(gene)
    return G


def gene_status(gene):
    if gene in project_genes:
        return "On the BioGRID Parkinson's project list (a positive training label)"
    if gene in cand.index:
        r = cand.loc[gene]
        return f"Candidate rank {int(r['rank'])} of {len(cand):,} (mean score {r['mean_score']:.3f})"
    return "Not ranked (too few scoring models)"


def shap_bar(sh, height=360):
    s = sh.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker_color=["#EF5350" if v > 0 else "#2196F3" for v in s.values]))
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=10, b=0),
                      xaxis_title="SHAP contribution (red raises the score, blue lowers it)")
    return fig


def build_pdf(title, paragraphs, tables, landscape_mode=False):
    buf = io.BytesIO()
    size = landscape(A4) if landscape_mode else A4
    doc = SimpleDocTemplate(buf, pagesize=size, leftMargin=28, rightMargin=28,
                            topMargin=28, bottomMargin=28, title=title)
    ss = getSampleStyleSheet()
    story = [Paragraph(title, ss["Title"])]
    for p in paragraphs:
        story += [Paragraph(p, ss["BodyText"]), Spacer(1, 6)]
    for heading, df in tables:
        story += [Spacer(1, 8), Paragraph(heading, ss["Heading3"])]
        data = [list(map(str, df.columns))] + df.astype(str).values.tolist()
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b57")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f8")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(t)
    doc.build(story)
    return buf.getvalue()


# ----------------------------------------------------------------------------- navigation
PAGES = ["Research dashboard", "Gene query", "Interactive gene network",
         "Candidate gene explorer", "Explainable AI", "Research output"]
page = st.sidebar.radio("Page", PAGES)
st.sidebar.warning(NOTE)
st.sidebar.caption(f"Model: Random Forest ({rf.n_estimators} trees, depth {rf.max_depth}, "
                   f"min leaf {rf.min_samples_leaf}) · BioGRID {meta['biogrid_release']} · "
                   f"STRING {meta['string_version']}")

# ============================================================================ 1. DASHBOARD
if page == "Research dashboard":
    st.title("Explainable network-based Parkinson's disease gene prioritisation")
    if ARCH_IMG.exists():
        with st.expander("System architecture", expanded=False):
            st.image(str(ARCH_IMG))

    c = st.columns(5)
    c[0].metric("Genes in STRING network", f"{meta['n_genes_string']:,}")
    c[1].metric("STRING interactions (score ≥ 400)", f"{meta['n_string_edges']:,}")
    c[2].metric("Integrated network edges", f"{meta['n_integrated_edges']:,}")
    c[3].metric("Project genes (positives)", f"{meta['n_positives']:,}")
    c[4].metric("Ranked candidate genes", f"{meta['n_candidates']:,}")

    st.subheader("Model performance on the test set")
    st.dataframe(results.round(3), hide_index=True)
    rfr = results[results.Model == "Random Forest"].iloc[0]
    st.caption(f"Best model: Random Forest (AUPRC {rfr.AUPRC:.3f} vs about "
               f"{meta['test_positives'] / meta['test_size']:.3f} for random ranking; test set of "
               f"{meta['test_size']} genes, {meta['test_positives']} positive). Repeated on 5 gene samples: "
               f"AUPRC {repeats.AUPRC.mean():.3f} ± {repeats.AUPRC.std():.3f}, "
               f"ROC-AUC {repeats.AUROC.mean():.3f} ± {repeats.AUROC.std():.3f}. "
               "Performance is modest and varies between samples.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Precision-recall curves**")
        fig = go.Figure()
        for name, cv in curves.items():
            fig.add_trace(go.Scatter(x=cv["pr_recall"], y=cv["pr_precision"], mode="lines", name=name))
        fig.update_layout(height=340, xaxis_title="Recall", yaxis_title="Precision",
                          margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig)
    with right:
        st.markdown("**ROC curves**")
        fig = go.Figure()
        for name, cv in curves.items():
            fig.add_trace(go.Scatter(x=cv["fpr"], y=cv["tpr"], mode="lines", name=name))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                 line=dict(dash="dash", color="grey")))
        fig.update_layout(height=340, xaxis_title="False positive rate",
                          yaxis_title="True positive rate", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig)

    st.subheader("Learning curves (AUPRC vs training size)")
    lc_long = lcurve.melt(id_vars=["Model", "Train size"], value_vars=["Train AUPRC", "CV AUPRC"],
                          var_name="Curve", value_name="AUPRC")
    fig = px.line(lc_long, x="Train size", y="AUPRC", color="Curve", facet_col="Model", markers=True)
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig)
    st.caption("Random Forest: training AUPRC is far above CV AUPRC (overfitting). "
               "Logistic Regression: both curves are low and close together (too simple for these features).")

    st.subheader("Top 20 candidate genes (mean of ten Random Forests)")
    top = cand.head(20).reset_index()
    fig = px.bar(top.iloc[::-1], x="mean_score", y="gene", orientation="h", error_x="std_score",
                 labels={"mean_score": "Mean ranking score", "gene": ""})
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig)
    st.caption("Top scores differ by less than their standard deviation, so the exact order "
               "should not be taken literally.")

    with st.expander("Responsible use and limitations"):
        st.markdown(
            "- A gene that is not on the BioGRID project list is **unlabelled**, not a confirmed negative.\n"
            "- Network features (degree, betweenness ...) partly reflect how much a gene has been studied "
            "(study bias), even after degree-matching the comparison genes.\n"
            "- There is **no independent validation** yet; candidates need literature checks and lab experiments.\n"
            "- Scores are ranking scores, not probabilities, and are never evidence of disease causation.\n"
            "- Only public gene and protein records are used; no patient data is stored.")

# ============================================================================ 2. GENE QUERY
elif page == "Gene query":
    st.title("Gene query")
    st.caption("Search by gene symbol (e.g. GPC1), STRING protein ID (9606.ENSP...) or Entrez gene ID.")
    q = st.text_input("Gene symbol / ID", value=str(cand.index[0]), key="q_gene")
    gene = resolve_gene(q)
    if not gene:
        st.error("Gene not found in the STRING network (16 project genes, mostly non-coding RNAs, "
                 "are not in STRING and cannot be scored).")
    else:
        score, cls, sh = score_gene(gene)
        info = GENE_INFO.loc[gene] if gene in GENE_INFO.index else None
        st.subheader(gene)
        if info is not None:
            st.write(str(info["annotation"]))
            st.caption(f"STRING protein: {info['protein_id']} · length {int(info['protein_size'])}")
        c = st.columns(3)
        c[0].metric("Random Forest ranking score", f"{score:.3f}")
        c[1].metric("Predicted class", "Project-like profile" if cls == 1 else "Not project-like")
        c[2].metric("Candidate rank", f"{int(cand.loc[gene, 'rank'])}" if gene in cand.index else "n/a")
        st.info(gene_status(gene))
        if gene in project_genes:
            st.caption("This gene was a training label, so its score is not an independent prediction.")

        left, right = st.columns(2)
        with left:
            st.markdown("**Network features**")
            st.dataframe(nf.loc[[gene], COLS].T.rename(columns={gene: "value"}).round(5))
        with right:
            st.markdown("**Why this score? (SHAP)**")
            st.plotly_chart(shap_bar(sh, 300))

        st.markdown("**Strongest network neighbours**")
        nw = st.radio("Network", ["STRING (score ≥ 400)", "Integrated (STRING + BioGRID)"],
                      horizontal=True, key="q_net")
        nb = neighbours_of(gene, nw, 15)
        nb["Parkinson's project gene"] = nb["neighbour"].isin(project_genes)
        st.dataframe(nb.rename(columns={"weight": "STRING confidence / BioGRID", "in_string": "in STRING",
                                        "in_biogrid": "in BioGRID"}), hide_index=True)
        ev = pd_evidence([gene])
        st.caption(f"Linked to {int(ev.loc[gene, 'pd_neighbours'])} Parkinson's project genes in the "
                   f"integrated network" + (f" (strongest: {ev.loc[gene, 'strongest_pd_neighbours']})."
                                            if ev.loc[gene, 'pd_neighbours'] else "."))

# ============================================================================ 3. NETWORK
elif page == "Interactive gene network":
    st.title("Interactive gene network")
    c1, c2, c3 = st.columns(3)
    gene = resolve_gene(c1.text_input("Gene symbol / ID", "SNCA", key="n_gene"))
    network = c2.selectbox("Network", ["STRING (score ≥ 400)", "Integrated (STRING + BioGRID)"])
    n_nb = c3.slider("Number of neighbours", 10, 80, 40)
    if not gene:
        st.error("Gene not found in the STRING network.")
    else:
        G = build_graph(gene, network, n_nb)
        pos = nx.spring_layout(G, seed=42, k=0.6, iterations=80)
        ex, ey = [], []
        for u, v in G.edges():
            ex += [pos[u][0], pos[v][0], None]
            ey += [pos[u][1], pos[v][1], None]
        edge_trace = go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.5, color="#aaa"),
                                hoverinfo="none")

        def colour(n):
            return "gold" if n == gene else ("#EF5350" if n in project_genes else "#2196F3")

        nodes = list(G.nodes())
        node_trace = go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
            text=[n if (n == gene or n in project_genes) else "" for n in nodes],
            textposition="top center",
            marker=dict(size=[10 + 3 * np.log1p(nf.degree.get(n, 1)) for n in nodes],
                        color=[colour(n) for n in nodes], line=dict(width=0.5, color="black")),
            hovertext=[f"{n}<br>degree: {nf.degree.get(n, 'NA')}" for n in nodes], hoverinfo="text")
        fig = go.Figure([edge_trace, node_trace])
        fig.update_layout(showlegend=False, height=650, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        st.plotly_chart(fig)
        n_pd = sum(1 for n in nodes if n in project_genes and n != gene)
        st.caption(f"{len(nodes)} genes, {G.number_of_edges()} links shown; {n_pd} Parkinson's project genes "
                   "among the neighbours. Gold = selected gene, red = project genes, blue = other genes. "
                   "Node size grows with degree.")

# ============================================================================ 4. EXPLORER
elif page == "Candidate gene explorer":
    st.title("Candidate gene explorer (rank & prioritise)")
    c1, c2, c3, c4 = st.columns(4)
    q = c1.text_input("Search gene").strip().upper()
    min_times = c2.slider("Minimum times scored", 1, 10, 1)
    min_deg = c3.number_input("Minimum degree", 0, int(cand.degree.max()), 0)
    sort_by = c4.selectbox("Sort by", ["rank", "mean_score", "std_score", "degree", "times_scored"])
    df = cand[(cand.times_scored >= min_times) & (cand.degree >= min_deg)]
    if q:
        df = df[df.index.str.contains(q)]
    df = df.sort_values(sort_by, ascending=(sort_by in ["rank", "std_score"]))
    st.write(f"{len(df):,} genes shown")
    st.dataframe(df.round(4), height=560)
    st.download_button("Download table (CSV)", df.round(4).to_csv().encode(), "candidates_filtered.csv",
                       "text/csv")
    st.caption("Mean score and standard deviation are over the Random Forests that scored the gene "
               "(a gene used for training one forest is scored only by the others).")

# ============================================================================ 5. XAI
elif page == "Explainable AI":
    st.title("Explainable AI (SHAP)")
    st.markdown("**Overall feature contribution** (mean |SHAP| on the test set)")
    fig = px.bar(shap_imp.sort_values(), orientation="h", labels={"value": "Mean |SHAP value|", "index": ""})
    fig.update_layout(showlegend=False, height=330, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig)

    st.markdown("**Explain individual genes**")
    c1, c2 = st.columns(2)
    g1 = resolve_gene(c1.text_input("Gene A", str(cand.index[0]), key="x_a"))
    g2 = resolve_gene(c2.text_input("Gene B (optional comparison)", str(cand.index[1]), key="x_b"))
    for col, g in [(c1, g1), (c2, g2)]:
        with col:
            if not g:
                st.error("Gene not found.")
                continue
            score, cls, sh = score_gene(g)
            st.metric(f"{g}: ranking score", f"{score:.3f}")
            st.plotly_chart(shap_bar(sh, 320), key=f"shap_{g}_{col is c1}")
    st.caption("SHAP describes how the trained Random Forest behaves; it does not show that a feature "
               "or gene has a biological role in Parkinson's disease. Degree, weighted degree, PageRank "
               "and core number are strongly correlated, so credit between them can be shared arbitrarily. "
               "These explanations are for the single evaluated forest, not the ten-forest average.")

# ============================================================================ 6. RESEARCH OUTPUT
else:
    st.title("Research output")
    st.caption("Ranked candidate list and gene-level evidence, ready to export.")
    st.subheader("Ranked candidate list")
    n_top = st.slider("Number of top candidates", 10, 200, 50, step=10)
    top = cand.head(n_top).copy()
    ev = pd_evidence(top.index.tolist())
    sh = pd.DataFrame(shap_matrix(model_input(top.index.tolist())), index=top.index, columns=COLS)
    out = top.join(ev)
    out["top_shap_feature"] = sh.idxmax(axis=1)
    out = out.round(4)
    st.dataframe(out, height=420)

    c1, c2 = st.columns(2)
    c1.download_button("Download ranked list (CSV)", out.to_csv().encode(),
                       f"top_{n_top}_candidates.csv", "text/csv")
    if HAVE_PDF:
        show = out.reset_index()[["rank", "gene", "mean_score", "std_score", "degree",
                                  "pd_neighbours", "strongest_pd_neighbours", "top_shap_feature"]]
        pdf = build_pdf(
            f"Top {n_top} Parkinson's disease candidate genes",
            [f"Generated {datetime.date.today().isoformat()} · Random Forest (mean of ten forests) · "
             f"BioGRID {meta['biogrid_release']}, STRING {meta['string_version']}.",
             "Scores are ranking scores, not probabilities. Genes are research candidates only; they are not "
             "confirmed disease genes and must not be used for patient decisions. Unlabelled genes are not "
             "confirmed negatives, and no independent validation has been performed."],
            [("Ranked candidates", show)], landscape_mode=True)
        c2.download_button("Download ranked list (PDF)", pdf, f"top_{n_top}_candidates.pdf", "application/pdf")
    else:
        c2.info("Install reportlab (pip install reportlab) to enable PDF export.")

    st.subheader("Gene-level evidence report")
    gene = resolve_gene(st.text_input("Gene symbol / ID", str(cand.index[0]), key="o_gene"))
    if not gene:
        st.error("Gene not found.")
    else:
        score, cls, shg = score_gene(gene)
        feat = nf.loc[[gene], COLS].T.rename(columns={gene: "value"}).round(5).reset_index()
        feat.columns = ["feature", "value"]
        feat["SHAP contribution"] = shg.values.round(4)
        nb = neighbours_of(gene, "Integrated (STRING + BioGRID)", 15)
        nb["weight"] = nb["weight"].round(3)
        nb["Parkinson's project gene"] = nb["neighbour"].isin(project_genes)
        st.write(f"**{gene}**: {gene_status(gene)} · ranking score {score:.3f} · "
                 f"predicted class: {'project-like' if cls else 'not project-like'}")
        st.dataframe(feat, hide_index=True)
        st.dataframe(nb, hide_index=True)
        c1, c2 = st.columns(2)
        rep_csv = feat.assign(gene=gene, ranking_score=round(score, 4))
        c1.download_button("Download gene evidence (CSV)", rep_csv.to_csv(index=False).encode(),
                           f"{gene}_evidence.csv", "text/csv")
        if HAVE_PDF:
            info = GENE_INFO.loc[gene] if gene in GENE_INFO.index else None
            paras = [f"Status: {gene_status(gene)}. Random Forest ranking score {score:.3f}; "
                     f"predicted class: {'project-like' if cls else 'not project-like'}.",
                     (str(info['annotation'])[:400] if info is not None else ""),
                     "Ranking scores are not probabilities. This report is for research prioritisation only "
                     "and does not show that the gene causes Parkinson's disease."]
            pdf1 = build_pdf(f"Gene evidence report: {gene}", paras,
                             [("Network features and SHAP contributions", feat),
                              ("Strongest neighbours (integrated network)", nb)])
            c2.download_button("Download gene evidence (PDF)", pdf1, f"{gene}_evidence.pdf", "application/pdf")
