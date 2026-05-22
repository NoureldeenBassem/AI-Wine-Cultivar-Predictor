"""
Streamlit Web App — Data Classification Using AI
Decode Labs · Project 2 · AI Internship Program

Run with:
    streamlit run src/app.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import shap
import os, sys, io, base64

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, roc_auc_score
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Decode Labs · AI Classifier",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .block-container { padding: 2rem 3rem; max-width: 1400px; }

    h1, h2, h3 { font-family: 'JetBrains Mono', monospace !important; color: #58a6ff !important; }
    .stMetric { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 1rem; }
    .stMetric label { color: #8b949e !important; font-size: 0.8rem !important; }
    .stMetric [data-testid="metric-container"] > div { color: #58a6ff !important; }

    .card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .badge {
        display: inline-block;
        background: #1f6feb;
        color: #cae8ff;
        font-size: 0.72rem;
        padding: 2px 10px;
        border-radius: 20px;
        font-family: 'JetBrains Mono', monospace;
        margin-right: 4px;
    }
    .badge-green { background: #1a7f37; color: #aff5b4; }
    .badge-purple { background: #3d1f6b; color: #d2a8ff; }
    .prediction-box {
        background: linear-gradient(135deg, #0d4a1f 0%, #0d1117 100%);
        border: 1.5px solid #3fb950;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        text-align: center;
        margin-top: 1rem;
    }
    .prediction-label { font-size: 1.8rem; font-weight: 700; color: #3fb950; font-family: 'JetBrains Mono', monospace; }
    .stButton > button {
        background: #1f6feb;
        color: #fff;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.9rem;
        transition: all 0.2s;
    }
    .stButton > button:hover { background: #388bfd; transform: translateY(-1px); }
    .stSlider > div { color: #c9d1d9 !important; }
    [data-testid="stSidebar"] { background-color: #161b22 !important; border-right: 1px solid #30363d; }
    .stSelectbox > div > div { background: #161b22; border: 1px solid #30363d; border-radius: 8px; }
    footer { visibility: hidden; }
    .stProgress > div > div { background-color: #1f6feb !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA & MODEL (cached)
# ─────────────────────────────────────────────

@st.cache_data
def get_data():
    raw = load_wine(as_frame=True)
    df  = raw.frame.copy()
    df["target_name"] = df["target"].map(dict(enumerate(raw.target_names)))
    X   = df.drop(columns=["target", "target_name"])
    y   = df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return df, X, y, X_tr, X_te, y_tr, y_te, raw.target_names, list(X.columns)


@st.cache_resource
def train_all_models(X_tr, y_tr):
    scaler  = StandardScaler()
    models  = {
        "🌲 Random Forest":          RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "⚡ Gradient Boosting":      GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
        "🔵 Support Vector Machine": SVC(kernel="rbf", C=1.5, probability=True, random_state=42),
        "📈 Logistic Regression":    LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    }
    pipes = {}
    for name, m in models.items():
        pipe = Pipeline([("scaler", scaler), ("clf", m)])
        pipe.fit(X_tr, y_tr)
        pipes[name] = pipe
    return pipes


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🍷 Decode Labs")
    st.markdown('<span class="badge">Project 2</span><span class="badge badge-green">AI Intern</span>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### ⚙️ Settings")

    df, X, y, X_tr, X_te, y_tr, y_te, target_names, feat_names = get_data()
    pipelines = train_all_models(X_tr, y_tr)

    chosen_model = st.selectbox("Classification Model", list(pipelines.keys()), index=0)
    show_shap    = st.checkbox("Show SHAP Explanation", value=True)

    st.markdown("---")
    st.markdown("### 📊 Dataset Info")
    st.markdown(f"**Samples:** {len(df)}")
    st.markdown(f"**Features:** {len(feat_names)}")
    st.markdown(f"**Classes:** {', '.join(target_names)}")
    st.markdown("---")
    st.caption("Built with scikit-learn · SHAP · MLflow · Streamlit")
    st.markdown("---")
    st.markdown("👨‍💻 **Made by Noureldin Bassem**")


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────

st.markdown("""
<h1 style='font-size:2rem; margin-bottom:0'>🍷 Data Classification Using AI</h1>
<p style='color:#8b949e; font-family:JetBrains Mono, monospace; font-size:0.85rem; margin-top:4px'>
Decode Labs · Project 2 · AI Internship Program · Multi-Model Wine Cultivar Classifier <br> 
<span style='color:#58a6ff'>Made by Noureldin Bassem</span>
</p>
""", unsafe_allow_html=True)
st.markdown("---")


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs(["🎯 Live Predictor", "📊 Model Evaluation", "🔬 SHAP Explainability", "📂 Dataset Explorer"])


# ── TAB 1: LIVE PREDICTOR ───────────────────────────────────────
with tab1:
    st.markdown("### 🎯 Live Wine Cultivar Prediction")
    st.markdown("Adjust the chemical features below and click **Predict** to classify the wine sample in real time.")

    feature_defaults = dict(df[feat_names].mean())
    feature_mins     = dict(df[feat_names].min())
    feature_maxs     = dict(df[feat_names].max())

    cols_per_row = 3
    feat_values  = {}
    feat_groups  = [feat_names[i:i+cols_per_row] for i in range(0, len(feat_names), cols_per_row)]

    for group in feat_groups:
        cols = st.columns(len(group))
        for col, feat in zip(cols, group):
            with col:
                feat_values[feat] = st.slider(
                    feat.replace("_", " ").title(),
                    min_value=float(round(feature_mins[feat], 2)),
                    max_value=float(round(feature_maxs[feat], 2)),
                    value=float(round(feature_defaults[feat], 2)),
                    step=float(round((feature_maxs[feat] - feature_mins[feat]) / 100, 4)),
                    key=f"slider_{feat}",
                )

    if st.button("⚡ Predict Wine Class"):
        pipe      = pipelines[chosen_model]
        input_df  = pd.DataFrame([feat_values])
        pred      = pipe.predict(input_df)[0]
        proba     = pipe.predict_proba(input_df)[0]
        class_name = target_names[pred]

        st.markdown(f"""
        <div class="prediction-box">
            <div style="color:#8b949e; font-size:0.85rem; margin-bottom:0.5rem">PREDICTED CLASS</div>
            <div class="prediction-label">🍷 {class_name.upper()}</div>
            <div style="color:#8b949e; font-size:0.8rem; margin-top:0.5rem">{chosen_model}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("##### Class Probabilities")
        prob_cols = st.columns(3)
        colors_map = ["#58a6ff", "#3fb950", "#f78166"]
        for i, (col, cls, prob) in enumerate(zip(prob_cols, target_names, proba)):
            col.metric(label=cls, value=f"{prob*100:.1f}%")


# ── TAB 2: MODEL EVALUATION ─────────────────────────────────────
with tab2:
    st.markdown("### 📊 Model Evaluation Dashboard")
    pipe   = pipelines[chosen_model]
    y_pred = pipe.predict(X_te)
    y_prob = pipe.predict_proba(X_te)
    acc    = accuracy_score(y_te, y_pred)
    auc    = roc_auc_score(y_te, y_prob, multi_class="ovr", average="macro")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy",  f"{acc*100:.2f}%")
    m2.metric("ROC-AUC (macro)",f"{auc:.4f}")
    m3.metric("Test Samples",   str(len(y_te)))
    m4.metric("Model",          chosen_model.split(" ", 1)[1])

    st.markdown("---")
    lcol, rcol = st.columns([1, 1])

    with lcol:
        st.markdown("##### Confusion Matrix")
        cm   = confusion_matrix(y_te, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4), facecolor="#161b22")
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=target_names, yticklabels=target_names,
                    linewidths=0.5, linecolor="#0d1117", cbar=False)
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e")
        ax.set_xlabel("Predicted", color="#8b949e")
        ax.set_ylabel("Actual",    color="#8b949e")
        for spine in ax.spines.values(): spine.set_color("#30363d")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with rcol:
        st.markdown("##### All Models — Accuracy Comparison")
        model_names  = [n.split(" ", 1)[1] for n in pipelines.keys()]
        model_accs   = [accuracy_score(y_te, p.predict(X_te)) for p in pipelines.values()]
        fig, ax = plt.subplots(figsize=(5, 4), facecolor="#161b22")
        accent  = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff"]
        bars    = ax.barh(model_names, model_accs, color=accent, height=0.5, edgecolor="none")
        ax.set_xlim(0.85, 1.01)
        ax.set_facecolor("#161b22")
        for bar, acc_ in zip(bars, model_accs):
            ax.text(acc_ + 0.001, bar.get_y() + bar.get_height()/2,
                    f"{acc_:.4f}", va="center", fontsize=9, color="#c9d1d9")
        ax.tick_params(colors="#8b949e")
        ax.set_xlabel("Test Accuracy", color="#8b949e")
        for spine in ax.spines.values(): spine.set_color("#30363d")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("##### Classification Report")
    report_str = classification_report(y_te, y_pred, target_names=target_names, digits=4)
    st.code(report_str, language="text")


# ── TAB 3: SHAP ──────────────────────────────────────────────────
with tab3:
    st.markdown("### 🔬 SHAP Explainability")
    st.markdown("SHAP (SHapley Additive exPlanations) reveals **which features drive each prediction** — the gold standard for ML interpretability.")

    if show_shap:
        with st.spinner("Computing SHAP values..."):
            pipe    = pipelines["🌲 Random Forest"]   # TreeExplainer always fast
            model   = pipe.named_steps["clf"]
            scaler  = pipe.named_steps["scaler"]
            X_tr_sc = pd.DataFrame(scaler.transform(X_tr), columns=feat_names)

            # 1. Initialize the Explainer
            explainer = shap.TreeExplainer(model)
            
            # 2. Compute SHAP values
            shap_vals = explainer.shap_values(X_tr_sc)
            
            # 3. Bulletproof extraction for Class 0
            if isinstance(shap_vals, list):
                # Older SHAP version: List of arrays
                sv0 = shap_vals[0]
            else:
                # Newer SHAP versions: Can be an array or an Explanation object
                if hasattr(shap_vals, "values"):
                    shap_vals = shap_vals.values
                
                # Check if it's 3D (samples, features, classes)
                if len(shap_vals.shape) == 3:
                    sv0 = shap_vals[:, :, 0] # Extract Class 0
                else:
                    sv0 = shap_vals        # Fallback for older SHAP versions

        lcol, rcol = st.columns(2)

        with lcol:
            st.markdown("##### Mean |SHAP| — Global Importance")
            mean_abs = np.abs(sv0).mean(axis=0)
            imp = pd.Series(mean_abs, index=feat_names).sort_values(ascending=True)
            fig, ax = plt.subplots(figsize=(6, 5), facecolor="#161b22")
            colors  = ["#58a6ff" if v >= imp.quantile(0.75) else "#d2a8ff" for v in imp]
            ax.barh(imp.index, imp.values, color=colors, edgecolor="none", height=0.6)
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#8b949e", labelsize=8)
            ax.set_xlabel("Mean |SHAP|", color="#8b949e")
            for spine in ax.spines.values(): spine.set_color("#30363d")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with rcol:
            st.markdown("##### SHAP Beeswarm (Class 0)")
            fig, ax = plt.subplots(figsize=(6, 5), facecolor="#161b22")
            shap.summary_plot(sv0, X_tr_sc, plot_type="dot", show=False, max_display=10)
            fig = plt.gcf()
            fig.patch.set_facecolor("#161b22")
            for ax_ in fig.axes:
                ax_.set_facecolor("#161b22")
                ax_.tick_params(colors="#8b949e", labelsize=8)
            st.pyplot(fig, use_container_width=True)
            plt.close()

        st.markdown("##### SHAP Waterfall — Single Sample Explanation (Sample 0, Class 0)")
        exp = shap.Explanation(
            values        = sv0[0],
            base_values   = explainer.expected_value[0],
            data          = X_tr_sc.iloc[0].values,
            feature_names = feat_names,
        )
        fig, ax = plt.subplots(figsize=(10, 5), facecolor="#161b22")
        shap.waterfall_plot(exp, show=False, max_display=13)
        fig = plt.gcf()
        fig.patch.set_facecolor("#161b22")
        for ax_ in fig.axes:
            ax_.set_facecolor("#161b22")
            ax_.tick_params(colors="#8b949e", labelsize=8)
        st.pyplot(fig, use_container_width=True)
        plt.close()

        top5 = pd.Series(np.abs(sv0).mean(axis=0), index=feat_names).sort_values(ascending=False).head(5)
        st.markdown("##### Top 5 Features by Mean |SHAP|")
        st.dataframe(
            top5.reset_index().rename(columns={"index": "Feature", 0: "Mean |SHAP|"}).style
                .format({"Mean |SHAP|": "{:.4f}"})
                .background_gradient(cmap="Blues"),
            use_container_width=True,
        )
    else:
        st.info("Enable 'Show SHAP Explanation' in the sidebar to load this section.")


# ── TAB 4: DATASET EXPLORER ──────────────────────────────────────
with tab4:
    st.markdown("### 📂 Dataset Explorer — UCI Wine Recognition")

    st.markdown("##### Sample Data (first 10 rows)")
    st.dataframe(df.head(10).style.background_gradient(cmap="Blues", subset=feat_names[:5]), use_container_width=True)

    st.markdown("---")
    lcol, rcol = st.columns(2)

    with lcol:
        st.markdown("##### Class Distribution")
        dist = df["target_name"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4), facecolor="#161b22")
        ax.bar(dist.index, dist.values, color=["#58a6ff", "#3fb950", "#f78166"], edgecolor="none", width=0.5)
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e")
        for spine in ax.spines.values(): spine.set_color("#30363d")
        ax.set_ylabel("Count", color="#8b949e")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with rcol:
        st.markdown("##### Feature Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(6, 5), facecolor="#161b22")
        import seaborn as sns
        corr = df[feat_names].corr()
        sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, linewidths=0.3,
                    linecolor="#0d1117", cbar=True, annot=False)
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e", labelsize=7)
        for spine in ax.spines.values(): spine.set_color("#30363d")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("##### Descriptive Statistics")
    st.dataframe(df[feat_names].describe().style.format("{:.3f}").background_gradient(cmap="Blues"), use_container_width=True)
