import os
import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# Optional imports for exact Random Forest + live TreeSHAP inference
try:
    import joblib
except ImportError:
    joblib = None

try:
    import shap
except ImportError:
    shap = None

# =============================================================================
# 1. PAGE CONFIGURATION & CUSTOM MEDICAL-JOURNAL STYLING
# =============================================================================
st.set_page_config(
    page_title="RARP Positive Surgical Margin Risk Calculator",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #0F172A;
        }
        .stApp {
            background-color: #F8FAFC;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }

        /* Style native Streamlit bordered containers as sleek white cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            padding: 0.45rem 0.65rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.75rem;
        }

        /* Hero Banner */
        .hero-card {
            background: linear-gradient(135deg, #0F294A 0%, #163E6C 60%, #0F5C6E 100%);
            border-radius: 16px;
            padding: 1.75rem 2.1rem;
            color: #FFFFFF;
            margin-bottom: 1.15rem;
            box-shadow: 0 10px 28px rgba(15, 41, 74, 0.14);
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.7rem;
        }
        .badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }
        .badge-ruo {
            background-color: rgba(251, 191, 36, 0.22);
            color: #FDE68A;
            border: 1px solid rgba(251, 191, 36, 0.45);
        }
        .badge-info {
            background-color: rgba(255, 255, 255, 0.14);
            color: #E2E8F0;
            border: 1px solid rgba(255, 255, 255, 0.22);
        }
        .hero-title {
            font-size: 1.72rem;
            font-weight: 700;
            line-height: 1.25;
            margin: 0 0 0.45rem 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            line-height: 1.52;
            color: #CBD5E1;
            margin: 0;
            max-width: 920px;
        }

        /* Card Section Header */
        .section-header {
            font-size: 0.88rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #0F5C6E;
            margin-bottom: 0.65rem;
            padding-bottom: 0.4rem;
            border-bottom: 1px solid #E2E8F0;
        }

        /* Risk Callout Boxes */
        .risk-box {
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            margin-top: 0.5rem;
            border-left: 5px solid;
        }
        .risk-low {
            background-color: #F0FDF4;
            border-color: #15803D;
            color: #14532D;
        }
        .risk-mod {
            background-color: #FFFBEB;
            border-color: #D97706;
            color: #78350F;
        }
        .risk-high {
            background-color: #FEF2F2;
            border-color: #DC2626;
            color: #7F1D1D;
        }
        .risk-title {
            font-size: 1.04rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .risk-body {
            font-size: 0.90rem;
            line-height: 1.55;
            margin: 0;
        }

        /* KPI Strip */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.75rem;
            margin-bottom: 1rem;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        }
        .kpi-label {
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .kpi-val {
            font-size: 1.24rem;
            font-weight: 700;
            color: #0F294A;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 0.15rem;
        }

        /* Footer Disclaimer */
        .footer-note {
            font-size: 0.83rem;
            color: #475569;
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.2rem;
            line-height: 1.55;
            margin-top: 1.15rem;
        }

        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px 10px 0 0;
            padding: 0.5rem 1.1rem;
            font-weight: 600;
            color: #334155;
        }
        .stTabs [aria-selected="true"] {
            color: #0F294A !important;
            border-bottom: 2px solid #0F5C6E !important;
        }

        @media (max-width: 768px) {
            .kpi-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# 2. STUDY CONSTANTS & MODEL LOADER
# =============================================================================
BASE_PREVALENCE = 0.203       # 154 / 757 overall PSM prevalence
YOUDEN_THRESHOLD = 0.261      # Locked OOF Youden's J threshold for Random Forest
MODEL_PATH = "rf_psm_model.joblib"

# Exact 14 preoperative predictors matching the revised manuscript
FEATURE_COLUMNS = [
    "Age",
    "BMI",
    "PSA",
    "Percentage positive biopsy cores",
    "Biopsy Gleason grade group",
    "PI-RADS score",
    "MRI EPE",
    "MRI SVI",
    "MRI clinical stage",
    "MRI maximum lesion size",
    "Preoperative prostate volume (cc)",
    "PSMA SUVmax",
    "PSMA EPE",
    "PSMA SVI",
]

# Cohort medians/reference values (Table 1) used only for illustrative fallback
COHORT_REF = {
    "Age": 66.0,
    "BMI": 25.8,
    "PSA": 12.5,
    "Percentage positive biopsy cores": 45.5,
    "Biopsy Gleason grade group": 2.0,
    "PI-RADS score": 4.0,
    "MRI EPE": 0.0,
    "MRI SVI": 0.0,
    "MRI clinical stage": 2.0,
    "MRI maximum lesion size": 17.0,
    "Preoperative prostate volume (cc)": 40.0,
    "PSMA SUVmax": 9.0,
    "PSMA EPE": 0.0,
    "PSMA SVI": 0.0,
}

# Published Table 2 multivariable logistic regression log-odds slopes (per 1 unit)
# Used ONLY as a preview fallback if rf_psm_model.joblib is not uploaded yet.
TABLE2_BETAS = {
    "Age": math.log(0.95) / 5.0,
    "BMI": math.log(0.97),
    "PSA": math.log(1.18) / 10.0,
    "Percentage positive biopsy cores": math.log(1.12) / 10.0,
    "Biopsy Gleason grade group": math.log(1.23),
    "PI-RADS score": math.log(0.90),
    "MRI EPE": math.log(0.49),
    "MRI SVI": math.log(1.73),
    "MRI clinical stage": math.log(1.07),
    "MRI maximum lesion size": math.log(1.82) / 10.0,
    "Preoperative prostate volume (cc)": math.log(1.01) / 10.0,
    "PSMA SUVmax": math.log(1.01),
    "PSMA EPE": math.log(0.80),
    "PSMA SVI": math.log(0.85),
}


@st.cache_resource
def load_trained_artifact(path: str):
    """Load saved scikit-learn Random Forest pipeline if present alongside app.py."""
    if joblib is not None and os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            return None
    return None


def predict_with_exact_rf(artifact, input_df: pd.DataFrame):
    """Exact inference using locked Random Forest pipeline + optional live TreeSHAP."""
    if isinstance(artifact, dict) and "pipeline" in artifact:
        pipeline = artifact["pipeline"]
        cols = artifact.get("feature_names", FEATURE_COLUMNS)
        df_ordered = input_df.reindex(columns=cols)
    else:
        pipeline = artifact
        df_ordered = input_df

    prob = float(pipeline.predict_proba(df_ordered)[0, 1])

    contributions = None
    if shap is not None and hasattr(pipeline, "steps"):
        try:
            preprocessor = pipeline[:-1]
            rf_est = pipeline.steps[-1][1]
            X_trans = preprocessor.transform(df_ordered)
            explainer = shap.TreeExplainer(rf_est)
            sv = explainer.shap_values(X_trans)
            if isinstance(sv, list):
                vals = np.array(sv[1])[0]
            elif getattr(sv, "ndim", 0) == 3:
                vals = sv[0, :, 1]
            else:
                vals = sv[0]
            if len(vals) == len(df_ordered.columns):
                contributions = dict(zip(df_ordered.columns, vals))
        except Exception:
            contributions = None

    return prob, contributions


def predict_table2_fallback(input_dict: dict):
    """
    Illustrative fallback anchored to cohort baseline prevalence (20.3%) and
    Table 2 multivariable odds ratios when rf_psm_model.joblib is not present.
    """
    base_logit = math.log(BASE_PREVALENCE / (1.0 - BASE_PREVALENCE))
    linear_terms = {}
    total_delta = 0.0
    for feat, beta in TABLE2_BETAS.items():
        val = input_dict[feat]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            val = COHORT_REF[feat]
        delta = beta * (float(val) - COHORT_REF[feat])
        linear_terms[feat] = delta
        total_delta += delta

    logit = base_logit + total_delta
    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))

    scale = (prob - BASE_PREVALENCE) / total_delta if abs(total_delta) > 1e-9 else 0.0
    prob_contribs = {k: v * scale for k, v in linear_terms.items()}
    return prob, prob_contribs


# =============================================================================
# 3. PLOTLY VISUALIZATIONS (CLEAN PUBLICATION AESTHETIC)
# =============================================================================
def build_risk_gauge(prob_pct: float) -> go.Figure:
    if prob_pct < 15.0:
        bar_color = "#15803D"
    elif prob_pct < YOUDEN_THRESHOLD * 100.0:
        bar_color = "#D97706"
    else:
        bar_color = "#DC2626"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=prob_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44, "color": "#0F294A"}},
            delta={
                "reference": BASE_PREVALENCE * 100.0,
                "valueformat": "+.1f",
                "suffix": "% vs. baseline (20.3%)",
                "increasing": {"color": "#DC2626"},
                "decreasing": {"color": "#15803D"},
                "font": {"size": 13},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#94A3B8",
                    "tickvals": [0, 20, 40, 60, 80, 100],
                    "ticktext": ["0%", "20%", "40%", "60%", "80%", "100%"],
                },
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 11], "color": "#F0FDF4"},
                    {"range": [11, 26.1], "color": "#FEFCE8"},
                    {"range": [26.1, 43], "color": "#FEF2F2"},
                    {"range": [43, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#0F294A", "width": 3},
                    "thickness": 0.82,
                    "value": YOUDEN_THRESHOLD * 100.0,
                },
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=22, r=22, t=20, b=14),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
        annotations=[
            dict(
                x=0.5,
                y=0.0,
                text="Navy line = OOF Youden threshold (26.1%; NPV 86.0%) | Shaded 11%–43% = primary DCA net-benefit zone",
                showarrow=False,
                font=dict(size=11, color="#475569"),
            )
        ],
    )
    return fig


def build_contribution_chart(contribs: dict, is_exact_shap: bool) -> go.Figure:
    items = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
    items = list(reversed(items))

    labels = [k for k, _ in items]
    vals_pct = [v * 100.0 for _, v in items]
    colors = ["#DC2626" if v > 0 else "#0284C7" for v in vals_pct]

    fig = go.Figure(
        go.Bar(
            x=vals_pct,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.1f} pp" for v in vals_pct],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Impact: %{x:+.2f} percentage points<extra></extra>",
        )
    )
    max_abs = max([abs(v) for v in vals_pct] + [2.0])
    fig.update_layout(
        title=dict(
            text="Top Individualized Feature Contributions"
            + (" (Live TreeSHAP)" if is_exact_shap else " (Illustrative Table 2 Decomposition)"),
            font=dict(size=13.5, color="#0F294A"),
            x=0,
        ),
        xaxis=dict(
            title="Shift in Predicted PSM Risk (percentage points)",
            zeroline=True,
            zerolinewidth=1.5,
            zerolinecolor="#64748B",
            gridcolor="#E2E8F0",
            range=[-max_abs * 1.32, max_abs * 1.32],
        ),
        yaxis=dict(title="", tickfont=dict(size=11.5, color="#1E293B")),
        height=330,
        margin=dict(l=8, r=32, t=40, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, sans-serif"},
    )
    return fig


def build_feature_set_chart() -> go.Figure:
    sets = [
        "Clinical Only\n(5 features)",
        "Clinical + PSMA\n(8 features)",
        "Clinical + mpMRI\n(11 features)",
        "Full Model\n(14 features)",
    ]
    aucs = [0.661, 0.665, 0.702, 0.708]
    ci_low = [0.661 - 0.544, 0.665 - 0.549, 0.702 - 0.591, 0.708 - 0.599]
    ci_high = [0.774 - 0.661, 0.772 - 0.665, 0.806 - 0.702, 0.810 - 0.708]
    colors = ["#94A3B8", "#D97706", "#0D9488", "#0F294A"]

    fig = go.Figure(
        go.Bar(
            x=sets,
            y=aucs,
            width=0.52,
            marker_color=colors,
            error_y=dict(
                type="data",
                symmetric=False,
                array=ci_high,
                arrayminus=ci_low,
                color="#334155",
                thickness=1.5,
                width=5,
            ),
            text=[f"{a:.3f}" for a in aucs],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Holdout AUC: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Nested Feature-Set Comparison (Random Forest Holdout AUC, 95% CI)",
            font=dict(size=13.5, color="#0F294A"),
            x=0,
        ),
        yaxis=dict(
            title="Holdout Test AUC",
            range=[0.45, 0.88],
            gridcolor="#E2E8F0",
            tickformat=".2f",
        ),
        xaxis=dict(title="", tickfont=dict(size=11.5)),
        height=340,
        margin=dict(l=20, r=20, t=46, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, sans-serif"},
    )
    return fig


# =============================================================================
# 4. HERO HEADER & ARTIFACT CHECK
# =============================================================================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badges">
            <span class="badge badge-ruo">Research Use Only</span>
            <span class="badge badge-info">Strictly Preoperative · 14 Predictors</span>
            <span class="badge badge-info">TRIPOD+AI · N = 757 RARP Cohort</span>
        </div>
        <div class="hero-title">Preoperative Positive Surgical Margin (PSM) Risk Calculator</div>
        <p class="hero-subtitle">
            Integrates clinical parameters, multiparametric MRI (mpMRI), and <sup>68</sup>Ga-PSMA PET/CT findings to estimate
            patient-level PSM risk prior to robot-assisted radical prostatectomy (RARP). Designed for preoperative risk counseling
            and hypothesis generation—<strong>not</strong> to direct intraoperative nerve-sparing decisions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

artifact = load_trained_artifact(MODEL_PATH)
is_exact_rf = artifact is not None

if not is_exact_rf:
    st.warning(
        "**Preview Mode (`rf_psm_model.joblib` not found):** Displaying an illustrative approximation based on the "
        "manuscript's full-cohort multivariable odds ratios (Table 2) anchored to the 20.3% baseline prevalence. "
        "Add your exported `rf_psm_model.joblib` pipeline to the repository root to enable exact Random Forest inference "
        "and live TreeSHAP explanations.",
        icon="⚠️",
    )

# =============================================================================
# 5. MAIN TABS
# =============================================================================
tab_calc, tab_perf, tab_methods = st.tabs(
    ["🧮 Risk Calculator", "📊 Validation & Modality Value", "📘 Methodology & Limitations"]
)

with tab_calc:
    left_col, right_col = st.columns([1.02, 1.18], gap="large")

    with left_col:
        # Card 1: Clinical & Biopsy
        with st.container(border=True):
            st.markdown('<div class="section-header">1. Clinical & Biopsy Parameters (5 Predictors)</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Age (years)", min_value=35, max_value=90, value=66, step=1)
                psa = st.number_input("Preoperative PSA (ng/mL)", min_value=0.1, max_value=250.0, value=12.5, step=0.5, format="%.1f")
            with c2:
                bmi = st.number_input("BMI (kg/m²)", min_value=15.0, max_value=55.0, value=25.8, step=0.1, format="%.1f")
                pct_cores = st.slider("Positive Biopsy Cores (%)", min_value=0.0, max_value=100.0, value=45.5, step=0.5)

            biopsy_gg = st.selectbox(
                "Biopsy ISUP Grade Group",
                options=[1, 2, 3, 4, 5],
                index=1,
                format_func=lambda x: {
                    1: "GG 1 (Gleason 3+3 = 6)",
                    2: "GG 2 (Gleason 3+4 = 7)",
                    3: "GG 3 (Gleason 4+3 = 7)",
                    4: "GG 4 (Gleason 8)",
                    5: "GG 5 (Gleason 9–10)",
                }[x],
            )

        # Card 2: Multiparametric MRI
        with st.container(border=True):
            st.markdown('<div class="section-header">2. Multiparametric MRI Parameters (6 Predictors)</div>', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            with m1:
                pirads_choice = st.selectbox(
                    "PI-RADS Score (v2 / v2.1)",
                    options=["Not reported", 1, 2, 3, 4, 5],
                    index=4,
                )
                mri_stage = st.selectbox(
                    "MRI Clinical Stage",
                    options=[1, 2, 3, 4],
                    index=1,
                    format_func=lambda x: f"cT{x}",
                )
                mri_local_ext = st.selectbox(
                    "MRI Local Extension (Hierarchical)",
                    options=[
                        "None / Organ-confined",
                        "Isolated EPE (cT3a, no SVI)",
                        "SVI (cT3b, supersedes EPE)",
                    ],
                    index=0,
                    help="Mutually exclusive hierarchical coding matching Methods (MRI EPE = isolated cT3a; MRI SVI = cT3b).",
                )
            with m2:
                mri_lesion_known = st.checkbox("MRI max lesion size available", value=True)
                mri_lesion_size = (
                    st.number_input("MRI Max Lesion Size (mm)", min_value=1.0, max_value=80.0, value=17.0, step=1.0, format="%.1f")
                    if mri_lesion_known
                    else np.nan
                )
                prostate_vol = st.number_input(
                    "Preoperative Prostate Volume (cc)",
                    min_value=10.0,
                    max_value=250.0,
                    value=40.0,
                    step=1.0,
                    format="%.1f",
                    help="Obtained from preoperative MRI report (not RP specimen weight).",
                )

        # Card 3: PSMA PET/CT
        with st.container(border=True):
            st.markdown('<div class="section-header">3. ⁶⁸Ga-PSMA PET/CT Parameters (3 Predictors)</div>', unsafe_allow_html=True)
            st.caption("In nested validation, routinely reported PSMA PET/CT features added ΔAUC +0.006 (p = 0.585) over clinical + mpMRI.")
            p1, p2 = st.columns(2)
            with p1:
                suv_known = st.checkbox("Quantitative SUVmax reported", value=True)
                psma_suv = (
                    st.number_input("PSMA SUVmax", min_value=0.1, max_value=150.0, value=9.0, step=0.5, format="%.1f")
                    if suv_known
                    else np.nan
                )
            with p2:
                psma_code = st.selectbox(
                    "PSMA Staging Code (Hierarchical)",
                    options=[
                        "Code 1: Prostate uptake only",
                        "Code 2: Isolated EPE (no SVI/nodal/distant)",
                        "Code 3: SVI (supersedes Code 2)",
                        "Codes 4–7: Bladder / Nodal / Distant / No uptake",
                    ],
                    index=0,
                    help="Hierarchical PSMA coding matching Methods: PSMA EPE = Code 2 only; PSMA SVI = Code 3 only.",
                )

    # Build 14-predictor input row
    pirads_val = np.nan if pirads_choice == "Not reported" else float(pirads_choice)
    mri_epe_val = 1 if mri_local_ext.startswith("Isolated EPE") else 0
    mri_svi_val = 1 if mri_local_ext.startswith("SVI") else 0
    psma_epe_val = 1 if psma_code.startswith("Code 2") else 0
    psma_svi_val = 1 if psma_code.startswith("Code 3") else 0

    input_dict = {
        "Age": float(age),
        "BMI": float(bmi),
        "PSA": float(psa),
        "Percentage positive biopsy cores": float(pct_cores),
        "Biopsy Gleason grade group": float(biopsy_gg),
        "PI-RADS score": pirads_val,
        "MRI EPE": int(mri_epe_val),
        "MRI SVI": int(mri_svi_val),
        "MRI clinical stage": float(mri_stage),
        "MRI maximum lesion size": float(mri_lesion_size) if not pd.isna(mri_lesion_size) else np.nan,
        "Preoperative prostate volume (cc)": float(prostate_vol),
        "PSMA SUVmax": float(psma_suv) if not pd.isna(psma_suv) else np.nan,
        "PSMA EPE": int(psma_epe_val),
        "PSMA SVI": int(psma_svi_val),
    }
    input_df = pd.DataFrame([input_dict], columns=FEATURE_COLUMNS)

    if is_exact_rf:
        pred_prob, contribs = predict_with_exact_rf(artifact, input_df)
    else:
        pred_prob, contribs = predict_table2_fallback(input_dict)

    pred_pct = max(0.0, min(100.0, pred_prob * 100.0))

    with right_col:
        with st.container(border=True):
            st.markdown('<div class="section-header">Estimated Preoperative PSM Risk</div>', unsafe_allow_html=True)
            st.plotly_chart(build_risk_gauge(pred_pct), use_container_width=True, config={"displayModeBar": False})

            if pred_pct < 15.0:
                st.markdown(
                    """
                    <div class="risk-box risk-low">
                        <div class="risk-title">Lower Predicted Patient-Level Risk (< 15.0%)</div>
                        <p class="risk-body">
                            Predicted risk is below both the cohort baseline prevalence (20.3%) and the locked out-of-fold
                            Youden cutoff (26.1%). <strong>Clinical caveat:</strong> At the Youden threshold, model NPV is 86.0%—roughly
                            1 in 7 patients classified as lower risk still had a PSM. A lower score does <em>not</em> automatically
                            qualify a patient for bilateral intrafascial nerve sparing.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif pred_pct < YOUDEN_THRESHOLD * 100.0:
                st.markdown(
                    """
                    <div class="risk-box risk-mod">
                        <div class="risk-title">Moderate / Borderline Predicted Risk (15.0% – 26.0%)</div>
                        <p class="risk-body">
                            Predicted risk lies within the primary decision curve analysis (DCA) net-benefit zone (11%–43%) and near the
                            cohort baseline (20.3%), below the Youden cutoff (26.1%). May inform preoperative counseling alongside focal
                            mpMRI anatomy, quadrant biopsy mapping, and patient functional priorities.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="risk-box risk-high">
                        <div class="risk-title">Elevated Predicted Patient-Level Risk (≥ 26.1% Youden Cutoff)</div>
                        <p class="risk-body">
                            Predicted risk meets or exceeds the locked out-of-fold Youden threshold (26.1%) within the DCA net-benefit
                            range. Supports structured preoperative discussion of elevated margin risk and multimodal expectations.
                            <strong>Important:</strong> PSM is not synonymous with neurovascular bundle invasion or an automatic mandate
                            for adjuvant therapy; patient-level estimates cannot localize focal/side-specific margins and should not
                            independently direct nerve-sparing decisions.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if contribs:
            with st.container(border=True):
                st.plotly_chart(
                    build_contribution_chart(contribs, is_exact_shap=is_exact_rf),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
                st.caption(
                    "Feature contributions reflect statistical associations with model output (not causal effects). "
                    "Red bars increase predicted PSM risk; blue bars decrease predicted risk."
                )

with tab_perf:
    st.markdown(
        """
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">RF Holdout AUC</div>
                <div class="kpi-val">0.708</div>
                <div class="kpi-sub">95% CI: 0.599–0.810 (CV: 0.730)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">NPV at Youden (26.1%)</div>
                <div class="kpi-val">86.0%</div>
                <div class="kpi-sub">Sens 45.2% · Spec 86.0%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Holdout Calibration</div>
                <div class="kpi-val">Slope 1.13</div>
                <div class="kpi-sub">Intercept 0.11 · Brier 0.147</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">mpMRI vs. PSMA ΔAUC</div>
                <div class="kpi-val">+0.041 / +0.006</div>
                <div class="kpi-sub">p = 0.016 (MRI) · p = 0.585 (PSMA)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    v1, v2 = st.columns([1.2, 1.0], gap="large")
    with v1:
        with st.container(border=True):
            st.plotly_chart(build_feature_set_chart(), use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "Adding mpMRI to clinical variables improved holdout AUC from 0.661 to 0.702 (DeLong p = 0.016). "
                "Adding routinely reported ⁶⁸Ga-PSMA PET/CT parameters to clinical + mpMRI did not improve discrimination "
                "(0.708; ΔAUC +0.006, p = 0.585), nor did PSMA substitute for anatomic MRI (0.665)."
            )

    with v2:
        with st.container(border=True):
            st.markdown('<div class="section-header">Full-Model Comparison (Table 3)</div>', unsafe_allow_html=True)
            perf_df = pd.DataFrame(
                {
                    "Algorithm": ["Random Forest (Selected)", "Logistic Regression (L2)", "XGBoost"],
                    "CV AUC": ["0.730", "0.724", "0.713"],
                    "Holdout AUC (95% CI)": [
                        "0.708 (0.599–0.810)",
                        "0.660 (0.544–0.778)",
                        "0.673 (0.560–0.779)",
                    ],
                    "Slope / Brier": ["1.13 / 0.147", "0.92 / 0.147", "0.25 / 0.156"],
                    "DeLong p": ["Ref", "0.189", "0.015*"],
                }
            )
            st.dataframe(perf_df, use_container_width=True, hide_index=True)
            st.caption(
                "*Unadjusted for multiple comparisons. Random Forest was not significantly superior to L2-regularized "
                "logistic regression (p = 0.189). DCA demonstrated net clinical benefit over treat-all and treat-none strategies "
                "at threshold probabilities of 0.07–0.08, 0.11–0.43, and 0.46–0.50."
            )

with tab_methods:
    with st.container(border=True):
        st.markdown('<div class="section-header">Study Design, Scope & Key Limitations</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Cohort & Design:** Retrospective analysis of a prospectively maintained single-institution RARP registry
              (N = 757; 605 training / 152 holdout; 154 PSM events [20.3%]; 49.1% NCCN high or very-high risk). Reported per TRIPOD+AI guidelines.
            - **Leakage-Free Preoperative Scope:** All intraoperative variables (nerve-sparing plane performed) and postoperative radical prostatectomy
              pathology features were strictly excluded from training and inference. Median/mode imputation, scaling, and encoding were fitted exclusively
              inside training folds.
            - **Why PSMA PET/CT Added Minimal Incremental Value:** Lower spatial resolution relative to 3T mpMRI, partial-volume effects,
              renal urinary excretion of ⁶⁸Ga-PSMA-11 obscuring the apex (44.8% of PSMs) and bladder neck (33.1% of PSMs), missing quantitative SUVmax
              in 38.3% of clinical reports, hierarchical stage coding, and surgeon adaptation of dissection planes based on preoperative imaging.
            - **Not Validated for Focal/Side-Specific Surgical Planning:** Exploratory apical (n = 69; CV AUC 0.633 vs. holdout 0.884),
              posterior/posterolateral (n = 39; holdout AUC 0.519), and broad-side models (6–9 holdout events) were unstable and are not clinically usable.
            - **Limitations:** Single tertiary referral center, lack of centralized PI-RADS v2/v2.1 re-review, training sample size modestly below the
              14-parameter `pmsampsize` target (605 vs. 768 patients), and unvalidated in cohorts receiving neoadjuvant androgen-receptor pathway inhibitors (e.g., PROTEUS).
            """
        )

# =============================================================================
# 6. RESEARCH-USE DISCLAIMER FOOTER
# =============================================================================
st.markdown(
    """
    <div class="footer-note">
        <strong>Research Use Only & Clinical Disclaimer:</strong> This calculator is provided for academic peer review,
        preoperative risk counseling discussion, and hypothesis generation. It estimates patient-level PSM risk under the surgical care
        observed in the development cohort and does <strong>not</strong> establish that modifying nerve-sparing planes based on predicted risk
        will reduce positive surgical margins. It should <strong>not</strong> be used to direct nerve-sparing or treatment selection
        (surgery vs. radiotherapy) pending independent multicenter prospective validation.
    </div>
    """,
    unsafe_allow_html=True,
)
