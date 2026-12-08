import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# 1. PAGE CONFIGURATION & CUSTOM STYLING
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
            padding-top: 1.4rem;
            padding-bottom: 2.4rem;
            max-width: 1180px;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            padding: 0.45rem 0.65rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.75rem;
        }

        .hero-card {
            background: linear-gradient(135deg, #0F294A 0%, #163E6C 60%, #0F5C6E 100%);
            border-radius: 16px;
            padding: 1.7rem 2.05rem;
            color: #FFFFFF;
            margin-bottom: 1.15rem;
            box-shadow: 0 10px 28px rgba(15, 41, 74, 0.14);
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.65rem;
        }
        .badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.73rem;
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
            font-size: 1.7rem;
            font-weight: 700;
            line-height: 1.25;
            margin: 0 0 0.4rem 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.94rem;
            line-height: 1.52;
            color: #CBD5E1;
            margin: 0;
            max-width: 920px;
        }

        .section-header {
            font-size: 0.86rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #0F5C6E;
            margin-bottom: 0.65rem;
            padding-bottom: 0.38rem;
            border-bottom: 1px solid #E2E8F0;
        }

        .risk-box {
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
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
            font-size: 1.02rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .risk-body {
            font-size: 0.89rem;
            line-height: 1.54;
            margin: 0;
        }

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
            padding: 0.88rem 1.02rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.22rem;
        }
        .kpi-val {
            font-size: 1.22rem;
            font-weight: 700;
            color: #0F294A;
        }
        .kpi-sub {
            font-size: 0.75rem;
            color: #64748B;
            margin-top: 0.14rem;
        }

        .footer-note {
            font-size: 0.82rem;
            color: #475569;
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.92rem 1.18rem;
            line-height: 1.55;
            margin-top: 1.1rem;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px 10px 0 0;
            padding: 0.48rem 1.1rem;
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
# 2. LOCKED RANDOM FOREST SHAP ARTIFACT (n = 605, 123 events; Holdout AUC 0.708)
# =============================================================================
MODEL_ARTIFACT = {
    "label": "locked_development_split",
    "base_rate": 0.2028,
    "youden_threshold": 0.261,
    "weights": {
        "Age": {
            "< 60": 0.0042,
            "60 \u2013 70": 0.0078,
            "> 70": -0.0195,
        },
        "BMI": {
            "< 25.0": 0.0035,
            "25.0 \u2013 29.9": -0.0008,
            "\u2265 30.0": -0.009,
            "Not reported": 0.0108,
        },
        "PSA": {
            "< 10.0": -0.0337,
            "10.0 \u2013 20.0": -0.0301,
            "> 20.0": 0.075,
        },
        "Percentage positive biopsy cores": {
            "< 25%": -0.0266,
            "25% \u2013 50%": -0.0208,
            "> 50%": 0.0395,
            "Not reported": -0.0046,
        },
        "Biopsy Gleason grade group": {
            "GG 1": -0.021,
            "GG 2": -0.0205,
            "GG 3": 0.0042,
            "GG 4": 0.0391,
            "GG 5": 0.0508,
            "Not reported": -0.023,
        },
        "PI-RADS score": {
            "1 \u2013 2": 0.0021,
            "3": 0.0015,
            "4": -0.0015,
            "5": 0.0006,
            "Not reported": 0.0005,
        },
        "MRI EPE": {
            "Absent": 0.0002,
            "Present": -0.0026,
            "Not reported": 0.0002,
        },
        "MRI SVI": {
            "Absent": -0.0048,
            "Present": 0.0387,
            "Not reported": -0.0047,
        },
        "MRI clinical stage": {
            "cT1": 0.0,
            "cT2": -0.0173,
            "cT3 \u2013 cT4": -0.0011,
            "Not reported": 0.0072,
        },
        "MRI maximum lesion size": {
            "< 15 mm": -0.0085,
            "15 \u2013 24 mm": 0.0105,
            "\u2265 25 mm": 0.0375,
            "Not reported": -0.0026,
        },
        "Preoperative prostate volume (cc)": {
            "< 35 cc": -0.0043,
            "35 \u2013 50 cc": 0.0031,
            "> 50 cc": -0.001,
            "Not reported": 0.0074,
        },
        "PSMA SUVmax": {
            "< 5.0": -0.0101,
            "5.0 \u2013 9.9": -0.0053,
            "10.0 \u2013 14.9": 0.004,
            "\u2265 15.0": 0.0096,
            "Not reported": 0.0012,
        },
        "PSMA EPE": {
            "Absent": 0.0,
            "Present": 0.0,
        },
        "PSMA SVI": {
            "Absent": 0.0,
            "Present": 0.0004,
        },
    },
}

BASE_RATE = MODEL_ARTIFACT["base_rate"]
YOUDEN_THRESHOLD = MODEL_ARTIFACT["youden_threshold"]
SHAP_WEIGHTS = MODEL_ARTIFACT["weights"]

DEFAULTS = {
    "age": "60 \u2013 70",
    "bmi": "25.0 \u2013 29.9",
    "psa": "10.0 \u2013 20.0",
    "cores": "25% \u2013 50%",
    "gg": "GG 2",
    "pirads": "4",
    "mri_stage": "cT2",
    "mri_ext": "None / Organ-confined",
    "lesion": "15 \u2013 24 mm",
    "vol": "35 \u2013 50 cc",
    "suv": "5.0 \u2013 9.9",
    "psma_ext": "Prostate uptake / Other (Codes 1, 4\u20137)",
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_inputs():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


# =============================================================================
# 3. PLOTLY VISUALIZATIONS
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
                "reference": BASE_RATE * 100.0,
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
        margin=dict(l=20, r=20, t=20, b=14),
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


def build_shap_bar(contribs: dict) -> go.Figure:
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
            text=[f"{v:+.2f} pp" for v in vals_pct],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>SHAP Impact: %{x:+.2f} percentage points<extra></extra>",
        )
    )
    max_abs = max([abs(v) for v in vals_pct] + [2.0])
    fig.update_layout(
        title=dict(
            text="Individualized SHAP Feature Contributions (Top 10)",
            font=dict(size=13.5, color="#0F294A"),
            x=0,
        ),
        xaxis=dict(
            title="Shift in Predicted PSM Risk (percentage points)",
            zeroline=True,
            zerolinewidth=1.5,
            zerolinecolor="#64748B",
            gridcolor="#E2E8F0",
            range=[-max_abs * 1.35, max_abs * 1.35],
        ),
        yaxis=dict(title="", tickfont=dict(size=11.5, color="#1E293B")),
        height=340,
        margin=dict(l=8, r=36, t=40, b=38),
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
# 4. HERO HEADER
# =============================================================================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badges">
            <span class="badge badge-ruo">Research Use Only</span>
            <span class="badge badge-info">Random Forest (SHAP) · 14 Preoperative Predictors</span>
            <span class="badge badge-info">TRIPOD+AI · N = 757 RARP Cohort</span>
        </div>
        <div class="hero-title">Preoperative Positive Surgical Margin (PSM) Risk Calculator</div>
        <p class="hero-subtitle">
            Uses bin-averaged probability-scale Shapley Additive Explanations (SHAP) weights extracted from the locked
            development-split Random Forest model (n = 605; 123 events; holdout AUC 0.708) integrating clinical,
            multiparametric MRI (mpMRI), and <sup>68</sup>Ga-PSMA PET/CT parameters. Intended for preoperative risk discussion
            and hypothesis generation—<strong>not</strong> to direct intraoperative nerve-sparing decisions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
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
            hdr_c1, hdr_c2 = st.columns([3, 1])
            with hdr_c1:
                st.markdown('<div class="section-header">1. Clinical & Biopsy Parameters (5 Predictors)</div>', unsafe_allow_html=True)
            with hdr_c2:
                st.button("Reset", on_click=reset_inputs, use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                age = st.selectbox("Age (years)", list(SHAP_WEIGHTS["Age"].keys()), key="age")
                psa = st.selectbox("Preoperative PSA (ng/mL)", list(SHAP_WEIGHTS["PSA"].keys()), key="psa")
            with c2:
                bmi = st.selectbox("BMI (kg/m²)", list(SHAP_WEIGHTS["BMI"].keys()), key="bmi")
                cores = st.selectbox("Positive Biopsy Cores (%)", list(SHAP_WEIGHTS["Percentage positive biopsy cores"].keys()), key="cores")

            gg = st.selectbox(
                "Biopsy ISUP Grade Group",
                list(SHAP_WEIGHTS["Biopsy Gleason grade group"].keys()),
                key="gg",
                format_func=lambda x: {
                    "GG 1": "GG 1 (Gleason 3+3 = 6)",
                    "GG 2": "GG 2 (Gleason 3+4 = 7)",
                    "GG 3": "GG 3 (Gleason 4+3 = 7)",
                    "GG 4": "GG 4 (Gleason 8)",
                    "GG 5": "GG 5 (Gleason 9–10)",
                    "Not reported": "Not reported",
                }[x],
            )

        # Card 2: Multiparametric MRI
        with st.container(border=True):
            st.markdown('<div class="section-header">2. Multiparametric MRI Parameters (6 Predictors)</div>', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            with m1:
                pirads = st.selectbox("PI-RADS Score (v2 / v2.1)", list(SHAP_WEIGHTS["PI-RADS score"].keys()), key="pirads")
                mri_stage = st.selectbox("MRI Clinical Stage", list(SHAP_WEIGHTS["MRI clinical stage"].keys()), key="mri_stage")
                mri_ext = st.selectbox(
                    "MRI Local Extension (Hierarchical)",
                    [
                        "None / Organ-confined",
                        "Isolated EPE (cT3a, no SVI)",
                        "SVI (cT3b, supersedes EPE)",
                        "Not reported",
                    ],
                    key="mri_ext",
                    help="Mutually exclusive hierarchical coding matching Methods (MRI EPE = isolated cT3a; MRI SVI = cT3b).",
                )
            with m2:
                lesion = st.selectbox("MRI Max Lesion Size", list(SHAP_WEIGHTS["MRI maximum lesion size"].keys()), key="lesion")
                vol = st.selectbox(
                    "Preoperative Prostate Volume",
                    list(SHAP_WEIGHTS["Preoperative prostate volume (cc)"].keys()),
                    key="vol",
                    help="Derived from preoperative MRI report (not RP specimen weight).",
                )

        # Card 3: PSMA PET/CT
        with st.container(border=True):
            st.markdown('<div class="section-header">3. ⁶⁸Ga-PSMA PET/CT Parameters (3 Predictors)</div>', unsafe_allow_html=True)
            st.caption("In nested validation, routinely reported PSMA PET/CT features added ΔAUC +0.006 (p = 0.585) over clinical + mpMRI.")
            p1, p2 = st.columns(2)
            with p1:
                suv = st.selectbox("PSMA SUVmax", list(SHAP_WEIGHTS["PSMA SUVmax"].keys()), key="suv")
            with p2:
                psma_ext = st.selectbox(
                    "PSMA Staging Code (Hierarchical)",
                    [
                        "Prostate uptake / Other (Codes 1, 4\u20137)",
                        "Isolated EPE (Code 2)",
                        "SVI (Code 3)",
                    ],
                    key="psma_ext",
                    help="Hierarchical PSMA coding matching Methods: PSMA EPE = Code 2 only; PSMA SVI = Code 3 only.",
                )

    # Map hierarchical MRI & PSMA dropdowns to mutually exclusive keys
    if mri_ext == "Not reported":
        mri_epe_key = "Not reported"
        mri_svi_key = "Not reported"
    elif mri_ext.startswith("Isolated EPE"):
        mri_epe_key = "Present"
        mri_svi_key = "Absent"
    elif mri_ext.startswith("SVI"):
        mri_epe_key = "Absent"
        mri_svi_key = "Present"
    else:
        mri_epe_key = "Absent"
        mri_svi_key = "Absent"

    psma_epe_key = "Present" if psma_ext.startswith("Isolated EPE") else "Absent"
    psma_svi_key = "Present" if psma_ext.startswith("SVI") else "Absent"

    selected = {
        "Age": age,
        "BMI": bmi,
        "PSA": psa,
        "Percentage positive biopsy cores": cores,
        "Biopsy Gleason grade group": gg,
        "PI-RADS score": pirads,
        "MRI EPE": mri_epe_key,
        "MRI SVI": mri_svi_key,
        "MRI clinical stage": mri_stage,
        "MRI maximum lesion size": lesion,
        "Preoperative prostate volume (cc)": vol,
        "PSMA SUVmax": suv,
        "PSMA EPE": psma_epe_key,
        "PSMA SVI": psma_svi_key,
    }

    contribs = {feat: float(SHAP_WEIGHTS[feat][val]) for feat, val in selected.items()}
    shap_sum = sum(contribs.values())
    pred_prob = max(0.0, min(1.0, BASE_RATE + shap_sum))
    pred_pct = pred_prob * 100.0

    with right_col:
        with st.container(border=True):
            st.markdown('<div class="section-header">Estimated Preoperative PSM Risk (Random Forest)</div>', unsafe_allow_html=True)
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
                            Predicted risk lies within the primary decision curve analysis (DCA) net-benefit zone (11%–43%) and near
                            the cohort baseline (20.3%), below the Youden cutoff (26.1%). May inform preoperative counseling alongside
                            focal mpMRI anatomy, quadrant biopsy mapping, and patient functional priorities.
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

        with st.container(border=True):
            st.plotly_chart(build_shap_bar(contribs), use_container_width=True, config={"displayModeBar": False})
            st.caption(
                f"Baseline risk ({BASE_RATE*100:.2f}%) + sum of 14 SHAP weights ({shap_sum*100:+.2f} pp) = "
                f"{pred_pct:.1f}%. Contributions reflect bin-averaged SHAP associations from the locked development split (n = 605; non-causal)."
            )

            with st.expander("View all 14 feature weights for this patient"):
                detail_df = pd.DataFrame(
                    [
                        {
                            "Predictor": feat,
                            "Selected Category": selected[feat],
                            "SHAP Weight": f"{contribs[feat]:+.4f}",
                            "Risk Shift (pp)": f"{contribs[feat]*100:+.2f}",
                        }
                        for feat in selected
                    ]
                )
                st.dataframe(detail_df, use_container_width=True, hide_index=True)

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
            - **Calculator Formulation:** Uses bin-averaged probability-scale SHAP weights extracted from the locked training-split Random Forest
              model (base rate 20.28%; `max_depth=6`, `min_samples_leaf=20`, `min_samples_split=10`, `max_features="log2"`).
            - **Leakage-Free Preoperative Scope:** All intraoperative variables (nerve-sparing plane performed) and postoperative radical prostatectomy
              pathology features were excluded from model development.
            - **Not Validated for Focal/Side-Specific Surgical Planning:** Exploratory apical (n = 69; CV AUC 0.633 vs. holdout 0.884),
              posterior/posterolateral (n = 39; holdout AUC 0.519), and broad-side models (6–9 holdout events) were unstable and cannot localize margin laterality.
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
        <strong>Research Use Only & Clinical Disclaimer:</strong> This SHAP-derived calculator is provided for academic peer review,
        preoperative risk counseling discussion, and hypothesis generation. It estimates patient-level PSM risk under the surgical care
        observed in the development cohort and does <strong>not</strong> establish that modifying nerve-sparing planes based on predicted risk
        will reduce positive surgical margins. It should <strong>not</strong> be used to direct nerve-sparing or treatment selection
        (surgery vs. radiotherapy) pending independent multicenter prospective validation.
    </div>
    """,
    unsafe_allow_html=True,
)
