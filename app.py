import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# 1. PAGE CONFIGURATION & PUBLICATION-GRADE STYLING
# =============================================================================
st.set_page_config(
    page_title="RARP PSM Risk Calculator (RF & LR)",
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
            padding-top: 1.35rem;
            padding-bottom: 2.3rem;
            max-width: 1200px;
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
            padding: 1.65rem 2rem;
            color: #FFFFFF;
            margin-bottom: 1.1rem;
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
            padding: 0.2rem 0.65rem;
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
            font-size: 1.68rem;
            font-weight: 700;
            line-height: 1.25;
            margin: 0 0 0.4rem 0;
            color: #FFFFFF;
        }
        .hero-sub {
            font-size: 0.94rem;
            line-height: 1.5;
            color: #CBD5E1;
            margin: 0;
            max-width: 940px;
        }

        .sec-hdr {
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #0F5C6E;
            margin-bottom: 0.6rem;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid #E2E8F0;
        }

        .model-pill-rf {
            display: inline-block;
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
        }
        .model-pill-lr {
            display: inline-block;
            background: #FFF7ED;
            color: #C2410C;
            border: 1px solid #FED7AA;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
        }

        .risk-box {
            border-radius: 12px;
            padding: 1.05rem 1.25rem;
            margin-top: 0.35rem;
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
            font-size: 1.0rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .risk-body {
            font-size: 0.89rem;
            line-height: 1.52;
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
            padding: 0.85rem 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        }
        .kpi-lbl {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .kpi-val {
            font-size: 1.22rem;
            font-weight: 700;
            color: #0F294A;
            margin-top: 0.15rem;
        }
        .kpi-sub {
            font-size: 0.75rem;
            color: #64748B;
            margin-top: 0.12rem;
        }

        .footer-note {
            font-size: 0.82rem;
            color: #475569;
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1.15rem;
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
# 2. LOCKED RANDOM FOREST SHAP ARTIFACT & LOGISTIC REGRESSION PARAMETERS
# =============================================================================
RF_BASE_RATE = 0.2028
RF_YOUDEN = 0.261  # Locked OOF Youden threshold for RF (NPV 86.0%)

LR_BASE_RATE = 0.203  # Cohort baseline prevalence (154 / 757)
LR_YOUDEN = 0.195     # Locked OOF Youden threshold for LR (NPV 84.9%)

RF_SHAP_WEIGHTS = {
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
}

# Published Table 2 multivariable logistic regression log-odds slopes (per 1 unit)
LR_BETAS = {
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

# Cohort reference medians/modes from Table 1 for centering LR log-odds
LR_REF = {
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

# Representative numeric values for each dropdown bin so both RF & LR share 1 input panel
LR_BIN_VALUES = {
    "Age": {"< 60": 55.0, "60 \u2013 70": 66.0, "> 70": 74.0},
    "BMI": {"< 25.0": 23.5, "25.0 \u2013 29.9": 27.0, "\u2265 30.0": 32.0, "Not reported": 25.8},
    "PSA": {"< 10.0": 7.5, "10.0 \u2013 20.0": 14.0, "> 20.0": 32.0},
    "Percentage positive biopsy cores": {"< 25%": 16.0, "25% \u2013 50%": 40.0, "> 50%": 70.0, "Not reported": 45.5},
    "Biopsy Gleason grade group": {"GG 1": 1.0, "GG 2": 2.0, "GG 3": 3.0, "GG 4": 4.0, "GG 5": 5.0, "Not reported": 2.0},
    "PI-RADS score": {"1 \u2013 2": 2.0, "3": 3.0, "4": 4.0, "5": 5.0, "Not reported": 4.0},
    "MRI EPE": {"Absent": 0.0, "Present": 1.0, "Not reported": 0.0},
    "MRI SVI": {"Absent": 0.0, "Present": 1.0, "Not reported": 0.0},
    "MRI clinical stage": {"cT1": 1.0, "cT2": 2.0, "cT3 \u2013 cT4": 3.0, "Not reported": 2.0},
    "MRI maximum lesion size": {"< 15 mm": 11.0, "15 \u2013 24 mm": 19.0, "\u2265 25 mm": 30.0, "Not reported": 17.0},
    "Preoperative prostate volume (cc)": {"< 35 cc": 28.0, "35 \u2013 50 cc": 42.0, "> 50 cc": 65.0, "Not reported": 40.0},
    "PSMA SUVmax": {"< 5.0": 3.5, "5.0 \u2013 9.9": 7.5, "10.0 \u2013 14.9": 12.5, "\u2265 15.0": 20.0, "Not reported": 9.0},
    "PSMA EPE": {"Absent": 0.0, "Present": 1.0},
    "PSMA SVI": {"Absent": 0.0, "Present": 1.0},
}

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


def compute_lr_prediction(selected_bins: dict):
    """Compute Table 2 multivariable logistic regression probability & additive probability-scale shifts."""
    base_logit = math.log(LR_BASE_RATE / (1.0 - LR_BASE_RATE))
    deltas = {}
    total_delta = 0.0
    for feat, bin_label in selected_bins.items():
        num_val = LR_BIN_VALUES[feat][bin_label]
        d = LR_BETAS[feat] * (num_val - LR_REF[feat])
        deltas[feat] = d
        total_delta += d

    logit = base_logit + total_delta
    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
    scale = (prob - LR_BASE_RATE) / total_delta if abs(total_delta) > 1e-9 else 0.0
    prob_contribs = {feat: d * scale for feat, d in deltas.items()}
    return prob, prob_contribs


# =============================================================================
# 3. PLOTLY CHARTS
# =============================================================================
def build_mini_gauge(prob_pct: float, base_pct: float, cutoff_pct: float, accent: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=prob_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 36, "color": "#0F294A"}},
            delta={
                "reference": base_pct,
                "valueformat": "+.1f",
                "suffix": "% vs. base",
                "increasing": {"color": "#DC2626"},
                "decreasing": {"color": "#15803D"},
                "font": {"size": 12},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickvals": [0, 25, 50, 75, 100],
                    "ticktext": ["0%", "25%", "50%", "75%", "100%"],
                },
                "bar": {"color": accent, "thickness": 0.30},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 11], "color": "#F0FDF4"},
                    {"range": [11, cutoff_pct], "color": "#FEFCE8"},
                    {"range": [cutoff_pct, 100], "color": "#FEF2F2"},
                ],
                "threshold": {
                    "line": {"color": "#0F294A", "width": 3},
                    "thickness": 0.82,
                    "value": cutoff_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=215,
        margin=dict(l=16, r=16, t=12, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
    )
    return fig


def build_dual_contrib_chart(rf_contribs: dict, lr_contribs: dict) -> go.Figure:
    ranked = sorted(
        rf_contribs.keys(),
        key=lambda k: max(abs(rf_contribs[k]), abs(lr_contribs[k])),
        reverse=True,
    )[:10]
    ranked = list(reversed(ranked))

    rf_vals = [rf_contribs[k] * 100.0 for k in ranked]
    lr_vals = [lr_contribs[k] * 100.0 for k in ranked]
    max_abs = max([abs(v) for v in rf_vals + lr_vals] + [2.0])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Random Forest (Locked SHAP)",
            y=ranked,
            x=rf_vals,
            orientation="h",
            marker_color="#1D4ED8",
            text=[f"{v:+.1f}" for v in rf_vals],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>RF SHAP: %{x:+.2f} pp<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Logistic Regression (Table 2)",
            y=ranked,
            x=lr_vals,
            orientation="h",
            marker_color="#EA580C",
            text=[f"{v:+.1f}" for v in lr_vals],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>LR Shift: %{x:+.2f} pp<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        title=dict(
            text="Side-by-Side Feature Contributions: Random Forest (SHAP) vs. Logistic Regression",
            font=dict(size=13.5, color="#0F294A"),
            x=0,
        ),
        xaxis=dict(
            title="Shift in Predicted PSM Risk (percentage points)",
            zeroline=True,
            zerolinewidth=1.5,
            zerolinecolor="#64748B",
            gridcolor="#E2E8F0",
            range=[-max_abs * 1.38, max_abs * 1.38],
        ),
        yaxis=dict(title="", tickfont=dict(size=11.5, color="#1E293B")),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        height=395,
        margin=dict(l=8, r=32, t=58, b=38),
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
        yaxis=dict(title="Holdout Test AUC", range=[0.45, 0.88], gridcolor="#E2E8F0", tickformat=".2f"),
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
            <span class="badge badge-info">Simultaneous Random Forest (SHAP) & Logistic Regression</span>
            <span class="badge badge-info">TRIPOD+AI · N = 757 RARP Cohort</span>
        </div>
        <div class="hero-title">Preoperative Positive Surgical Margin (PSM) Risk Calculator</div>
        <p class="hero-sub">
            Displays side-by-side preoperative PSM risk estimates from the locked <strong>Random Forest</strong> model
            (bin-averaged probability-scale SHAP weights; n = 605 development split; holdout AUC 0.708) alongside the
            <strong>Multivariable Logistic Regression</strong> model (DeLong <em>p</em> = 0.189; identical Brier score 0.147).
            Intended for preoperative risk counseling and hypothesis generation—<strong>not</strong> to direct nerve-sparing.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# 5. MAIN TABS
# =============================================================================
tab_calc, tab_perf, tab_methods = st.tabs(
    ["🧮 Dual Risk Calculator", "📊 Validation & Modality Value", "📘 Methodology & Limitations"]
)

with tab_calc:
    left_col, right_col = st.columns([0.96, 1.24], gap="large")

    with left_col:
        # Card 1: Clinical & Biopsy
        with st.container(border=True):
            hdr1, hdr2 = st.columns([3, 1])
            with hdr1:
                st.markdown('<div class="sec-hdr">1. Clinical & Biopsy (5 Predictors)</div>', unsafe_allow_html=True)
            with hdr2:
                st.button("Reset", on_click=reset_inputs, use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                age = st.selectbox("Age (years)", list(RF_SHAP_WEIGHTS["Age"].keys()), key="age")
                psa = st.selectbox("Preoperative PSA (ng/mL)", list(RF_SHAP_WEIGHTS["PSA"].keys()), key="psa")
            with c2:
                bmi = st.selectbox("BMI (kg/m²)", list(RF_SHAP_WEIGHTS["BMI"].keys()), key="bmi")
                cores = st.selectbox("Positive Biopsy Cores (%)", list(RF_SHAP_WEIGHTS["Percentage positive biopsy cores"].keys()), key="cores")

            gg = st.selectbox(
                "Biopsy ISUP Grade Group",
                list(RF_SHAP_WEIGHTS["Biopsy Gleason grade group"].keys()),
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
            st.markdown('<div class="sec-hdr">2. Multiparametric MRI (6 Predictors)</div>', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            with m1:
                pirads = st.selectbox("PI-RADS Score (v2 / v2.1)", list(RF_SHAP_WEIGHTS["PI-RADS score"].keys()), key="pirads")
                mri_stage = st.selectbox("MRI Clinical Stage", list(RF_SHAP_WEIGHTS["MRI clinical stage"].keys()), key="mri_stage")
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
                lesion = st.selectbox("MRI Max Lesion Size", list(RF_SHAP_WEIGHTS["MRI maximum lesion size"].keys()), key="lesion")
                vol = st.selectbox(
                    "Preoperative Prostate Volume",
                    list(RF_SHAP_WEIGHTS["Preoperative prostate volume (cc)"].keys()),
                    key="vol",
                    help="Derived from preoperative MRI report (not RP specimen weight).",
                )

        # Card 3: PSMA PET/CT
        with st.container(border=True):
            st.markdown('<div class="sec-hdr">3. ⁶⁸Ga-PSMA PET/CT (3 Predictors)</div>', unsafe_allow_html=True)
            st.caption("Routinely reported PSMA PET/CT variables added ΔAUC +0.006 (p = 0.585) over clinical + mpMRI.")
            p1, p2 = st.columns(2)
            with p1:
                suv = st.selectbox("PSMA SUVmax", list(RF_SHAP_WEIGHTS["PSMA SUVmax"].keys()), key="suv")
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

    # Map hierarchical dropdowns to mutually exclusive keys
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

    # --- 1. Random Forest (Exact Locked SHAP Weights) ---
    rf_contribs = {feat: float(RF_SHAP_WEIGHTS[feat][val]) for feat, val in selected.items()}
    rf_shap_sum = sum(rf_contribs.values())
    rf_prob = max(0.0, min(1.0, RF_BASE_RATE + rf_shap_sum))
    rf_pct = rf_prob * 100.0

    # --- 2. Logistic Regression (Table 2 Multivariable Odds Ratios) ---
    lr_prob, lr_contribs = compute_lr_prediction(selected)
    lr_pct = max(0.0, min(1.0, lr_prob)) * 100.0

    with right_col:
        # Side-by-side Gauges
        g1, g2 = st.columns(2, gap="medium")
        with g1:
            with st.container(border=True):
                st.markdown('<span class="model-pill-rf">Random Forest (SHAP) · Holdout AUC 0.708</span>', unsafe_allow_html=True)
                st.plotly_chart(
                    build_mini_gauge(rf_pct, RF_BASE_RATE * 100.0, RF_YOUDEN * 100.0, "#1D4ED8"),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
                st.caption("OOF Youden cutoff: **26.1%** · NPV **86.0%** · Cal. slope **1.13**")

        with g2:
            with st.container(border=True):
                st.markdown('<span class="model-pill-lr">Logistic Regression (Table 2) · Holdout AUC 0.660</span>', unsafe_allow_html=True)
                st.plotly_chart(
                    build_mini_gauge(lr_pct, LR_BASE_RATE * 100.0, LR_YOUDEN * 100.0, "#EA580C"),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
                st.caption("OOF Youden cutoff: **19.5%** · NPV **84.9%** · Cal. slope **0.92**")

        # Concordance / Risk Context Banner
        with st.container(border=True):
            rf_high = rf_pct >= RF_YOUDEN * 100.0
            lr_high = lr_pct >= LR_YOUDEN * 100.0

            if not rf_high and not lr_high and rf_pct < 15.0:
                st.markdown(
                    f"""
                    <div class="risk-box risk-low">
                        <div class="risk-title">Concordant Lower Predicted Risk (RF {rf_pct:.1f}% · LR {lr_pct:.1f}%)</div>
                        <p class="risk-body">
                            Both models fall below their out-of-fold Youden thresholds (26.1% RF / 19.5% LR) and below cohort baseline (20.3%).
                            <strong>Clinical caveat:</strong> NPV at the Youden threshold is 86.0% (RF) / 84.9% (LR)—roughly 1 in 7 patients
                            classified as lower risk still had a PSM. A lower estimate does <em>not</em> automatically qualify a patient for
                            bilateral intrafascial nerve sparing.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif rf_high and lr_high:
                st.markdown(
                    f"""
                    <div class="risk-box risk-high">
                        <div class="risk-title">Concordant Elevated Predicted Risk (RF {rf_pct:.1f}% · LR {lr_pct:.1f}%)</div>
                        <p class="risk-body">
                            Both models meet or exceed their locked Youden cutoffs within the DCA net-benefit range. Supports structured
                            preoperative counseling regarding elevated margin risk and multimodal expectations. <strong>Important:</strong>
                            PSM is not synonymous with neurovascular bundle invasion or an automatic mandate for adjuvant therapy, and
                            patient-level predictions cannot localize side-specific or apical margins.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="risk-box risk-mod">
                        <div class="risk-title">Moderate / Borderline Predicted Risk (RF {rf_pct:.1f}% · LR {lr_pct:.1f}%)</div>
                        <p class="risk-body">
                            Estimates sit near the cohort baseline (20.3%) or straddle the RF (26.1%) and LR (19.5%) Youden cutoffs within
                            the primary DCA net-benefit zone (11%–43%). May inform nuanced preoperative counseling alongside focal mpMRI
                            anatomy, quadrant biopsy mapping, and patient functional priorities.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Dual Feature Contributions Card
        with st.container(border=True):
            st.plotly_chart(
                build_dual_contrib_chart(rf_contribs, lr_contribs),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.caption(
                f"RF: baseline ({RF_BASE_RATE*100:.2f}%) + SHAP sum ({rf_shap_sum*100:+.2f} pp) = {rf_pct:.1f}%. "
                f"LR: baseline ({LR_BASE_RATE*100:.1f}%) adjusted via Table 2 multivariable odds ratios = {lr_pct:.1f}%. "
                "Contributions represent statistical associations (not causal effects)."
            )

            with st.expander("View all 14 predictor contributions (RF SHAP vs. LR)"):
                detail_df = pd.DataFrame(
                    [
                        {
                            "Predictor": feat,
                            "Selected Category": selected[feat],
                            "RF SHAP (pp)": f"{rf_contribs[feat]*100:+.2f}",
                            "LR Shift (pp)": f"{lr_contribs[feat]*100:+.2f}",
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
                <div class="kpi-lbl">RF Holdout AUC</div>
                <div class="kpi-val">0.708</div>
                <div class="kpi-sub">95% CI: 0.599–0.810 (CV: 0.730)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-lbl">LR Holdout AUC</div>
                <div class="kpi-val">0.660</div>
                <div class="kpi-sub">95% CI: 0.544–0.778 (p = 0.189)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-lbl">Calibration (RF / LR)</div>
                <div class="kpi-val">1.13 / 0.92</div>
                <div class="kpi-sub">Identical Brier score: 0.147</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-lbl">mpMRI vs. PSMA ΔAUC</div>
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
            st.markdown('<div class="sec-hdr">Full-Model Comparison (Table 3)</div>', unsafe_allow_html=True)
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
                "logistic regression (p = 0.189). DCA demonstrated net clinical benefit for RF over treat-all and treat-none "
                "strategies at threshold probabilities of 0.07–0.08, 0.11–0.43, and 0.46–0.50."
            )

with tab_methods:
    with st.container(border=True):
        st.markdown('<div class="sec-hdr">Study Design, Dual-Model Formulation & Limitations</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Cohort & Design:** Retrospective analysis of a prospectively maintained single-institution RARP registry
              (N = 757; 605 training / 152 holdout; 154 PSM events [20.3%]; 49.1% NCCN high or very-high risk). Reported per TRIPOD+AI guidelines.
            - **Why Both RF and LR Are Displayed:** In holdout validation, Random Forest was not statistically superior to
              L2-regularized Logistic Regression (DeLong *p* = 0.189), and both achieved an identical Brier score (0.147). Displaying both
              estimates simultaneously makes cross-architecture agreement and uncertainty transparent.
            - **Model Formulations:**
              - *Random Forest (SHAP):* Uses exact bin-averaged probability-scale SHAP weights extracted from the locked development-split
                Random Forest (`n = 605`, `123` events, base rate `20.28%`, `max_depth=6`, `min_samples_leaf=20`, `min_samples_split=10`, `max_features="log2"`).
              - *Logistic Regression:* Uses the manuscript's full-cohort multivariable odds ratios (Table 2) centered at cohort reference medians
                and anchored to the `20.3%` baseline prevalence across the same 14 clinical/imaging bins.
            - **Leakage-Free Preoperative Scope:** All intraoperative variables (nerve-sparing plane performed) and postoperative radical prostatectomy
              pathology features were excluded from model development.
            - **Not Validated for Focal/Side-Specific Planning:** Exploratory apical (n = 69; CV AUC 0.633 vs. holdout 0.884),
              posterior/posterolateral (n = 39; holdout AUC 0.519), and broad-side models (6–9 holdout events) were unstable and cannot localize margin laterality.
            - **Limitations:** Single tertiary referral center, lack of centralized PI-RADS v2/v2.1 re-review, training sample size modestly below the
              14-parameter `pmsampsize` target (605 vs. 768 patients), and unvalidated in cohorts receiving perioperative androgen-receptor pathway inhibitors (e.g., PROTEUS).
            """
        )

# =============================================================================
# 6. RESEARCH-USE DISCLAIMER FOOTER
# =============================================================================
st.markdown(
    """
    <div class="footer-note">
        <strong>Research Use Only & Clinical Disclaimer:</strong> This dual-model calculator is provided for academic peer review,
        preoperative risk counseling discussion, and hypothesis generation. It estimates patient-level PSM risk under the surgical care
        observed in the development cohort and does <strong>not</strong> establish that modifying nerve-sparing planes based on predicted risk
        will reduce positive surgical margins. It should <strong>not</strong> be used to direct nerve-sparing or treatment selection
        (surgery vs. radiotherapy) pending independent multicenter prospective validation.
    </div>
    """,
    unsafe_allow_html=True,
)
