# Generated with AI assistance (Claude, Anthropic)
"""Ensemble Learning Dashboard — Sri Lanka weekly dengue forecasting.

Run:  streamlit run app.py
"""
import glob
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pipeline import FAMILY_COLORS, next_week_features

st.set_page_config(page_title="Dengue Ensemble Dashboard — Sri Lanka", page_icon="🦟", layout="wide")


@st.cache_resource
def load_bundles():
    return {os.path.basename(p)[:-4]: joblib.load(p) for p in sorted(glob.glob("models/*.pkl"))}


bundles = load_bundles()
if not bundles:
    st.error("No trained models found. Run `python train.py` first.")
    st.stop()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🦟 Dengue Ensemble Lab")
st.sidebar.caption("Ensemble learning (bagging · boosting · stacking) and hybrid time-series models for Sri Lankan dengue forecasting.")
order = ["Colombo", "Gampaha", "Kalutara", "Kandy", "Kurunegala", "Jaffna"]
districts = [d for d in order if d in bundles] + [d for d in bundles if d not in order]
district = st.sidebar.selectbox("District", districts)
b = bundles[district]
res = b["results"].copy()
res[["RMSE", "MAE", "MAPE"]] = res[["RMSE", "MAE", "MAPE"]].astype(float)
res = res.sort_values("RMSE")
best = res.index[0]
naive = res.loc["Naive (last week)", "RMSE"]

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Data:** weekly dengue cases by district, Epidemiology Unit, Ministry of Health Sri Lanka "
    "(via `denguedatahub`).  \n**Test set:** last 104 weeks, one-step-ahead forecasts.")

st.title(f"Dengue forecasting — {district} District")

tabs = st.tabs(["📊 Overview", "🏆 Model comparison", "📈 Forecast vs actual",
                "🌲 Ensemble insights", "🔗 Hybrid models", "🗺️ All districts", "🔮 Next-week forecast"])

# ---------------------------------------------------------------- 1. overview
with tabs[0]:
    s = b["series"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest week", f"{int(s.iloc[-1]):,} cases", f"{int(s.iloc[-1] - s.iloc[-2]):+,} vs prev. week", delta_color="inverse")
    short = {"Bagging (Decision Trees)": "Bagged trees", "Hybrid: ARIMA + Random Forest": "ARIMA + RF",
             "Hybrid: ARIMA + XGBoost": "ARIMA + XGB", "Hybrid: average (best ensemble + best TS)": "Avg hybrid",
             "Stacking (RF+XGB+LGBM+Ridge)": "Stacking"}
    c2.metric(f"Best model ({res.loc[best, 'family']})", short.get(best, best), help=best)
    c3.metric("Best test RMSE", f"{res.loc[best, 'RMSE']:.1f}", f"{(res.loc[best, 'RMSE'] / naive - 1) * 100:.0f}% vs naive", delta_color="inverse")
    c4.metric(f"Weeks of data ({s.index.min().year}–{s.index.max().year})", f"{len(s):,}")

    raw, flagged = b["raw"], b["flagged"]
    fig = go.Figure()
    fig.add_scatter(x=raw.index, y=raw, name="Raw", line=dict(color="#bbbbbb", width=1))
    fig.add_scatter(x=s.index, y=s, name="Cleaned", line=dict(color="#1565c0", width=1.6))
    fl = raw[flagged.reindex(raw.index, fill_value=False)]
    fig.add_scatter(x=fl.index, y=fl, mode="markers", name="Reporting error (fixed)", marker=dict(color="#c62828", size=8))
    fig.update_layout(title="Weekly dengue cases", height=380, yaxis_title="cases", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{int(flagged.sum())} weeks with obvious reporting errors (below 20% of neighbouring weeks) were interpolated before modelling.")

    hm = pd.DataFrame({"year": s.index.year, "week": s.index.isocalendar().week.values, "cases": s.values})
    hm = hm.pivot_table(index="year", columns="week", values="cases", aggfunc="sum")
    fig = px.imshow(hm, aspect="auto", color_continuous_scale="Reds", labels=dict(color="cases"),
                    title="Seasonality heatmap — cases by year and week of year")
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 2. comparison
with tabs[1]:
    c1, c2 = st.columns([1, 3])
    metric = c1.radio("Metric", ["RMSE", "MAE", "MAPE"], help="Lower is better. MAPE in %.")
    fams = c1.multiselect("Model families", list(FAMILY_COLORS), default=list(FAMILY_COLORS))
    view = res[res.family.isin(fams)].sort_values(metric)
    fig = px.bar(view.reset_index(names="model"), x=metric, y="model", color="family", orientation="h",
                 color_discrete_map=FAMILY_COLORS, text=view[metric].round(1).values)
    fig.update_yaxes(categoryorder="array", categoryarray=list(view.index[::-1]))
    fig.update_traces(textposition="outside", textangle=0, cliponaxis=False)
    fig.update_layout(height=560, yaxis_title="", title=f"Test {metric} by model")
    c2.plotly_chart(fig, width="stretch")

    fam_best = res.groupby("family")[["RMSE", "MAE", "MAPE"]].min().sort_values("RMSE")
    st.subheader("Best model per family")
    st.dataframe(fam_best.style.format("{:.1f}").highlight_min(color="#c8e6c9"), width="stretch")
    with st.expander("Full leaderboard"):
        st.dataframe(res.style.format({"RMSE": "{:.1f}", "MAE": "{:.1f}", "MAPE": "{:.1f}%"}), width="stretch")

# ---------------------------------------------------------------- 3. forecast vs actual
with tabs[2]:
    default = list(dict.fromkeys([best, "Random Forest", "ARIMA + Fourier"]))
    picks = st.multiselect("Models to plot", list(res.index), default=default)
    dates = b["test_dates"]
    fig = go.Figure()
    fig.add_scatter(x=dates, y=b["y_true"], name="Actual", line=dict(color="black", width=3))
    palette = px.colors.qualitative.D3
    for i, m in enumerate(picks):
        fig.add_scatter(x=dates, y=b["preds"][m], name=m, line=dict(width=1.8, color=palette[i % len(palette)]))
    fig.update_layout(height=430, title="One-step-ahead forecasts on the test period (last 104 weeks)", yaxis_title="cases",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")

    if picks:
        err = pd.DataFrame({m: b["preds"][m] - b["y_true"] for m in picks}, index=dates)
        fig = px.box(err.melt(var_name="model", value_name="error"), x="model", y="error", points="outliers", color="model",
                     color_discrete_sequence=px.colors.qualitative.D3,
                     title="Forecast error distribution (predicted − actual)")
        fig.add_hline(y=0, line_dash="dot")
        fig.update_layout(height=360, xaxis_title="", showlegend=False)
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 4. ensemble insights
with tabs[3]:
    c1, c2, c3 = st.columns(3)
    c1.markdown("#### 🟩 Bagging\nMany models trained **in parallel** on bootstrap samples, predictions averaged. "
                "Reduces **variance**.  \n*Bagged trees, Random Forest, Extra Trees*")
    c2.markdown("#### 🟦 Boosting\nModels trained **sequentially**, each correcting the previous errors. "
                "Reduces **bias**.  \n*AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost*")
    c3.markdown("#### 🟪 Stacking\nBase models' predictions become inputs to a **meta-learner** that learns how to combine them.  \n"
                "*RF + XGBoost + LightGBM + Ridge → Ridge*")
    st.markdown("---")

    c1, c2 = st.columns([3, 2])
    imp_model = c1.selectbox("Feature importance for", list(b["importances"]))
    labels = {"lag1": "Cases 1 week ago", "lag2": "Cases 2 weeks ago", "lag3": "Cases 3 weeks ago", "lag4": "Cases 4 weeks ago",
              "lag52": "Cases 52 weeks ago", "roll4": "4-week average", "roll12": "12-week average", "diff1": "Last week's change",
              "wk_sin": "Season (sin)", "wk_cos": "Season (cos)", "nbr_lag1": f"{b['neighbour']} cases 1 week ago"}
    imp = pd.Series(b["importances"][imp_model])
    imp = (imp / imp.sum()).sort_values()
    fig = px.bar(x=imp.values, y=[labels.get(i, i) for i in imp.index], orientation="h",
                 labels=dict(x="relative importance", y=""), title=f"{imp_model} — what drives the forecast?")
    fig.update_traces(marker_color=FAMILY_COLORS["Bagging" if imp_model in ("Random Forest", "Extra Trees") else "Boosting"])
    fig.update_layout(height=420)
    c1.plotly_chart(fig, width="stretch")

    w = pd.Series(b["stack_weights"]).rename({"rf": "Random Forest", "xgb": "XGBoost", "lgbm": "LightGBM", "ridge": "Ridge"})
    fig = px.bar(x=w.index, y=w.values, labels=dict(x="", y="meta-learner weight"), title="Stacking: how the meta-learner combines models")
    fig.update_traces(marker_color=FAMILY_COLORS["Stacking"])
    fig.update_layout(height=420)
    c2.plotly_chart(fig, width="stretch")
    c2.caption("A large Ridge weight means next week's cases are mostly a linear function of recent weeks.")

# ---------------------------------------------------------------- 5. hybrid
with tabs[4]:
    st.markdown("""
**Residual hybrid (ARIMA + Random Forest / XGBoost)**
1. **ARIMA + Fourier terms** models the trend, autocorrelation and yearly seasonality (linear part).
2. A **tree ensemble** is trained on ARIMA's residuals using the lag features (non-linear part).
3. **Forecast = ARIMA forecast + predicted residual.**

**Random Forest + ANN:** average of a bagging ensemble and a neural network (MLP) on the same tabular features.

**Averaging hybrid:** mean of the best ensemble model and the best time-series model.
""")
    comps = ["ARIMA + Fourier", "Random Forest", "XGBoost", "Neural Network (MLP)", "Hybrid: ARIMA + Random Forest",
             "Hybrid: ARIMA + XGBoost", "Hybrid: Random Forest + ANN (avg)", "Hybrid: average (best ensemble + best TS)"]
    comp = res.loc[[c for c in comps if c in res.index]].reset_index(names="model")
    comp["model"] = comp["model"].str.replace("Hybrid: ", "Hybrid:<br>").str.replace(" (best", "<br>(best")
    fig = px.bar(comp, x="model", y="RMSE", color="family", color_discrete_map=FAMILY_COLORS, text=comp.RMSE.round(1),
                 title="Hybrids vs their components (test RMSE, lower is better)")
    fig.add_hline(y=naive, line_dash="dash", annotation_text="Naive baseline", annotation_position="top left")
    fig.update_layout(height=430, xaxis_title="")
    st.plotly_chart(fig, width="stretch")
    h, a = res.loc["Hybrid: ARIMA + Random Forest", "RMSE"], res.loc["ARIMA + Fourier", "RMSE"]
    r = res.loc["Random Forest", "RMSE"]
    st.info(f"In {district}, ARIMA + Random Forest scores RMSE **{h:.1f}** vs ARIMA alone **{a:.1f}** "
            f"and Random Forest alone **{r:.1f}** ({(1 - h / min(a, r)) * 100:+.0f}% vs the better component).")

# ---------------------------------------------------------------- 6. all districts
with tabs[5]:
    rows, ranks = [], {}
    for d, bb in bundles.items():
        rr = bb["results"].assign(RMSE=lambda x: x.RMSE.astype(float))
        row = rr.groupby("family").RMSE.min()
        row["Winner"] = rr.RMSE.idxmin()
        row.name = d
        rows.append(row)
        ranks[d] = rr.RMSE.rank()
    tbl = pd.DataFrame(rows).loc[districts]
    fam_cols = [c for c in FAMILY_COLORS if c in tbl]
    st.subheader("Best RMSE per model family, by district")
    st.dataframe(tbl[fam_cols + ["Winner"]].style.format("{:.1f}", subset=fam_cols)
                 .highlight_min(axis=1, subset=fam_cols, color="#c8e6c9"), width="stretch")

    rk = pd.DataFrame(ranks)[districts]
    rk = rk.loc[rk.mean(axis=1).sort_values().index]
    fig = px.imshow(rk, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn_r",
                    title="Model rank in each district (1 = best) — sorted by mean rank")
    fig.update_layout(height=560)
    st.plotly_chart(fig, width="stretch")
    wins = tbl["Winner"].value_counts()
    st.success(f"**Most robust model:** {rk.index[0]} (mean rank {rk.iloc[0].mean():.1f}); "
               + ", ".join(f"{m}: {n} win(s)" for m, n in wins.items()))

# ---------------------------------------------------------------- 7. next week
with tabs[6]:
    s = b["series"]
    nxt = b["next_week_date"]
    st.markdown(f"Forecast for the week starting **{nxt:%d %b %Y}**, using the saved `.pkl` models. "
                f"Last observed week: **{int(s.iloc[-1]):,} cases** ({s.index[-1]:%d %b %Y}).")
    nw = pd.Series(b["next_week"]).sort_values(ascending=False)
    fam = res.family.reindex(nw.index).fillna("Bagging")
    fig = px.bar(x=nw.values, y=nw.index, orientation="h", color=fam.values, color_discrete_map=FAMILY_COLORS,
                 labels=dict(x="predicted cases", y="", color="family"), text=nw.round(0).values,
                 title="Next-week forecast by model")
    fig.update_yaxes(categoryorder="array", categoryarray=list(nw.index[::-1]))
    fig.add_vline(x=s.iloc[-1], line_dash="dot", annotation_text="last week")
    fig.update_layout(height=430)
    st.plotly_chart(fig, width="stretch")

    st.subheader("🎛️ What-if: change recent case counts")
    st.caption("Adjust the last observed weeks and see how the ensemble models react.")
    c = st.columns(3)
    w1 = c[0].slider("Cases last week", 0, int(max(s.max(), 50) * 1.5), int(s.iloc[-1]))
    w2 = c[1].slider("Cases 2 weeks ago", 0, int(max(s.max(), 50) * 1.5), int(s.iloc[-2]))
    w3 = c[2].slider("Cases 3 weeks ago", 0, int(max(s.max(), 50) * 1.5), int(s.iloc[-3]))
    s_mod = s.copy()
    s_mod.iloc[-1], s_mod.iloc[-2], s_mod.iloc[-3] = w1, w2, w3
    _, X = next_week_features(s_mod, b["nbr_series"])   # neighbour district kept at observed values
    chosen = [m for m in ["Random Forest", "Bagging (Decision Trees)", "XGBoost", "LightGBM", "CatBoost",
                          "Neural Network (MLP)", "Stacking (RF+XGB+LGBM+Ridge)"] if m in b["models"]]
    wi = pd.Series({m: float(np.expm1(b["models"][m].predict(X[b["features"]])[0])) for m in chosen})
    cols = st.columns(len(chosen))
    for col, m in zip(cols, chosen):
        d = round(wi[m] - b["next_week"][m])
        col.metric(m.replace(" (RF+XGB+LGBM+Ridge)", "").replace(" (Decision Trees)", "").replace("Neural Network (MLP)", "MLP"), f"{wi[m]:.0f}",
                   f"{d:+d} vs observed" if d else None, delta_color="inverse")
