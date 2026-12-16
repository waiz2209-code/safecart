"""
SafeCart: smart hazard triage and look-alike search for online marketplace listings.
Streamlit app. Run locally with:  streamlit run app.py
"""
import html
import io
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from safecart_core import (CATEGORIES, CATEGORY_SHORT, LookalikeIndex, make_model, rag_flag,
                           tidy_inputs)

HERE = Path(__file__).parent
SHORT_TO_FULL = {v: k for k, v in CATEGORY_SHORT.items()}
FLAG_COLOURS = {"Red": "#A61E4D", "Amber": "#C9971C", "Green": "#2E6B4A"}
FLAG_TEXT = {"Red": "#FBEFF3", "Amber": "#16241D", "Green": "#F3F8F4"}
MODEL_SCALE = alt.Scale(domain=["Logistic regression", "Gradient boosting", "Category-only baseline"],
                        range=["#A61E4D", "#2E6B4A", "#9AA8A0"])
CAT_SCALE = alt.Scale(domain=["Cosmetics", "Toys", "Jewellery", "Childcare", "Electrical"],
                      range=["#A61E4D", "#2E6B4A", "#C9971C", "#6B4E8C", "#5B6A62"])
FLAG_ACTION = {
    "Red": "Check this listing first. Hold it until a moderator reviews it.",
    "Amber": "Review when the Red queue is clear. Ask the seller for test reports if unsure.",
    "Green": "Lower priority. Green means less likely, not proven safe.",
}

st.set_page_config(page_title="SafeCart", page_icon="🛒", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
h1, h2, h3 {letter-spacing: -0.01em;}
.flag-card {border-radius: 16px; padding: 22px 26px; margin-bottom: 8px;}
.flag-card .big {font-size: 2.2rem; font-weight: 800; line-height: 1.1;}
.flag-card .small {font-size: 1.02rem; opacity: 0.95; margin-top: 6px;}
.mono {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85rem; color: #5B6A62;}
.look {border: 1px solid #D5DED6; border-radius: 14px; padding: 12px; background: #FDFEFC; height: 100%;}
.look img {width: 100%; height: 140px; object-fit: contain; background: #EEF3EC; border-radius: 10px;}
.look .noimg {width: 100%; height: 140px; background: repeating-linear-gradient(135deg,#E3EBE1 0 12px,#EEF3EC 12px 24px);
              border-radius: 10px; display:flex; align-items:center; justify-content:center; color:#5B6A62; font-size:0.85rem;}
.look .title {font-weight: 600; margin-top: 8px; font-size: 0.95rem;}
.look .meta {font-size: 0.82rem; color: #45544C; margin-top: 4px;}
.pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ loading
@st.cache_data(show_spinner=False)
def load_alerts() -> pd.DataFrame:
    df = pd.read_csv(HERE / "alerts_5cat.csv.gz", dtype=str, keep_default_na=False)
    df["year"] = df["year"].astype(int)
    df["has_chemical"] = df["has_chemical"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    return json.loads((HERE / name).read_text())


@st.cache_resource(show_spinner="Loading the SafeCart models...")
def load_models():
    metrics = load_json("metrics.json")
    try:
        bundle = joblib.load(HERE / "safecart_models.joblib")
        models = bundle["models"]
    except Exception:
        # Library versions differ on the server: rebuild from the same data and settings.
        df = load_alerts()
        train = df[df["year"] <= int(metrics["split"]["train_years"][-4:])]
        X, y = tidy_inputs(train), train["has_chemical"].to_numpy()
        models = {"baseline": make_model("baseline", {}).fit(X, y),
                  "logistic": make_model("logistic", metrics["tuning"]["best_logistic"]).fit(X, y),
                  "boosting": make_model("boosting", metrics["tuning"]["best_boosting"]).fit(X, y)}
    return models


@st.cache_resource(show_spinner="Building the look-alike index...")
def load_index():
    return LookalikeIndex().fit(load_alerts())


alerts = load_alerts()
metrics = load_json("metrics.json")
eda = load_json("eda.json")
models = load_models()
index = load_index()
CHOSEN = metrics["chosen_model"]
T_RED, T_GREEN = metrics["thresholds"]["red"], metrics["thresholds"]["green"]
ESC_CHEM = metrics["thresholds"]["escalate_min_chemical"]
ESC_SIM = metrics["thresholds"]["escalate_min_similarity"]

origin_counts = alerts["origin"].value_counts()
ORIGINS = ["Unknown", "Pakistan", "People's Republic of China"] + sorted(
    o for o in origin_counts.index if o not in ("Unknown", "Pakistan", "People's Republic of China"))


# ------------------------------------------------------------------ scoring
def score_listings(listings: pd.DataFrame) -> pd.DataFrame:
    """listings columns: title, category (full name), product_type, brand, origin, counterfeit, description"""
    raw = pd.DataFrame({
        "category": listings["category"], "product_type": listings["product_type"],
        "brand": listings["brand"], "origin": listings["origin"], "counterfeit": listings["counterfeit"],
    })
    X = tidy_inputs(raw)
    out = listings.copy()
    out["score"] = models[CHOSEN].predict_proba(X)[:, 1]
    out["logistic"] = models["logistic"].predict_proba(X)[:, 1]
    out["boosting"] = models["boosting"].predict_proba(X)[:, 1]
    out["baseline"] = models["baseline"].predict_proba(X)[:, 1]
    q = pd.DataFrame({"category": listings["category"], "product_name": listings["title"],
                      "product_type": listings["product_type"],
                      "product_description": listings.get("description", ""), "brand": listings["brand"]})
    nn_idx, nn_sim = index.search(q, k=5, same_category=True)
    chem = index.alerts_["has_chemical"].to_numpy()[nn_idx]
    out["lookalike_chemical"] = chem.sum(axis=1)
    out["top_similarity"] = nn_sim[:, 0]
    flags = [rag_flag(p, T_RED, T_GREEN, int(c), float(s), ESC_CHEM, ESC_SIM)
             for p, c, s in zip(out["score"], out["lookalike_chemical"], out["top_similarity"])]
    out["flag"] = [f for f, _ in flags]
    out["flag_reason"] = [w for _, w in flags]
    out.attrs["nn_idx"], out.attrs["nn_sim"] = nn_idx, nn_sim
    out.attrs["X"] = X
    return out


def flag_card(flag: str, score: float, reason: str):
    st.markdown(
        f"""<div class="flag-card" style="background:{FLAG_COLOURS[flag]};color:{FLAG_TEXT[flag]}">
        <div class="small">SafeCart flag</div>
        <div class="big">{flag.upper()}</div>
        <div class="small"><b>Chance of a chemical hazard: {score:.0%}</b></div>
        <div class="small">{html.escape(FLAG_ACTION[flag])}</div>
        </div>""", unsafe_allow_html=True)
    st.caption("Why this colour: " + reason)


def lookalike_cards(nn_idx_row, nn_sim_row):
    cols = st.columns(5)
    for col, i, s in zip(cols, nn_idx_row, nn_sim_row):
        a = index.alerts_.iloc[int(i)]
        img = a["image_url"]
        img_html = (f'<img src="{html.escape(img)}" alt="product photo from the EU alert" '
                    f'onerror="this.outerHTML=\'<div class=noimg>no photo</div>\'">'
                    if img.startswith("http") else '<div class="noimg">no photo in the alert</div>')
        chem = a["has_chemical"] == 1
        pill = (f'<span class="pill" style="background:#A61E4D;color:#FBEFF3">Chemical</span>' if chem else
                f'<span class="pill" style="background:#DCE5DA;color:#16241D">Not chemical</span>')
        name = a["product_name"] or a["product_type"] or "(no name)"
        link = (f'<a href="{html.escape(a["alert_url"])}" target="_blank">Open EU alert</a>'
                if a["alert_url"].startswith("http") else "")
        col.markdown(f"""<div class="look">{img_html}
            <div class="title">{html.escape(name[:60])}</div>
            <div class="meta">{pill} &nbsp;{s:.0%} similar</div>
            <div class="meta"><b>Type:</b> {html.escape(a['product_type'][:40])}<br>
            <b>Brand:</b> {html.escape(a['brand'][:30] or 'unknown')}<br>
            <b>Origin:</b> {html.escape(a['origin'][:30])}<br>
            <b>Risk:</b> {html.escape(a['risk_type'][:45])}<br>
            <b>Alert:</b> {html.escape(a['alert_number'])} ({a['alert_date'][:7]})</div>
            <div class="meta">{link}</div></div>""", unsafe_allow_html=True)


def explanation_chart(expl: pd.DataFrame):
    expl = expl.copy()
    expl["label"] = expl["feature"] + ": " + expl["value"].astype(str).str.slice(0, 30)
    chart = alt.Chart(expl).mark_bar(cornerRadius=4).encode(
        x=alt.X("contribution:Q", title="Push on the risk (log-odds, SHAP value)"),
        y=alt.Y("label:N", sort=alt.EncodingSortField("contribution", op="sum", order="descending"), title=None,
              axis=alt.Axis(labelLimit=360)),
        color=alt.condition("datum.contribution > 0", alt.value("#A61E4D"), alt.value("#2E6B4A")),
        tooltip=["feature", "value", alt.Tooltip("contribution:Q", format="+.2f"), "direction"],
    ).properties(height=220)
    st.altair_chart(chart, width="stretch")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🛒 SafeCart")
    st.write("Flags marketplace listings that look like past EU chemical-hazard recalls, "
             "so moderators know **what to check first**.")
    st.markdown(f"""
**How the flag works**
- 🔴 **Red**: score ≥ {T_RED:.2f}
- 🟡 **Amber**: {T_GREEN:.2f} to {T_RED:.2f}
- 🟢 **Green**: score < {T_GREEN:.2f}
- Strong chemical look-alikes ({ESC_CHEM}+ of 5, ≥ {ESC_SIM:.0%} similar) raise the flag one level.
""")
    st.markdown(f"**Model in use:** {metrics['chosen_model_name']}  \n"
                f"**Trained on:** {metrics['split']['train_years']} EU Safety Gate alerts")
    st.divider()
    st.caption("Waiz Jawad (BSEDS-23016) and Saad Ajmal (BSEDS-23070)  \n"
               "Problem Solving with Data Science, ITU Lahore")

st.title("SafeCart")
st.markdown("##### Smart hazard triage and look-alike search for online marketplace listings")

tab_screen, tab_batch, tab_models, tab_data, tab_about = st.tabs(
    ["🔎 Screen a listing", "📋 Batch screening", "📊 Model results", "🗂️ The data", "ℹ️ About & limits"])

# ------------------------------------------------------------------ tab 1: screen one listing
EXAMPLES = {
    "Skin whitening cream": dict(title="Gold whitening night cream 50g", category="Cosmetics",
                                 product_type="skin whitening cream", brand="", origin="Pakistan",
                                 counterfeit="Unknown", description="Fairness cream, 50 g jar."),
    "Glitter slime kit": dict(title="Glitter slime kit, 6 colours", category="Toys", product_type="slime",
                              brand="", origin="People's Republic of China", counterfeit="Unknown",
                              description="Slime set with glitter, 6 pots."),
    "Baby feeding bottle": dict(title="Anti-colic baby bottle 250ml", category="Childcare",
                                product_type="baby bottle", brand="", origin="People's Republic of China",
                                counterfeit="No", description="Plastic feeding bottle, 250 ml."),
    "Wooden stacking toy": dict(title="Wooden stacking toy", category="Toys", product_type="wooden toy",
                                brand="", origin="Germany", counterfeit="No", description="Wooden blocks."),
    "Phone charger": dict(title="Fast USB wall charger 20W", category="Electrical", product_type="charger",
                          brand="", origin="People's Republic of China", counterfeit="Unknown",
                          description="USB charger with plug."),
}

with tab_screen:
    st.markdown("Enter a listing the way a seller would post it. SafeCart scores it, finds the 5 closest "
                "past EU alerts and gives a Red, Amber or Green flag with reasons.")
    ex_cols = st.columns(len(EXAMPLES) + 1)
    ex_cols[0].markdown("**Try an example:**")
    for col, (label, ex) in zip(ex_cols[1:], EXAMPLES.items()):
        if col.button(label, width="stretch"):
            for k, v in ex.items():
                st.session_state[f"in_{k}"] = v
    for k, v in EXAMPLES["Skin whitening cream"].items():
        st.session_state.setdefault(f"in_{k}", v)

    with st.form("listing"):
        c1, c2 = st.columns(2)
        title = c1.text_input("Listing title", key="in_title")
        product_type = c2.text_input("Product type (what the item is)", key="in_product_type",
                                     help="Short words like 'body cream', 'slime', 'earrings', 'charger'.")
        c3, c4, c5, c6 = st.columns(4)
        category = c3.selectbox("Category", list(SHORT_TO_FULL), key="in_category")
        brand = c4.text_input("Brand (leave empty if none)", key="in_brand")
        if st.session_state.get("in_origin") not in ORIGINS:
            st.session_state["in_origin"] = "Unknown"
        origin = c5.selectbox("Country of origin", ORIGINS, key="in_origin")
        counterfeit = c6.selectbox("Counterfeit?", ["Unknown", "No", "Yes"], key="in_counterfeit")
        description = st.text_input("Short description (optional, used for look-alike search)", key="in_description")
        go = st.form_submit_button("Screen this listing", type="primary")

    if go or "screened" in st.session_state:
        st.session_state["screened"] = True
        if not product_type.strip() and not title.strip():
            st.warning("Please enter at least a title or a product type.")
        else:
            listing = pd.DataFrame([{"title": title, "category": SHORT_TO_FULL[category],
                                     "product_type": product_type or title, "brand": brand,
                                     "origin": origin, "counterfeit": counterfeit,
                                     "description": description}])
            res = score_listings(listing)
            r = res.iloc[0]
            left, right = st.columns([1, 1.4])
            with left:
                flag_card(r["flag"], r["score"], r["flag_reason"])
                m1, m2, m3 = st.columns(3)
                m1.metric("Category average", f"{r['baseline']:.0%}", help="The baseline: chemical rate of this "
                          "category in 2015-2024. The model has to do better than this.")
                m2.metric("Logistic regression", f"{r['logistic']:.0%}")
                m3.metric("Gradient boosting", f"{r['boosting']:.0%}")
            with right:
                st.markdown("**Why this score** (SHAP values from the logistic regression)")
                expl = models["logistic"].explain(res.attrs["X"].iloc[[0]])
                explanation_chart(expl)
                ups = expl[expl["contribution"] > 0.05]["feature"].tolist()
                downs = expl[expl["contribution"] < -0.05]["feature"].tolist()
                st.caption(("Raises the risk: " + ", ".join(ups) + ". " if ups else "")
                           + ("Lowers the risk: " + ", ".join(downs) + "." if downs else ""))
            st.markdown(f"#### 5 closest past EU alerts in {category}")
            st.caption(f"{int(r['lookalike_chemical'])} of these 5 were chemical hazards. "
                       "Similarity compares the listing's words with each alert's name, type, "
                       "description and brand.")
            lookalike_cards(res.attrs["nn_idx"][0], res.attrs["nn_sim"][0])

# ------------------------------------------------------------------ tab 2: batch
TEMPLATE = pd.DataFrame([
    {"title": ex["title"], "category": ex["category"], "product_type": ex["product_type"],
     "brand": ex["brand"], "origin": ex["origin"], "counterfeit": ex["counterfeit"],
     "description": ex["description"]} for ex in EXAMPLES.values()])

with tab_batch:
    st.markdown("Screen many listings at once, for example a day's new listings, and get them "
                "**sorted by risk** so the team works from the top.")
    st.download_button("Download a template CSV", TEMPLATE.to_csv(index=False), "safecart_template.csv",
                       "text/csv")
    st.caption("Columns: title, category (Cosmetics, Toys, Jewellery, Childcare, Electrical), product_type, "
               "brand, origin, counterfeit (Yes/No/Unknown), description (optional).")
    up = st.file_uploader("Upload listings (CSV)", type=["csv"])
    use_demo = st.checkbox("Or use the 5 example listings", value=up is None)
    batch = None
    if up is not None:
        try:
            batch = pd.read_csv(up, dtype=str, keep_default_na=False)
        except Exception as e:
            st.error(f"Could not read that file: {e}")
    elif use_demo:
        batch = TEMPLATE.copy()
    if batch is not None:
        batch.columns = [c.strip().lower() for c in batch.columns]
        needed = ["title", "category", "product_type", "brand", "origin", "counterfeit"]
        missing = [c for c in needed if c not in batch.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            if "description" not in batch.columns:
                batch["description"] = ""
            batch["category"] = batch["category"].str.strip().map(
                lambda c: SHORT_TO_FULL.get(c, c if c in CATEGORIES else None))
            bad = batch["category"].isna()
            if bad.any():
                st.warning(f"{int(bad.sum())} rows skipped: category must be one of "
                           + ", ".join(SHORT_TO_FULL) + ".")
            batch = batch[~bad].reset_index(drop=True)
            if len(batch):
                res = score_listings(batch)
                table = res[["flag", "score", "title", "category", "product_type", "brand", "origin",
                             "counterfeit", "lookalike_chemical", "top_similarity", "flag_reason"]].copy()
                table.attrs = {}
                table["category"] = table["category"].map(CATEGORY_SHORT)
                table["score"] = (table["score"] * 100).round(0)
                table["top_similarity"] = (table["top_similarity"] * 100).round(0)
                table = table.sort_values("score", ascending=False).reset_index(drop=True)
                counts = table["flag"].value_counts()
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Listings", len(table))
                k2.metric("🔴 Red", int(counts.get("Red", 0)))
                k3.metric("🟡 Amber", int(counts.get("Amber", 0)))
                k4.metric("🟢 Green", int(counts.get("Green", 0)))
                st.dataframe(table, width="stretch", hide_index=True, column_config={
                    "score": st.column_config.ProgressColumn("Chemical risk", min_value=0, max_value=100,
                                                             format="%.0f%%"),
                    "lookalike_chemical": st.column_config.NumberColumn("Chemical look-alikes (of 5)"),
                    "top_similarity": st.column_config.NumberColumn("Closest match", format="%.0f%%"),
                    "flag_reason": "Why"})
                st.download_button("Download results (CSV)", table.to_csv(index=False),
                                   "safecart_results.csv", "text/csv")

# ------------------------------------------------------------------ tab 3: model results
with tab_models:
    sp = metrics["split"]
    st.markdown(f"""
**How we tested.** Trained on **{sp['train_years']}** ({sp['train_alerts']:,} alerts), tested once on
**{sp['test_years']}** ({sp['test_alerts']:,} alerts) that the models never saw. A random split would flatter us,
because alerts from the same weeks look alike. Settings were tuned with **forward folds** inside the training years
(fit on earlier years, check on the next: {', '.join(map(str, sp['validation_years']))}).
""")
    test = pd.DataFrame(metrics["test"]).T
    show = test[["pr_auc", "roc_auc", "brier", "recall_top_20", "precision_top_20", "f1_at_0_5"]].rename(columns={
        "pr_auc": "PR-AUC (headline)", "roc_auc": "ROC-AUC", "brier": "Brier (lower is better)",
        "recall_top_20": "Recall in top 20%", "precision_top_20": "Precision in top 20%", "f1_at_0_5": "F1 at 0.5"})
    st.markdown("#### Test results on the latest two years")
    st.dataframe(show.style.format("{:.3f}").highlight_max(
        subset=[c for c in show.columns if "Brier" not in c], color="#DCE9DF").highlight_min(
        subset=["Brier (lower is better)"], color="#DCE9DF"), width="stretch")
    best_note = ("Gradient boosting was clearly better on validation, so it is the model in use."
                 if metrics["boosting_clearly_better"] else
                 "Gradient boosting was not clearly better than logistic regression on validation "
                 "(it needed at least +0.01 PR-AUC), so the simpler, explainable logistic regression is in use.")
    st.info(best_note)
    max_recall = min(1.0, 0.2 * sp["test_alerts"] / (sp["test_alerts"] * sp["test_chemical_pct"] / 100))
    st.caption(f"Note: {sp['test_chemical_pct']}% of test alerts are chemical, so checking only the top 20% "
               f"can catch at most {max_recall:.0%} of chemical cases. Precision in the top 20% shows how "
               "clean that queue is.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Precision-recall curves")
        pr = pd.DataFrame(metrics["pr_curves"])
        st.altair_chart(alt.Chart(pr).mark_line(strokeWidth=2.5).encode(
            x=alt.X("recall:Q", title="Recall (share of chemical cases caught)"),
            y=alt.Y("precision:Q", title="Precision (share of flags that are right)", scale=alt.Scale(zero=False)),
            color=alt.Color("model:N", scale=MODEL_SCALE,
                            legend=alt.Legend(orient="bottom")),
        ).properties(height=330), width="stretch")
    with c2:
        st.markdown("#### Calibration: does 80% mean 80%?")
        cal = pd.DataFrame(metrics["calibration"])
        diag = pd.DataFrame({"predicted": [0, 1], "observed": [0, 1]})
        st.altair_chart((alt.Chart(diag).mark_line(strokeDash=[5, 5], color="#9AA8A0").encode(
            x="predicted:Q", y="observed:Q") + alt.Chart(cal).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("predicted:Q", title="Average predicted chance"),
            y=alt.Y("observed:Q", title="Actual share chemical"),
            color=alt.Color("model:N", scale=MODEL_SCALE,
                            legend=alt.Legend(orient="bottom")))).properties(height=330), width="stretch")

    st.markdown("#### Inside each category (the fair test)")
    st.caption("Category alone predicts a lot, so the real question is: inside one category, can the model tell "
               "risky listings from the rest? The baseline gives every listing in a category the same score, "
               "so inside a category its ROC-AUC is 0.5 (a coin flip).")
    wc = []
    for model_name, rows in metrics["within_category"].items():
        if model_name == "Category-only baseline":
            continue
        for r in rows:
            wc.append({"Category": r["category"], "Test alerts": r["test_alerts"],
                       "Chemical %": r["chemical_pct"], "Model": model_name,
                       "ROC-AUC": r.get("roc_auc"), "PR-AUC": r.get("pr_auc")})
    wc = pd.DataFrame(wc)
    if len(wc):
        piv = wc.pivot_table(index=["Category", "Test alerts", "Chemical %"], columns="Model",
                             values=["ROC-AUC", "PR-AUC"]).round(3)
        piv.columns = [f"{m} {s}" for s, m in piv.columns]
        piv = piv.reset_index()
        piv["Baseline PR-AUC"] = (piv["Chemical %"] / 100).round(3)
        st.dataframe(piv, width="stretch", hide_index=True)
        one_class = [r["category"] for r in metrics["within_category"]["Logistic regression"]
                     if "roc_auc" not in r]
        if one_class:
            st.caption(", ".join(one_class) + ": every test alert was chemical, so ranking inside this "
                       "category can't be measured (there is nothing to rank against).")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### Forward folds (validation PR-AUC per year)")
        rows = [{"year": int(y), "model": m, "pr_auc": v}
                for m, d in metrics["tuning"]["per_year"].items() for y, v in d.items()]
        st.altair_chart(alt.Chart(pd.DataFrame(rows)).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("year:O", title="Validation year"), y=alt.Y("pr_auc:Q", title="PR-AUC", scale=alt.Scale(zero=False)),
            color=alt.Color("model:N", scale=MODEL_SCALE,
                            legend=alt.Legend(orient="bottom"))).properties(height=300), width="stretch")
    with c4:
        st.markdown("#### Red / Amber / Green on the test years")
        fl = pd.DataFrame(metrics["flags_test_with_lookalikes"]).rename(columns={
            "flag": "Flag", "listings": "Listings", "share_pct": "% of listings",
            "chemical_pct_in_flag": "% chemical inside", "share_of_all_chemical_pct": "% of all chemical cases"})
        st.dataframe(fl, width="stretch", hide_index=True)
        th = metrics["thresholds"]
        st.caption(f"Cut-offs were chosen on validation years, not on the test: Red needs at least "
                   f"{th['red_precision_target']:.0%} precision, and Green may hold at most "
                   f"{th['green_max_miss']:.0%} of chemical cases.")
        lk = metrics["lookalike"]
        st.markdown("**Look-alike search**")
        st.write(f"Of the 5 closest training alerts, **{lk['precision_at_5_same_hazard_label']:.0%}** share the "
                 f"test alert's hazard label (chemical or not), against "
                 f"{lk['random_same_category_neighbours']:.0%} for 5 random alerts from the same category.")

    with st.expander("Tuning results (every setting we tried)"):
        st.write("Logistic regression (C = how much the weights are allowed to grow):")
        st.dataframe(pd.DataFrame(metrics["tuning"]["logistic"]), hide_index=True)
        st.write("Gradient boosting:")
        st.dataframe(pd.DataFrame(metrics["tuning"]["boosting"]), hide_index=True)
    with st.expander("Biggest logistic regression weights"):
        st.dataframe(pd.DataFrame(metrics["top_weights"]), hide_index=True, width="stretch")
    with st.expander("What each metric means, in plain words"):
        st.markdown("""
- **PR-AUC**: how well chemical cases rise to the top of the list. 1 is perfect; a random guess scores about the share of chemical cases.
- **ROC-AUC**: the chance a random chemical case gets a higher score than a random non-chemical case. 0.5 is a coin flip.
- **Brier score**: average squared gap between the predicted chance and what happened (0 or 1). Lower is better.
- **Recall in top 20%**: if moderators only check the riskiest fifth, the share of all chemical cases they catch.
- **Precision in top 20%**: of that riskiest fifth, the share that really are chemical.
- **Calibration**: if the model says 80%, about 80% of those listings should be chemical.
- **Look-alike agreement (precision@5)**: of the 5 closest past alerts, how many have the same hazard label.
""")

# ------------------------------------------------------------------ tab 4: data
with tab_data:
    st.markdown("Our data is the **EU Safety Gate** (formerly RAPEX): every alert about a dangerous non-food "
                "product filed by national authorities in EU and EEA countries. It is a census of detected "
                "products, not a sample.")
    a, b, c, d = st.columns(4)
    a.metric("Alerts after cleaning", f"{eda['rows_after_dedupe']:,}",
             help=f"{eda['raw_rows']:,} raw rows; {eda['repeated_alert_numbers']} repeated alert numbers "
                  "were older edits, so we kept the latest.")
    b.metric("In our five categories", f"{eda['rows_5cat']:,}")
    c.metric("Date range", f"{eda['first_date'][:4]} to {eda['last_date'][:7]}")
    d.metric("Chemical share (5 categories)", f"{eda['chemical_share_5cat']}%")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Alerts per year")
        st.altair_chart(alt.Chart(pd.DataFrame(eda["alerts_per_year"])).mark_bar().encode(
            x=alt.X("year:O", title=None), y=alt.Y("alerts:Q", title="Alerts"),
            color=alt.Color("group:N", scale=alt.Scale(range=["#C9D5CC", "#A61E4D"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            order=alt.Order("group:N", sort="descending")).properties(height=300), width="stretch")
        st.caption("Alerts jumped from 2023 because authorities checked many more cosmetics. "
                   f"{eda['last_date'][:4]} is a partial year.")
    with c2:
        st.markdown("#### Chemical share by category")
        cb = pd.DataFrame(eda["chemical_by_category"])
        st.altair_chart(alt.Chart(cb).mark_bar(cornerRadius=4, color="#A61E4D").encode(
            x=alt.X("chemical_pct:Q", title="% of alerts with a Chemical tag", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("category:N", sort="-x", title=None),
            tooltip=["category", "alerts", "chemical_pct"]).properties(height=300), width="stretch")
        st.caption("Category alone says a lot, which is why the category-only baseline is the bar to beat.")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### The 2023 jump is mostly the category mix")
        st.altair_chart(alt.Chart(pd.DataFrame(eda["chemical_share_trend"])).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("year:O", title=None), y=alt.Y("pct:Q", title="% chemical"),
            color=alt.Color("series:N", scale=alt.Scale(range=["#A61E4D", "#2E6B4A"]),
                            legend=alt.Legend(orient="bottom", title=None))).properties(height=300), width="stretch")
    with c4:
        st.markdown("#### Category mix per year")
        st.altair_chart(alt.Chart(pd.DataFrame(eda["category_mix"])).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("year:O", title=None), y=alt.Y("pct:Q", title="% of our alerts"),
            color=alt.Color("category:N", scale=CAT_SCALE, legend=alt.Legend(orient="bottom", title=None))).properties(height=300),
            width="stretch")

    st.markdown("#### Key columns")
    st.dataframe(pd.DataFrame([
        ["Product category", "Feature", "Five categories kept"],
        ["Product type", "Feature", "Free text like 'slime' or 'body cream'; we use its words"],
        ["Product brand", "Feature", f"{eda['brands_seen_once_pct']}% of brands appear only once, so rare ones are grouped"],
        ["Country of origin", "Feature", f"{eda['countries_of_origin']} countries; Pakistan in {eda['pakistan_origin']} alerts"],
        ["Is the product counterfeit", "Feature", f"'Unknown' in {eda['counterfeit_unknown']:,} rows, kept as its own value"],
        ["Alert/risk type", "Target", f"1 if it contains 'Chemical'; {eda['multi_tag_pct']}% of alerts have several tags"],
        ["Alert/risk description", "Dropped", "Often names the hazard, so it would leak the answer"],
        ["Alert date", "Split", "Train 2015-2024, test 2025-2026"],
        ["Product name, description, image", "Look-alike search", "Used to find similar past alerts"],
    ], columns=["Column", "Role", "Notes"]), width="stretch", hide_index=True)

    st.markdown("#### Browse the cleaned alerts")
    f1, f2, f3 = st.columns([1, 1, 2])
    fc = f1.multiselect("Category", list(SHORT_TO_FULL), default=[])
    fchem = f2.selectbox("Hazard", ["All", "Chemical only", "Not chemical"])
    fq = f3.text_input("Search name or type", "")
    view = alerts.copy()
    if fc:
        view = view[view["category"].isin([SHORT_TO_FULL[x] for x in fc])]
    if fchem != "All":
        view = view[view["has_chemical"] == (1 if fchem == "Chemical only" else 0)]
    if fq:
        m = (view["product_name"].str.contains(fq, case=False, regex=False)
             | view["product_type"].str.contains(fq, case=False, regex=False))
        view = view[m]
    st.caption(f"{len(view):,} alerts")
    st.dataframe(view[["alert_number", "alert_date", "category", "product_type", "product_name", "brand",
                       "origin", "counterfeit", "risk_type", "has_chemical"]].head(500),
                 width="stretch", hide_index=True)

# ------------------------------------------------------------------ tab 5: about
with tab_about:
    st.markdown(f"""
### The problem
Online marketplaces mostly act **after** a buyer complains, when the product is already sold. Chemical hazards
(lead, mercury, phthalates, cadmium) are the hardest case: you can't see them in a photo, and the harm is slow,
often permanent, and worst for children.

### What SafeCart does
1. **Scores the listing**: the chance of a chemical hazard, using only details a listing has before anyone tests it:
   category, product type, brand, country of origin and counterfeit status.
2. **Finds look-alikes**: the 5 most similar past EU alerts, with photos and links to the official alert.
3. **Flags and explains**: Red, Amber or Green, plus which details pushed the score up or down.

**Stakeholder:** Head of Trust & Safety at an online marketplace. **Users:** listing moderators.

### Models
| Model | Job | Why |
|---|---|---|
| Category-only baseline | Predicts each category's past chemical rate | The bar to beat |
| Logistic regression | Main model on all five features | Clear weights, fast, explainable |
| Gradient boosting | Challenger that can learn interactions | Kept only if clearly better |
| SHAP values | Explains each score | Moderators see the why |
| Look-alike search (TF-IDF + cosine similarity) | 5 closest EU alerts | Evidence from real recalls |
| Red / Amber / Green rules | Turns score + look-alikes into a flag | A work queue for moderators |

### Limits we keep in view
- Every alert is already a dangerous product, so SafeCart separates **chemical hazards from other hazards**,
  not safe from unsafe. Green means "lower priority", never "safe".
- EU data, Pakistani marketplaces: Pakistan is the origin in only {eda['pakistan_origin']} alerts.
- Reporting changed after 2022 (many more cosmetics alerts), so recent trends need care.
- Counterfeit status is "Unknown" in {eda['counterfeit_unknown']:,} rows.
- The chemical tag comes from a keyword search in a field that can hold several tags.
- Look-alike search compares text. Image similarity (CLIP) is a next step; it is too heavy for free hosting.

### Data source
EU Safety Gate open data (alerts {eda['first_date'][:4]} to {eda['last_date'][:7]}), filed by national
market surveillance authorities.

*Team: Waiz Jawad (BSEDS-23016) and Saad Ajmal (BSEDS-23070), Problem Solving with Data Science, ITU Lahore.*
""")
