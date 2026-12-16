"""
Step 2: train, tune and evaluate the models, then save them for the app.

    python train.py

Design (matches our slides):
  * Time split: train on 2015-2024, test on 2025-2026 (never touched while tuning).
  * Tuning: forward folds inside the training years (fit on earlier years, check on the next).
  * Models: category-only baseline, logistic regression (main), gradient boosting (challenger).
  * Gradient boosting replaces logistic regression only if it is clearly better on validation.
  * Red/Amber/Green cut-offs are chosen on validation predictions, not on the test years.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, roc_auc_score)

from safecart_core import (CATEGORIES, CATEGORY_SHORT, LookalikeIndex, make_model,
                           rag_flag, tidy_inputs)

HERE = Path(__file__).parent
TRAIN_END = 2024                      # train <= 2024, test 2025-2026
VAL_YEARS = [2020, 2021, 2022, 2023, 2024]
LR_GRID = [{"C": c} for c in (0.1, 0.3, 1.0, 3.0)]
GB_GRID = [{"learning_rate": lr, "max_leaf_nodes": m} for lr in (0.05, 0.1) for m in (15, 31)]
CLEAR_WIN = 0.01                      # boosting must beat logistic PR-AUC by this much
RED_PRECISION = 0.90                  # Red: at least 90% of Red listings should be chemical
GREEN_MAX_MISS = 0.05                 # Green: at most 5% of chemical cases may land in Green
ESC_MIN_CHEM, ESC_MIN_SIM = 4, 0.5    # look-alike escalation rule


def load_alerts() -> pd.DataFrame:
    df = pd.read_csv(HERE / "alerts_5cat.csv.gz", dtype=str, keep_default_na=False)
    df["year"] = df["year"].astype(int)
    df["has_chemical"] = df["has_chemical"].astype(int)
    return df


def xy(df: pd.DataFrame):
    return tidy_inputs(df), df["has_chemical"].to_numpy()


# ---------------------------------------------------------------- metrics
def recall_at_top(y, p, share, seed=0):
    """If moderators check only the top `share` of listings, what share of chemical cases do they catch?"""
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(p)), -p))        # random tie-break (baseline has ties)
    k = max(1, int(round(share * len(p))))
    top = np.zeros(len(p), bool)
    top[order[:k]] = True
    return float(y[top].sum() / max(1, y.sum())), float(y[top].mean())


def score_block(y, p):
    out = {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
           "brier": brier_score_loss(y, p), "f1_at_0_5": f1_score(y, (p >= 0.5).astype(int))}
    for s in (0.1, 0.2, 0.3):
        r, prec = recall_at_top(y, p, s)
        out[f"recall_top_{int(s*100)}"] = r
        out[f"precision_top_{int(s*100)}"] = prec
    return {k: round(float(v), 4) for k, v in out.items()}


def within_category(y, p, cats):
    rows = []
    for c in CATEGORIES:
        m = cats == c
        yc, pc = y[m], p[m]
        if m.sum() == 0:
            continue
        row = {"category": CATEGORY_SHORT[c], "test_alerts": int(m.sum()),
               "chemical_pct": round(float(yc.mean()) * 100, 1)}
        if 0 < yc.sum() < len(yc):
            row["pr_auc"] = round(float(average_precision_score(yc, pc)), 4)
            row["roc_auc"] = round(float(roc_auc_score(yc, pc)), 4)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- forward folds
def forward_fold_predictions(train_df, kind, params):
    """For each validation year v: fit on years < v, predict year v. Returns out-of-fold preds."""
    oof = pd.Series(np.nan, index=train_df.index)
    per_year = {}
    for v in VAL_YEARS:
        fit_part, val_part = train_df[train_df["year"] < v], train_df[train_df["year"] == v]
        Xf, yf = xy(fit_part)
        Xv, yv = xy(val_part)
        p = make_model(kind, params).fit(Xf, yf).predict_proba(Xv)[:, 1]
        oof.loc[val_part.index] = p
        per_year[v] = float(average_precision_score(yv, p))
    return oof, per_year


def tune(train_df, kind, grid):
    results = []
    for params in grid:
        oof, per_year = forward_fold_predictions(train_df, kind, params)
        results.append({"params": params, "mean_pr_auc": float(np.mean(list(per_year.values()))),
                        "per_year": per_year, "oof": oof})
        print(f"  {kind} {params}: mean validation PR-AUC {results[-1]['mean_pr_auc']:.4f}")
    best = max(results, key=lambda r: r["mean_pr_auc"])
    return best, results


def pick_thresholds(y, p):
    """Red = lowest cut with precision >= RED_PRECISION; Green = highest cut keeping 95% recall."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    ok_red = np.where(prec >= RED_PRECISION)[0]
    t_red = float(thr[ok_red[0]]) if len(ok_red) else float(np.quantile(p, 0.9))
    ok_green = np.where(rec >= 1 - GREEN_MAX_MISS)[0]
    t_green = float(thr[ok_green[-1]]) if len(ok_green) else float(np.quantile(p, 0.1))
    if t_green >= t_red:
        t_green = min(t_green, t_red - 0.05)
    return round(t_red, 4), round(t_green, 4)


def flag_summary(y, flags):
    rows = []
    for f in ("Red", "Amber", "Green"):
        m = flags == f
        rows.append({"flag": f, "listings": int(m.sum()), "share_pct": round(float(m.mean()) * 100, 1),
                     "chemical_pct_in_flag": round(float(y[m].mean()) * 100, 1) if m.any() else None,
                     "share_of_all_chemical_pct": round(float(y[m].sum() / y.sum()) * 100, 1)})
    return rows


def main():
    t0 = time.time()
    df = load_alerts()
    train_df = df[df["year"] <= TRAIN_END].copy()
    test_df = df[df["year"] > TRAIN_END].copy()
    print(f"train {len(train_df)} alerts (2015-{TRAIN_END}), test {len(test_df)} alerts "
          f"({TRAIN_END+1}-{df['year'].max()})")

    # ---------- tuning with forward folds ----------
    print("Tuning logistic regression (forward folds)...")
    lr_best, lr_all = tune(train_df, "logistic", LR_GRID)
    print("Tuning gradient boosting (forward folds)...")
    gb_best, gb_all = tune(train_df, "boosting", GB_GRID)
    base_oof, base_years = forward_fold_predictions(train_df, "baseline", {})
    base_val = float(np.mean(list(base_years.values())))

    gb_wins = gb_best["mean_pr_auc"] >= lr_best["mean_pr_auc"] + CLEAR_WIN
    chosen = "boosting" if gb_wins else "logistic"
    chosen_best = gb_best if gb_wins else lr_best
    print(f"Chosen model: {chosen} (boosting clearly better: {gb_wins})")

    # ---------- cut-offs from validation (out-of-fold) predictions ----------
    val_mask = train_df["year"].isin(VAL_YEARS)
    y_val = train_df.loc[val_mask, "has_chemical"].to_numpy()
    p_val = chosen_best["oof"][val_mask].to_numpy()
    t_red, t_green = pick_thresholds(y_val, p_val)
    print(f"Cut-offs from validation: Red >= {t_red}, Green < {t_green}")

    # ---------- final fit on 2015-2024, evaluate once on 2025-2026 ----------
    X_tr, y_tr = xy(train_df)
    X_te, y_te = xy(test_df)
    models = {
        "baseline": make_model("baseline", {}).fit(X_tr, y_tr),
        "logistic": make_model("logistic", lr_best["params"]).fit(X_tr, y_tr),
        "boosting": make_model("boosting", gb_best["params"]).fit(X_tr, y_tr),
    }
    names = {"baseline": "Category-only baseline", "logistic": "Logistic regression",
             "boosting": "Gradient boosting"}
    preds = {k: m.predict_proba(X_te)[:, 1] for k, m in models.items()}
    cats = test_df["category"].to_numpy()

    test_scores = {k: score_block(y_te, p) for k, p in preds.items()}
    within = {k: within_category(y_te, p, cats) for k, p in preds.items()}

    # PR curves + calibration for charts
    curves = []
    for k, p in preds.items():
        prec, rec, _ = precision_recall_curve(y_te, p)
        step = max(1, len(prec) // 150)
        curves += [{"model": names[k], "recall": round(float(r), 4), "precision": round(float(q), 4)}
                   for r, q in zip(rec[::step], prec[::step])]
    calib = []
    for k in ("logistic", "boosting"):
        frac, mean_pred = calibration_curve(y_te, preds[k], n_bins=10, strategy="quantile")
        calib += [{"model": names[k], "predicted": round(float(a), 4), "observed": round(float(b), 4)}
                  for a, b in zip(mean_pred, frac)]

    # ---------- look-alike search: queries = test alerts, index = training alerts ----------
    print("Evaluating look-alike search...")
    idx_train = LookalikeIndex().fit(train_df)
    nn_idx, nn_sim = idx_train.search(test_df, k=5, same_category=True)
    nn_chem = train_df["has_chemical"].to_numpy()[nn_idx]
    same_label = (nn_chem == y_te[:, None]).mean()
    # random neighbours from the same category, for comparison
    cat_rate = train_df.groupby("category")["has_chemical"].mean()
    pc = test_df["category"].map(cat_rate).to_numpy()
    random_same = float(np.mean(np.where(y_te == 1, pc, 1 - pc)))
    lookalike_eval = {
        "precision_at_5_same_hazard_label": round(float(same_label), 4),
        "random_same_category_neighbours": round(random_same, 4),
        "median_top_similarity": round(float(np.median(nn_sim[:, 0])), 4),
    }

    # ---------- final Red/Amber/Green on the test years ----------
    p_dep = preds[chosen]
    flags_score = np.array([rag_flag(p, t_red, t_green)[0] for p in p_dep])
    flags_full = np.array([rag_flag(p, t_red, t_green, int(nc.sum()), float(s[0]),
                                    ESC_MIN_CHEM, ESC_MIN_SIM)[0]
                           for p, nc, s in zip(p_dep, nn_chem, nn_sim)])

    metrics = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "split": {"train_years": f"2015-{TRAIN_END}", "test_years": f"{TRAIN_END+1}-{df['year'].max()}",
                  "train_alerts": int(len(train_df)), "test_alerts": int(len(test_df)),
                  "train_chemical_pct": round(float(y_tr.mean()) * 100, 1),
                  "test_chemical_pct": round(float(y_te.mean()) * 100, 1),
                  "validation_years": VAL_YEARS},
        "tuning": {
            "logistic": [{"params": r["params"], "mean_pr_auc": round(r["mean_pr_auc"], 4)} for r in lr_all],
            "boosting": [{"params": r["params"], "mean_pr_auc": round(r["mean_pr_auc"], 4)} for r in gb_all],
            "baseline_mean_pr_auc": round(base_val, 4),
            "best_logistic": lr_best["params"], "best_boosting": gb_best["params"],
            "per_year": {"Category-only baseline": base_years,
                         "Logistic regression": lr_best["per_year"],
                         "Gradient boosting": gb_best["per_year"]},
        },
        "chosen_model": chosen, "chosen_model_name": names[chosen], "boosting_clearly_better": bool(gb_wins),
        "test": {names[k]: v for k, v in test_scores.items()},
        "within_category": {names[k]: v for k, v in within.items()},
        "pr_curves": curves, "calibration": calib,
        "thresholds": {"red": t_red, "green": t_green, "red_precision_target": RED_PRECISION,
                       "green_max_miss": GREEN_MAX_MISS, "escalate_min_chemical": ESC_MIN_CHEM,
                       "escalate_min_similarity": ESC_MIN_SIM},
        "flags_test_score_only": flag_summary(y_te, flags_score),
        "flags_test_with_lookalikes": flag_summary(y_te, flags_full),
        "lookalike": lookalike_eval,
        "top_weights": models["logistic"].top_weights(12).round(3).to_dict(orient="records"),
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=1))
    joblib.dump({"models": models, "chosen": chosen, "t_red": t_red, "t_green": t_green,
                 "esc": (ESC_MIN_CHEM, ESC_MIN_SIM)},
                HERE / "safecart_models.joblib", compress=3)

    print("\nTEST RESULTS (2025-2026):")
    print(pd.DataFrame(metrics["test"]).T[["pr_auc", "roc_auc", "brier", "recall_top_20", "f1_at_0_5"]])
    print("\nLook-alike:", lookalike_eval)
    print("\nFlags with look-alikes:", pd.DataFrame(metrics["flags_test_with_lookalikes"]).to_string())
    print(f"\nDone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
