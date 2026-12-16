"""
Step 1: clean the raw EU Safety Gate export (same steps as our EDA notebook).

    python prepare_data.py "PDS EU-DATASET.xlsx"

Writes:
    alerts_5cat.csv.gz   cleaned alerts in our five categories (used by training + app)
    eda.json             summary numbers and chart data for the app's data tab
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from safecart_core import CATEGORIES, CATEGORY_SHORT, PLACEHOLDERS

HERE = Path(__file__).parent


def read_raw(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, dtype=str, keep_default_na=False, na_values=[""])
    # Opendatasoft CSV exports use ';'
    return pd.read_csv(path, dtype=str, sep=None, engine="python",
                       keep_default_na=False, na_values=[""])


def main(path: str) -> None:
    raw = read_raw(path)
    raw.columns = [c.strip() for c in raw.columns]
    raw_rows, raw_cols = raw.shape
    df = raw.copy()

    # Dates (text -> real dates)
    df["alert_date"] = pd.to_datetime(df["Alert date (week)"].str[:10], format="%Y-%m-%d")
    df["year"] = df["alert_date"].dt.year
    df["modified"] = pd.to_datetime(df["Alert modification date (week)"], utc=True, errors="coerce")

    # Alert number is NOT unique: keep the latest edit of each repeated alert
    repeated = int(df["Alert number"].duplicated().sum())
    df = df.sort_values("modified")
    df = df[~df["Alert number"].duplicated(keep="last")].sort_index()
    rows_after_dedupe = len(df)

    # Target: does the risk type contain the "Chemical" tag?
    df["has_chemical"] = df["Alert/risk type"].fillna("").str.contains("Chemical").astype(int)
    df["n_risk_tags"] = df["Alert/risk type"].fillna("").str.count(",") + 1

    # Missing in disguise
    brand_l = df["Product brand"].fillna("").str.strip().str.lower()
    brand_unknown = brand_l.isin(PLACEHOLDERS)

    # ---------- summary numbers for the app ----------
    target = df[df["Product category"].isin(CATEGORIES)].copy()
    named_brands = brand_l[~brand_unknown].value_counts()
    eda = {
        "raw_rows": int(raw_rows), "raw_columns": int(raw_cols),
        "repeated_alert_numbers": repeated, "rows_after_dedupe": int(rows_after_dedupe),
        "rows_5cat": int(len(target)),
        "first_date": str(df["alert_date"].min().date()), "last_date": str(df["alert_date"].max().date()),
        "chemical_share_5cat": round(float(target["has_chemical"].mean()) * 100, 1),
        "pakistan_origin": int((df["Country of origin"] == "Pakistan").sum()),
        "pakistan_origin_5cat": int((target["Country of origin"] == "Pakistan").sum()),
        "counterfeit_unknown": int((df["Is the product counterfeit"] == "Unknown").sum()),
        "brand_unknown": int(brand_unknown.sum()),
        "brands_seen_once_pct": round(float((named_brands == 1).mean()) * 100, 1),
        "multi_tag_pct": round(float((df["n_risk_tags"] > 1).mean()) * 100, 1),
        "countries_of_origin": int(df["Country of origin"].nunique()),
        "with_image": int(df["URL of main product image"].notna().sum()),
    }

    years = sorted(df["year"].unique())
    all_year = df.groupby("year").size()
    t_year = target.groupby("year").size()
    eda["alerts_per_year"] = [
        {"year": int(y), "group": g, "alerts": int(v)}
        for y in years
        for g, v in (("Our five categories", t_year.get(y, 0)),
                     ("All other categories", all_year.get(y, 0) - t_year.get(y, 0)))
    ]

    chem_by_cat = target.groupby("Product category")["has_chemical"].agg(["mean", "size"])
    eda["chemical_by_category"] = [
        {"category": CATEGORY_SHORT[c], "alerts": int(r["size"]), "chemical_pct": round(r["mean"] * 100, 1)}
        for c, r in chem_by_cat.iterrows()
    ]

    rate = target.pivot_table(index="year", columns="Product category", values="has_chemical", aggfunc="mean")
    old_mix = target[target["year"] <= 2022]["Product category"].value_counts(normalize=True)
    actual = target.groupby("year")["has_chemical"].mean() * 100
    fixed = (rate * old_mix).sum(axis=1) * 100
    eda["chemical_share_trend"] = (
        [{"year": int(y), "series": "Actual", "pct": round(float(v), 1)} for y, v in actual.items()]
        + [{"year": int(y), "series": "If category mix stayed as 2015-2022", "pct": round(float(v), 1)}
           for y, v in fixed.items()])

    mix = pd.crosstab(target["year"], target["Product category"], normalize="index") * 100
    eda["category_mix"] = [
        {"year": int(y), "category": CATEGORY_SHORT[c], "pct": round(float(mix.loc[y, c]), 1)}
        for y in mix.index for c in mix.columns]

    origins = target["Country of origin"].value_counts().head(10)
    eda["top_origins_5cat"] = [{"origin": o, "alerts": int(n)} for o, n in origins.items()]

    cols = {"Alert/risk description": "Alert description", "Product barcode": "Barcode",
            "Product brand": "Brand", "URL of main product image": "Main image"}
    miss = df[list(cols)].isna().groupby(df["year"]).mean() * 100
    eda["missing_by_year"] = [
        {"year": int(y), "field": cols[c], "pct_empty": round(float(miss.loc[y, c]), 1)}
        for y in miss.index for c in miss.columns]

    # ---------- cleaned five-category table ----------
    out = pd.DataFrame({
        "alert_number": target["Alert number"],
        "alert_date": target["alert_date"].dt.date.astype(str),
        "year": target["year"].astype(int),
        "category": target["Product category"],
        "product_type": target["Product type"],
        "product_name": target["Product name"],
        "product_description": target["Product description"],
        "brand": target["Product brand"],
        "origin": target["Country of origin"],
        "counterfeit": target["Is the product counterfeit"],
        "risk_type": target["Alert/risk type"],
        "risk_level": target["Alert/risk level"],
        "submitted_by": target["Alert submitted by"],
        "has_chemical": target["has_chemical"],
        "image_url": target["URL of main product image"],
        "alert_url": target["URL of the RAPEX data"],
    })
    out.to_csv(HERE / "alerts_5cat.csv.gz", index=False, compression="gzip")
    (HERE / "eda.json").write_text(json.dumps(eda, indent=1))

    print(f"raw: {raw_rows} rows x {raw_cols} columns")
    print(f"repeated alert numbers: {repeated} -> {rows_after_dedupe} rows")
    print(f"five categories: {len(out)} rows, chemical share {eda['chemical_share_5cat']}%")
    print(out["year"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "PDS EU-DATASET.xlsx")
