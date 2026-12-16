"""
SafeCart core: cleaning helpers, features, models, explanations and look-alike search.

Everything the training script and the Streamlit app share lives here, so the app
scores a listing with exactly the same steps used to train and evaluate the models.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

RANDOM_STATE = 42

# The five project categories, exactly as they are spelled in Safety Gate.
CATEGORIES = [
    "Cosmetics",
    "Toys",
    "Jewellery",
    "Childcare articles and children's equipment",
    "Electrical appliances and equipment",
]
CATEGORY_SHORT = {
    "Cosmetics": "Cosmetics",
    "Toys": "Toys",
    "Jewellery": "Jewellery",
    "Childcare articles and children's equipment": "Childcare",
    "Electrical appliances and equipment": "Electrical",
}

# Words that mean "missing" even though the cell is not empty (found during EDA).
PLACEHOLDERS = {"", "unknown", "not specified", "no brand", "-", "n/a", "na", "none", ".",
                "unbranded", "no name", "not known", "brand unknown", "unknown brand"}

# The five model inputs (features). The alert description is NOT here on purpose:
# it usually names the hazard, so it would leak the answer.
FEATURES = ["category", "product_type", "brand", "origin", "counterfeit"]


# ----------------------------------------------------------------------------
# Small cleaning helpers
# ----------------------------------------------------------------------------
def norm_text(value) -> str:
    """Lower case, trim, collapse spaces. Missing becomes an empty string."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip().lower()
    return re.sub(r"\s+", " ", text)


def clean_brand(value) -> str:
    text = norm_text(value)
    return "unknown" if text in PLACEHOLDERS else text


def clean_origin(value) -> str:
    text = str(value).strip() if value is not None and str(value).strip() not in ("", "nan") else ""
    return text if text else "Unknown"


def clean_counterfeit(value) -> str:
    text = norm_text(value)
    if text in ("yes", "true", "1"):
        return "Yes"
    if text in ("no", "false", "0"):
        return "No"
    return "Unknown"


def clean_product_type(value) -> str:
    text = norm_text(value)
    return "" if text in PLACEHOLDERS else text


def tidy_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Put raw listing fields into the exact shape the models expect."""
    out = pd.DataFrame(index=df.index)
    out["category"] = df["category"].astype(str)
    out["product_type"] = df["product_type"].map(clean_product_type)
    out["brand"] = df["brand"].map(clean_brand)
    out["origin"] = df["origin"].map(clean_origin)
    out["counterfeit"] = df["counterfeit"].map(clean_counterfeit)
    return out


# ----------------------------------------------------------------------------
# Rare-level grouping (brands that appear once, tiny countries, rare product types)
# ----------------------------------------------------------------------------
@dataclass
class Grouper:
    """Keeps levels seen at least `min_count` times in training; the rest become `other`."""
    min_count: int
    max_levels: int | None = None
    other: str = "other"
    keep: set = field(default_factory=set)

    def fit(self, values: pd.Series) -> "Grouper":
        counts = values.value_counts()
        counts = counts[counts >= self.min_count]
        if self.max_levels:
            counts = counts.head(self.max_levels)
        self.keep = set(counts.index)
        return self

    def transform(self, values: pd.Series) -> pd.Series:
        return values.where(values.isin(self.keep), self.other)


def first_word_group(product_type: str) -> str:
    """Last word of a product type is usually the noun ("body cream" -> "cream")."""
    words = re.findall(r"[a-z]+", product_type)
    return words[-1] if words else "none"


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class CategoryBaseline:
    """The bar to beat: predicts each category's chemical rate in the training years."""
    name = "Category-only baseline"

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        rates = pd.Series(y, index=X.index).groupby(X["category"]).mean()
        self.rates_ = rates.to_dict()
        self.overall_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = X["category"].map(self.rates_).fillna(self.overall_).to_numpy(dtype=float)
        return np.column_stack([1 - p, p])


class LogisticModel:
    """Main model: one-hot of category/brand/origin/counterfeit + words of the product type."""
    name = "Logistic regression"

    def __init__(self, C: float = 1.0):
        self.C = C

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X.copy()
        Z["brand_g"] = self.brand_grp_.transform(Z["brand"])
        Z["origin_g"] = self.origin_grp_.transform(Z["origin"])
        return Z

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.brand_grp_ = Grouper(min_count=3, other="other brand").fit(X["brand"])
        self.origin_grp_ = Grouper(min_count=10, other="Other country").fit(X["origin"])
        self.columns_ = ColumnTransformer([
            ("onehot", OneHotEncoder(handle_unknown="ignore"),
             ["category", "brand_g", "origin_g", "counterfeit"]),
            ("type_words", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                           token_pattern=r"(?u)\b[a-z][a-z]+\b"),
             "product_type"),
        ])
        self.pipe_ = Pipeline([
            ("columns", self.columns_),
            ("lr", LogisticRegression(C=self.C, max_iter=5000, random_state=RANDOM_STATE)),
        ])
        self.pipe_.fit(self._prep(X), y)
        Xt = self.pipe_.named_steps["columns"].transform(self._prep(X))
        self.mean_ = np.asarray(Xt.mean(axis=0)).ravel()   # average training row (SHAP base)
        self.feature_names_ = self.pipe_.named_steps["columns"].get_feature_names_out()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe_.predict_proba(self._prep(X))

    # -- Exact SHAP values for a linear model: coef * (x - average x), on the log-odds scale.
    def explain(self, X_row: pd.DataFrame) -> pd.DataFrame:
        Z = self._prep(X_row)
        x = self.pipe_.named_steps["columns"].transform(Z)
        x = np.asarray(x.todense()).ravel() if hasattr(x, "todense") else np.asarray(x).ravel()
        coef = self.pipe_.named_steps["lr"].coef_.ravel()
        contrib = coef * (x - self.mean_)
        names = self.feature_names_
        groups = {
            "Category": "onehot__category_",
            "Brand": "onehot__brand_g_",
            "Country of origin": "onehot__origin_g_",
            "Counterfeit status": "onehot__counterfeit_",
            "Product type words": "type_words__",
        }
        row = Z.iloc[0]
        shown = {
            "Category": CATEGORY_SHORT.get(row["category"], row["category"]),
            "Brand": row["brand_g"],
            "Country of origin": row["origin_g"],
            "Counterfeit status": row["counterfeit"],
            "Product type words": row["product_type"] or "(empty)",
        }
        rows = []
        for label, prefix in groups.items():
            mask = np.array([n.startswith(prefix) for n in names])
            rows.append({"feature": label, "value": shown[label],
                         "contribution": float(contrib[mask].sum())})
        out = pd.DataFrame(rows)
        out["direction"] = np.where(out["contribution"] >= 0, "raises risk", "lowers risk")
        return out.sort_values("contribution", key=np.abs, ascending=False).reset_index(drop=True)

    def top_weights(self, n: int = 15) -> pd.DataFrame:
        coef = self.pipe_.named_steps["lr"].coef_.ravel()
        df = pd.DataFrame({"feature": self.feature_names_, "weight": coef})
        df["feature"] = (df["feature"]
                         .str.replace("onehot__category_", "category = ", regex=False)
                         .str.replace("onehot__brand_g_", "brand = ", regex=False)
                         .str.replace("onehot__origin_g_", "origin = ", regex=False)
                         .str.replace("onehot__counterfeit_", "counterfeit = ", regex=False)
                         .str.replace("type_words__", "type word: ", regex=False))
        top = pd.concat([df.nlargest(n, "weight"), df.nsmallest(n, "weight")])
        return top.reset_index(drop=True)


class BoostingModel:
    """Challenger: gradient-boosted trees that can learn interactions (brand x category)."""
    name = "Gradient boosting"

    def __init__(self, learning_rate: float = 0.1, max_leaf_nodes: int = 31, max_iter: int = 300):
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.max_iter = max_iter

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X.copy()
        Z["brand_g"] = self.brand_grp_.transform(Z["brand"])
        Z["origin_g"] = self.origin_grp_.transform(Z["origin"])
        Z["type_g"] = self.type_grp_.transform(Z["product_type"])
        Z["type_noun"] = self.noun_grp_.transform(Z["product_type"].map(first_word_group))
        return Z

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        # Native categorical support allows at most 255 levels per column, so cap them.
        self.brand_grp_ = Grouper(min_count=3, max_levels=250, other="other brand").fit(X["brand"])
        self.origin_grp_ = Grouper(min_count=10, max_levels=250, other="Other country").fit(X["origin"])
        self.type_grp_ = Grouper(min_count=5, max_levels=250, other="other type").fit(X["product_type"])
        self.noun_grp_ = Grouper(min_count=5, max_levels=250, other="other noun").fit(
            X["product_type"].map(first_word_group))
        cat_cols = ["category", "brand_g", "origin_g", "counterfeit", "type_g", "type_noun"]
        columns = ColumnTransformer([
            ("cats", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                    encoded_missing_value=np.nan), cat_cols),
            ("words", CountVectorizer(binary=True, max_features=80,
                                      token_pattern=r"(?u)\b[a-z][a-z]+\b"), "product_type"),
        ], sparse_threshold=0.0)
        self.pipe_ = Pipeline([
            ("columns", columns),
            ("gb", HistGradientBoostingClassifier(
                learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes,
                max_iter=self.max_iter, categorical_features=list(range(len(cat_cols))),
                l2_regularization=1.0, random_state=RANDOM_STATE)),
        ])
        self.pipe_.fit(self._prep(X), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe_.predict_proba(self._prep(X))


def make_model(kind: str, params: dict):
    if kind == "baseline":
        return CategoryBaseline()
    if kind == "logistic":
        return LogisticModel(**params)
    if kind == "boosting":
        return BoostingModel(**params)
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Look-alike search (text similarity to past EU alerts)
# ----------------------------------------------------------------------------
def lookalike_text(df: pd.DataFrame) -> pd.Series:
    parts = [df.get(c, pd.Series("", index=df.index)).fillna("").astype(str)
             for c in ["product_name", "product_type", "product_description", "brand"]]
    text = parts[0]
    for p in parts[1:]:
        text = text + " " + p
    return text.map(norm_text)


class LookalikeIndex:
    """TF-IDF on character n-grams of name + type + description + brand, cosine similarity."""

    def fit(self, alerts: pd.DataFrame):
        self.vec_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                    sublinear_tf=True, max_features=150_000)
        self.matrix_ = self.vec_.fit_transform(lookalike_text(alerts))
        self.alerts_ = alerts.reset_index(drop=True)
        return self

    def search(self, queries: pd.DataFrame, k: int = 5, same_category: bool = True):
        """Returns (indices, similarities) arrays of shape (n_queries, k)."""
        q = self.vec_.transform(lookalike_text(queries))
        sims = (q @ self.matrix_.T).toarray()
        if same_category:
            cats = self.alerts_["category"].to_numpy()
            for i, c in enumerate(queries["category"].to_numpy()):
                sims[i, cats != c] = -1.0
        idx = np.argsort(-sims, axis=1)[:, :k]
        return idx, np.take_along_axis(sims, idx, axis=1)


# ----------------------------------------------------------------------------
# Red / Amber / Green decision
# ----------------------------------------------------------------------------
def rag_flag(prob: float, t_red: float, t_green: float,
             n_chem_lookalikes: int | None = None, top_sim: float | None = None,
             esc_min_chem: int = 4, esc_min_sim: float = 0.5) -> tuple[str, str]:
    """Score decides the base colour; strong chemical look-alikes push it up one level."""
    if prob >= t_red:
        flag, why = "Red", f"score {prob:.2f} is above the Red cut-off ({t_red:.2f})"
    elif prob >= t_green:
        flag, why = "Amber", f"score {prob:.2f} is between the cut-offs ({t_green:.2f} to {t_red:.2f})"
    else:
        flag, why = "Green", f"score {prob:.2f} is below the Amber cut-off ({t_green:.2f})"
    if (n_chem_lookalikes is not None and top_sim is not None and flag != "Red"
            and n_chem_lookalikes >= esc_min_chem and top_sim >= esc_min_sim):
        flag = "Amber" if flag == "Green" else "Red"
        why += (f"; raised one level because {n_chem_lookalikes} of the 5 closest EU alerts were "
                f"chemical and the closest match is {top_sim:.0%} similar")
    return flag, why
