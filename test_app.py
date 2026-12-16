"""
Automated checks. Run from the project folder:  python -m pytest -q tests
They open the real app headlessly, click through every tab and example, and check the models.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "app.py").exists() else HERE.parent
APP = str(ROOT / "app.py")


def run_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_loads_all_tabs():
    at = run_app()
    assert len(at.tabs) == 5
    assert at.title[0].value == "SafeCart"


def test_screen_every_example():
    at = run_app()
    labels = [b.label for b in at.button if b.label not in ("Screen this listing",)]
    assert len(labels) >= 5
    for label in labels:
        btn = next(b for b in at.button if b.label == label)
        btn.click().run()
        assert not at.exception, (label, at.exception)
        at.button(key="FormSubmitter:listing-Screen this listing").click().run()
        assert not at.exception, (label, at.exception)
        text = " ".join(m.value for m in at.markdown)
        assert any(f in text for f in ("RED", "AMBER", "GREEN")), label


def test_empty_listing_warns():
    at = run_app()
    at.text_input(key="in_title").set_value("")
    at.text_input(key="in_product_type").set_value("")
    at.button(key="FormSubmitter:listing-Screen this listing").click().run()
    assert not at.exception
    assert any("Please enter" in w.value for w in at.warning)


def test_strange_inputs_do_not_crash():
    at = run_app()
    at.text_input(key="in_title").set_value("!!! ??? 12345 ñandú crème")
    at.text_input(key="in_product_type").set_value("zzzz unknown thing")
    at.text_input(key="in_brand").set_value("A brand never seen before 999")
    at.button(key="FormSubmitter:listing-Screen this listing").click().run()
    assert not at.exception


def test_models_and_metrics_are_sane():
    import sys
    sys.path.insert(0, str(ROOT))
    import joblib
    from safecart_core import rag_flag, tidy_inputs

    m = json.loads((ROOT / "metrics.json").read_text())
    assert m["chosen_model"] in ("logistic", "boosting")
    assert 0 < m["thresholds"]["green"] < m["thresholds"]["red"] < 1
    for name, s in m["test"].items():
        assert 0 <= s["pr_auc"] <= 1 and 0 <= s["roc_auc"] <= 1, name
    bundle = joblib.load(ROOT / "safecart_models.joblib")
    X = tidy_inputs(pd.DataFrame([{"category": "Cosmetics", "product_type": "cream", "brand": "",
                                   "origin": "Pakistan", "counterfeit": "Unknown"}]))
    for k, model in bundle["models"].items():
        p = model.predict_proba(X)[:, 1]
        assert p.shape == (1,) and 0 <= p[0] <= 1, k
    expl = bundle["models"]["logistic"].explain(X)
    assert set(expl["feature"]) == {"Category", "Brand", "Country of origin", "Counterfeit status",
                                    "Product type words"}
    # SHAP values must add up: base log-odds + sum of contributions = model log-odds
    lr = bundle["models"]["logistic"]
    coef = lr.pipe_.named_steps["lr"].coef_.ravel()
    base = lr.pipe_.named_steps["lr"].intercept_[0] + coef @ lr.mean_
    p = lr.predict_proba(X)[0, 1]
    assert np.isclose(base + expl["contribution"].sum(), np.log(p / (1 - p)), atol=1e-6)
    assert rag_flag(0.99, 0.8, 0.2)[0] == "Red"
    assert rag_flag(0.5, 0.8, 0.2)[0] == "Amber"
    assert rag_flag(0.05, 0.8, 0.2)[0] == "Green"
    assert rag_flag(0.05, 0.8, 0.2, 5, 0.9, 4, 0.5)[0] == "Amber"


def test_batch_with_example_rows():
    at = run_app()
    assert not at.exception
    # The batch tab shows the 5 example listings by default
    assert any(df.value.shape[0] == 5 for df in at.dataframe if "flag" in df.value.columns)
