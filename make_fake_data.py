"""Builds a small FAKE Safety Gate-shaped file, only for testing the code (never for results)."""
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
COLS = ["Alert/risk level", "Type of public", "Alert number", "Alert submitted by", "Country of origin",
        "Is the product counterfeit", "Alert/risk type", "Risk legal provision", "Product type",
        "Product name", "Product description", "Product brand", "Product category",
        "Product model and/or type", "OECD Portal category", "Alert/risk description", "Technical defect",
        "Other countries with similar alerts", "URL of the product recall", "URL of the RAPEX data",
        "Product barcode", "Product batch number", "Product recall code", "Product production date",
        "Product packaging description", "Alert date (week)", "Alert modification date (week)",
        "URL of main product image", "URL of other product images", "Measures taken in submitting country"]
cats = {"Cosmetics": (0.95, ["body cream", "toothpaste", "skin whitening cream", "eau de toilette"]),
        "Toys": (0.4, ["slime", "doll", "plastic toy", "balloon"]),
        "Jewellery": (0.98, ["necklace", "earrings", "bracelet"]),
        "Childcare articles and children's equipment": (0.06, ["baby bottle", "cot", "pacifier"]),
        "Electrical appliances and equipment": (0.08, ["charger", "cable", "hair dryer"]),
        "Motor vehicles": (0.0, ["passenger car"])}
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
rows = []
for i in range(n):
    cat = rng.choice(list(cats))
    p, types = cats[cat]
    y = rng.random() < p
    year = int(rng.choice(range(2015, 2027), p=np.r_[np.full(8, 0.06), [0.11, 0.13, 0.15, 0.13]]))
    t = rng.choice(types)
    row = {c: "" for c in COLS}
    row.update({"Alert/risk level": "Serious risk", "Type of public": "Consumer",
                "Alert number": f"SR/{i:05d}/{year % 100}", "Alert submitted by": "Germany",
                "Country of origin": rng.choice(["People's Republic of China", "Unknown", "Italy", "Pakistan"]),
                "Is the product counterfeit": rng.choice(["Unknown", "No", "Yes"]),
                "Alert/risk type": "Chemical" if y else rng.choice(["Injuries", "Choking", "Electric shock"]),
                "Product type": t, "Product name": f"{t.title()} {rng.integers(1, 50)}",
                "Product description": f"{t}, {rng.integers(10, 500)} ml.",
                "Product brand": rng.choice(["Unknown", "brandA", "brandB", f"brand{i}"]),
                "Product category": cat, "Alert/risk description": "secret",
                "URL of the RAPEX data": "https://example.org/alert",
                "Alert date (week)": f"{year}-0{rng.integers(1, 9)}-1{rng.integers(0, 9)}",
                "Alert modification date (week)": f"{year}-12-01T10:00:00+01:00",
                "URL of main product image": ""})
    rows.append(row)
rows.append(dict(rows[5], **{"Alert modification date (week)": "2026-01-01T10:00:00+01:00"}))  # a repeat
pd.DataFrame(rows, columns=COLS).to_excel(sys.argv[1], index=False)
print("fake rows:", len(rows))
