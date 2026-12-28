"""When does the app show a class? Limit for the highest probability, on the photos of the four outside sets.

    python tools/app_rule_tables.py         # reads data/results/appmodel/runs, writes rule_limits.csv and rule_counts.csv there

Every training set is scored by the ConvNeXt-T run (seed 42) that left it out, the locked set by the final run. The limit is
the smallest of 0.40, 0.45, ... at which 90% of the shown answers are right (all photos of the four sets together); it was
chosen on these photos, so the 90% is not an independent result. When the user names the crop, the probabilities of its five
classes are divided by their sum, and nothing is shown if that sum is below 0.3.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beanpaper import appmodel as A  # noqa: E402

D = ROOT / "data/results/appmodel"
C = np.array(A.CLASSES)
BEAN = np.array([A.CROP[c] == A.CROP["Bean_Healthy"] for c in C])
SHARE = 0.3


def answer(p: np.ndarray, limit: float, bean=None):
    """bean: None = nobody named the crop, else one True/False per photo. Returns (class, shown)."""
    mine = np.ones_like(p, bool) if bean is None else np.where(bean[:, None], BEAN, ~BEAN)
    q = np.where(mine, p, 0)
    total = q.sum(1)
    return C[q.argmax(1)], (q.max(1) / total >= limit) & (total >= SHARE)


def main():
    parts = []
    for s in A.TRAIN_SETS + [A.LOCKED]:
        d = pd.read_csv(D / "runs" / f"{'final' if s == A.LOCKED else 'loso'}__{A.BIG}__{s}__swap0.4__seed42" / "predictions.csv.gz")
        parts.append(d[d["part"] == "held_out"].assign(set=s))
    d = pd.concat(parts, ignore_index=True)
    p, y = d[[f"p_{c}" for c in C]].to_numpy(), d["label"].to_numpy()
    p = p / p.sum(1, keepdims=True)
    rows = []
    for limit in np.arange(40, 91, 5) / 100:
        k, on = answer(p, limit)
        rows.append({"limit": limit, "photos": len(d), "shown": int(on.sum()), "shown_right": int((on & (k == y)).sum()), "right_of_shown": round(float((k == y)[on].mean()), 4)})
    t = pd.DataFrame(rows)
    t.to_csv(D / "rule_limits.csv", index=False)
    limit = float(t.loc[t["right_of_shown"] >= 0.9, "limit"].iloc[0])
    bean, rows = BEAN[[A.CLASSES.index(v) for v in y]], []
    for name, crop in (("nobody", None), ("right crop named", bean), ("wrong crop named", ~bean)):
        k, on = answer(p, limit, crop)
        for s, g in [*d.groupby("set", sort=False).groups.items(), ("all", d.index)]:
            rows.append({"crop": name, "set": s, "photos": len(g), "shown": int(on[g].sum()), "shown_right": int((on & (k == y))[g].sum())})
    pd.DataFrame(rows).to_csv(D / "rule_counts.csv", index=False)
    print(t.to_string(index=False), "\nlimit", limit, "\n", pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
