"""What the app says about the photos of the four outside sets, with the present and the new model of notebook 15.

    python tools/app_model2_tables.py       # reads data/results/appmodel2/runs, writes app_answers.csv and shown_percent.csv there

Seed 42, the app's view of the photos (close-up step included), each model with its own limit from choice.json. Each training
set is scored by the run that left it out, the locked set by the final run, whose weights are in the app. The app's check for
"bean or gourd at all" is not part of these numbers.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beanpaper import appmodel as A, appmodel2 as B  # noqa: E402

D = ROOT / "data/results/appmodel2"


def main():
    scores = json.loads((D / "choice.json").read_text())["scores"]
    v = pd.concat([B.load_views(D / "runs"), B.load_views(D / "runs", final=True)])
    v = v[(v["part"] == "held_out") & (v["view"] == "close") & (v["seed"] == 42)].reset_index(drop=True)
    rows, bands = [], []
    for x in ("present", "new_22k"):
        d = v[v["variant"] == x].reset_index(drop=True)
        assert len(d) == 3432, x
        limit = scores[x]["limit"]
        for named in (False, True):
            a = pd.concat([d["label"], B.answers(d, limit, named)], axis=1)
            for (s, c), g in [*a.groupby(["run_set", "label"]), (("all", "all"), a)]:
                rows.append({"model": x, "limit": limit, "crop_named": named, "set": s, "label": c, "photos": len(g),
                             **g[["right", "wrong", "no_name"]].sum().to_dict()})
            p, share, y = d[[f"p_{c}" for c in A.CLASSES]].to_numpy(), 1, d["label"].map(A.IDX).to_numpy()
            if named:
                p = np.where(np.where(B.BEAN[y][:, None], B.BEAN, ~B.BEAN), p, 0)
                p = p / p.sum(1, keepdims=True)
            shown, percent = a["right"] | a["wrong"], np.round(100 * p.max(1))
            for lo, hi in ((round(100 * limit), 89), (90, 100)):
                m = shown & (percent >= lo) & (percent <= hi)
                bands.append({"model": x, "crop_named": named, "percent": f"{lo}-{hi}", "names": int(m.sum()), "right": int(a["right"][m].sum())})
    pd.DataFrame(rows).to_csv(D / "app_answers.csv", index=False)
    pd.DataFrame(bands).to_csv(D / "shown_percent.csv", index=False)
    t = pd.DataFrame(rows)
    print(t[t["set"] == "all"].to_string(index=False), "\n", pd.DataFrame(bands).to_string(index=False))


if __name__ == "__main__":
    main()
