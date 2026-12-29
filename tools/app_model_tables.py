"""Old and new app model on the photos of the four outside sets, with the warning rule of the app.

    python tools/app_model_tables.py        # reads data/results/appmodel, writes outside_old_and_new.csv there

Old: MobileNetV3-L, seed 42, trained on our photos only (paper model), saved predictions of notebooks 09 and 10.
New: ConvNeXt-T, seed 42, notebook 14. Each training set is scored by the run that left it out; the locked set by the final
run, which is the model in the app. Every run uses the warning limits of its own validation photos.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beanpaper import appmodel as A  # noqa: E402

R = ROOT / "data/results"
D = R / "appmodel"


def row(d: pd.DataFrame, limits: dict, model: str, name: str) -> dict:
    ok, warned = d["pred"] == d["label"], d["conf"] < d["pred"].map(limits)
    return {"set": name, "model": model, "photos": len(d), "right": int(ok.sum()),
            "accuracy_groups": round(float(ok.groupby(d["group"]).mean().mean()), 4),
            "warned": int(warned.sum()), "wrong_warned": int((warned & ~ok).sum()), "right_warned": int((warned & ok).sum()),
            "no_warning": int((~warned).sum()), "no_warning_right": int((~warned & ok).sum())}


def main():
    a = pd.read_csv(R / "external/external_predictions.csv.gz")
    b = pd.read_csv(R / "external_bean/external_predictions.csv.gz")
    old = pd.concat([a, b[b["condition"] == "raw"]])
    old = old[(old["model"] == "mobilenetv3_large") & (old["training"] == "original") & (old["seed"] == 42)]
    old_limits = json.loads((D / "previous_app_limits.json").read_text())
    rows = []
    for s in A.TRAIN_SETS + [A.LOCKED]:
        run = f"{'final' if s == A.LOCKED else 'loso'}__{A.BIG}__{s}__swap0.4__seed42"
        d = pd.read_csv(D / "runs" / run / "predictions.csv.gz")
        h = d[d["part"] == "held_out"].reset_index(drop=True)
        o = old.merge(h[["image_id", "label", "group"]], on="image_id")
        assert len(o) == len(h), s
        rows.append(row(o, old_limits, "old", s))
        r = row(h, A.limits(d), "new", s)
        crop = np.array([c for c in A.CLASSES if A.CROP[c] == A.CROP[h["label"].iloc[0]]])           # the user names the crop
        r["right_crop_named"] = int((crop[h[[f"p_{c}" for c in crop]].to_numpy().argmax(1)] == h["label"]).sum())
        rows.append(r)
    t = pd.DataFrame(rows)
    total = t.groupby("model", sort=False).sum(numeric_only=True).reset_index().assign(set="all")
    total["accuracy_groups"] = t.groupby("model", sort=False)["accuracy_groups"].mean().round(4).to_numpy()   # each set counts once
    t = pd.concat([t, total], ignore_index=True)
    t["right_crop_named"] = t["right_crop_named"].where(t["model"] == "new").astype("Int64")
    t.to_csv(D / "outside_old_and_new.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
