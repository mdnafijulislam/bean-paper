"""Source confound in the bean classes, from the saved test predictions (no GPU, no re-run).

Bean sources (author, 12-22): Bacterial_Pathogen, Bean_Halo_Blight, Bean_No_Disease and the PNG part of
Bean_Healthy come from Mojumdar et al. (Mendeley 3km9d246z2, CC BY 4.0); Bean_Yellow_Mosaic and the JPG part of
Bean_Healthy are the authors' phone photos. Bean_Healthy is the only class with both sources, so it is the only
place where source and class can be separated: compare accuracy on its two parts, and where the errors go
(to a class of the same source, or of the other).

Usage: python tools/source_analysis.py <dir with runs/<model>/seed<k>/predictions_test.csv> [more dirs]
Writes data/results/source/.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "results" / "source"
SRC = {"authors_phone": "authors (JPG)", "public_[37]": "Mojumdar (PNG)"}
SOURCE_OF_CLASS = {"Bacterial_Pathogen": "Mojumdar (PNG)", "Bean_Halo_Blight": "Mojumdar (PNG)",
                   "Bean_No_Disease": "Mojumdar (PNG)", "Bean_Yellow_Mosaic": "authors (JPG)",
                   "Bean_Healthy": "both"}


def load(dirs):
    fs = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "**" / "runs" / "*" / "seed*" / "predictions_test.csv"), recursive=True):
            p = Path(f)
            fs[(p.parents[1].name, p.parent.name)] = f
    d = pd.concat([pd.read_csv(f).assign(model=m, seed=s) for (m, s), f in sorted(fs.items())], ignore_index=True)
    d["source"] = d["source_guess"].map(SRC)
    return d, len(fs)


def main(dirs):
    OUT.mkdir(parents=True, exist_ok=True)
    d, n_runs = load(dirs)
    bean = d[d["label"].isin(SOURCE_OF_CLASS)]
    h = bean[bean["label"] == "Bean_Healthy"]
    rng = np.random.default_rng(0)
    rows = []
    for src, g in h.groupby("source"):
        per_img = g.groupby(["image_id", "group"])["correct"].mean().reset_index()
        ga = per_img.groupby("group")["correct"].mean().to_numpy()
        boot = [ga[rng.integers(0, len(ga), len(ga))].mean() for _ in range(5000)]
        rows.append({"source": src, "test_images": g["image_id"].nunique(), "test_groups": len(ga),
                     "runs": n_runs, "accuracy_all_runs": round(100 * g["correct"].mean(), 2),
                     "accuracy_group_weighted": round(100 * ga.mean(), 2),
                     "ci95_low": round(100 * np.percentile(boot, 2.5), 2),
                     "ci95_high": round(100 * np.percentile(boot, 97.5), 2)})
    pd.DataFrame(rows).to_csv(OUT / "bean_healthy_by_source.csv", index=False)
    (h.groupby(["model", "source"])["correct"].mean().mul(100).round(2).unstack()
      .to_csv(OUT / "bean_healthy_by_source_per_model.csv"))
    err = bean[~bean["correct"]].assign(pred_source=lambda x: x["pred_label"].map(SOURCE_OF_CLASS).fillna("gourd"))
    err["same_source"] = np.where(err["pred_source"] == "both", "Bean_Healthy",
                                  np.where(err["pred_source"] == err["source"], "same source", "other source"))
    ct = pd.crosstab([err["label"], err["source"]], err["pred_label"])
    ct.to_csv(OUT / "bean_errors_by_source.csv")
    sm = pd.crosstab([err["label"], err["source"]], err["same_source"])
    sm.to_csv(OUT / "bean_errors_same_or_other_source.csv")
    pcols = [f"p_{c}" for c in SOURCE_OF_CLASS if c != "Bean_Healthy"]
    pm = h.groupby("source")[pcols].mean().round(4)
    pm.to_csv(OUT / "bean_healthy_mean_prob_by_source.csv")
    print(pd.DataFrame(rows).to_string(index=False)); print(ct); print(sm); print(pm)
    print(f"bean test errors: {len(err)} of {len(bean)} predictions ({n_runs} runs)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["."])
