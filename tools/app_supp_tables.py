"""Supplementary tables on the model of the web app (notebooks 14 and 15), from the saved result files only.

    python tools/app_supp_tables.py      # figures/tables/TS22.csv ... TS26.csv

TS22  choice of the architecture: accuracy on the outside set that was left out (notebook 14)
TS23  the two training procedures and the limit: photos of the left-out set named rightly, wrongly or not (notebook 15)
TS24  the final models of three seeds on our test photos and on the locked Sirajganj set
TS25  answers per outside set and class, seed 42 (app_answers.csv)
TS26  answers to photos without bean or gourd, per kind of photo (webapp/scope.json)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, T = ROOT / "data" / "results", ROOT / "figures" / "tables"
SETS = {"bg8": "BG-8", "ewu2024": "EWU", "hasan2024": "Hasan"}
NET = {"mobilenetv3_large": "MobileNetV3-L", "mobilenetv2": "MobileNetV2", "convnext_tiny": "ConvNeXt-T"}
PROC = {"present": "first", "new": "second, ImageNet-1k weights", "new_22k": "second, ImageNet-22k weights"}
pct = lambda v: f"{100 * v:.1f}"  # noqa: E731


def views(variant: str, kind: str) -> pd.DataFrame:
    parts = []
    for d in sorted((R / "appmodel2" / "runs" / variant).glob(f"{kind}__*")):
        v = pd.read_csv(d / "views.csv.gz")
        parts.append(v[v["view"] == "close"].assign(seed=int(d.name.split("seed")[1]), left_out=next(s for s in (*SETS, "sirajganj2025") if s in d.name)))
    return pd.concat(parts, ignore_index=True)


def architecture() -> pd.DataFrame:
    runs = pd.read_csv(R / "appmodel" / "runs.csv"); runs = runs[~runs["final"]]
    own = pd.read_csv(R / "appmodel" / "paper_models_same_photos.csv"); own = own[own["seed"].isin([42, 123])]
    rows = []
    def add(m, how, s):  # noqa: E306
        rows.append({"Model": NET[m], "Trained on": how, **{SETS[k]: pct(s[k]) for k in SETS}, "Mean": pct(np.mean([s[k] for k in SETS]))})
    for m in NET:
        add(m, "our photographs only", own[own["model"] == m].groupby("set")["accuracy_groups"].mean())
    for m, swap in (("mobilenetv3_large", 0.0), *((m, 0.4) for m in NET)):
        r = runs[(runs["model"] == m) & (runs["swap"] == swap)]
        assert len(r) == 6
        add(m, "ours + two sources" + ("" if swap else ", no background exchange"), r.groupby("held_out")["held_out_accuracy_groups"].mean())
    return pd.DataFrame(rows)


def procedures() -> pd.DataFrame:
    scores, rows = json.loads((R / "appmodel2" / "choice.json").read_text())["scores"], []
    for x, limits in (("present", [0.70]), ("new", [0.77]), ("new_22k", [0.70, 0.75, 0.81])):
        v = views(x, "loso"); h = v[v["part"] == "held_out"]
        assert len(h) == 2 * (523 + 1108 + 1201)
        for limit in limits:
            named, ok = h["conf"] >= limit, h["pred"] == h["label"]
            a = pd.DataFrame({"left_out": h["left_out"], "seed": h["seed"], "right": named & ok, "wrong": named & ~ok, "none": ~named})
            s = a.groupby(["seed", "left_out"])[["right", "wrong", "none"]].mean().groupby("left_out").mean()
            if limit == scores[x]["limit"]:
                assert abs(s["right"].mean() - scores[x]["right"]) < 1e-3 and abs(s["wrong"].mean() - scores[x]["wrong"]) < 1e-3
            cell = lambda r: " / ".join(pct(r[k]) for k in ("right", "wrong", "none"))  # noqa: E731
            rows.append({"Training procedure": PROC[x], "Limit": f"{limit:.2f}", **{SETS[k]: cell(s.loc[k]) for k in SETS}, "Mean": cell(s.mean())})
    return pd.DataFrame(rows)


def final() -> pd.DataFrame:
    f = pd.read_csv(R / "appmodel2" / "final_scores.csv"); f = f[(f["view"] == "close") & ~f["crop_named"]]
    rows = []
    for x in ("present", "new_22k"):
        v = views(x, "final"); v = v[v["part"] == "held_out"]
        for s in (42, 123, 2025):
            g = v[v["seed"] == s]
            acc = (g["pred"] == g["label"]).groupby(g["group"]).mean().mean()
            r = {k: f[(f["variant"] == x) & (f["seed"] == s) & f["photos"].str.contains(k)].iloc[0] for k in ("our test", "Sirajganj")}
            cell = lambda q: " / ".join(pct(q[k]) for k in ("right", "wrong", "no_name"))  # noqa: E731
            rows.append({"Training procedure": PROC[x], "Seed": str(s) + (" (application)" if (x, s) == ("new_22k", 42) else ""),
                         "Our test photographs": cell(r["our test"]), "Sirajganj": cell(r["Sirajganj"]), "Sirajganj, class of highest probability": pct(acc)})
    return pd.DataFrame(rows)


def per_class() -> pd.DataFrame:
    a = pd.read_csv(R / "appmodel2" / "app_answers.csv")
    a["cell"] = a["right"].astype(str) + " / " + a["wrong"].astype(str) + " / " + a["no_name"].astype(str)
    w = a.pivot(index=["set", "label", "photos"], columns=["model", "crop_named"], values="cell").reset_index()
    order = [("hasan2024", "Hasan"), ("bg8", "BG-8"), ("ewu2024", "EWU"), ("sirajganj2025", "Sirajganj"), ("all", "all")]
    name = {"Gourd_Downy_Mildew": "gourd downy mildew", "Gourd_Healthy_Leaf": "gourd healthy leaf", "Bean_Healthy": "bean healthy leaf",
            "Bean_Yellow_Mosaic": "bean yellow mosaic", "all": "all"}
    d = pd.DataFrame({"Dataset": w["set"].map(dict(order)), "True class": w["label"].map(name), "Photographs": w["photos"],
                      "First procedure": w[("present", False)], "First, crop named": w[("present", True)],
                      "Application model": w[("new_22k", False)], "Application model, crop named": w[("new_22k", True)]})
    d["k"] = d["Dataset"].map({n: i for i, (_, n) in enumerate(order)})
    return d.sort_values(["k", "True class"]).drop(columns="k")


def other_photos() -> pd.DataFrame:
    s = json.loads((R / "webapp" / "scope.json").read_text())
    name = {"single": "single leaves of other plants on white (Flavia)", "cassava": "cassava leaves (iCassava 2019)", "wild": "wild plants (iNaturalist 2021)",
            "everyday": "everyday scenes (COCO 2017)", "vegetables": "vegetables (Open Images)", "greenery": "greenery (Open Images)", "landscape": "landscapes (Open Images)",
            "animals": "animals (Open Images)", "people": "people (Open Images)", "art": "drawings and paintings (Open Images)", "text": "documents and screens (Open Images)"}
    s = {k.split()[0]: v for k, v in s.items() if not k.startswith("bean")}
    assert set(s) == set(name)
    rows = [{"Photographs of": name[k], "Number": s[k]["photos"], "Not accepted as bean or gourd": s[k].get("other", 0),
             "Not recognised (below 0.81)": s[k].get("unknown", 0), "Class shown": s[k].get("ok", 0)} for k in name]
    d = pd.DataFrame(rows)
    d.loc[len(d)] = ["all", *d.iloc[:, 1:].sum()]
    return d


if __name__ == "__main__":
    for k, f in ((22, architecture), (23, procedures), (24, final), (25, per_class), (26, other_photos)):
        t = f(); t.to_csv(T / f"TS{k}.csv", index=False); print(f"TS{k}\n{t.to_string(index=False)}\n")
