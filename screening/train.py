"""Run from the repository root after node screening/prepare.cjs."""
import csv
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("screening")
SEED = 728
data = json.loads(Path(".local/stride.json").read_text())
rows = data["rows"]
fields = list(rows[0])[:11]
with (OUT / "manifest.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
rows = [r for r in rows if r["quality_status"] == "accepted"]
x = np.array([r["features"] for r in rows])
y = np.array([r["label"] for r in rows])
cow = np.array([r["cow_id"] for r in rows])
fold = np.array([r["fold"] for r in rows])
dev = np.array([r["split"] == "dev" for r in rows])
test = ~dev
assert np.isfinite(x).all() and set(fold[dev]) == {1, 2, 3, 4}
assert not set(cow[dev]) & set(cow[test])


def fit(kind, mask):
    if kind == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", random_state=SEED, max_iter=1000))
    else:
        model = RandomForestClassifier(n_estimators=120, min_samples_leaf=4,
                                       class_weight="balanced", random_state=SEED)
    return model.fit(x[mask], y[mask])


def bounds(a):
    # Wide guard for extrapolation. Include at least two grid ticks for period differences.
    margin = np.maximum(1.5 * np.ptp(np.percentile(a, [25, 75], axis=0), axis=0), .15)
    return np.column_stack((a.min(0)-margin, a.max(0)+margin))


def inside(a, limits):
    return ((a >= limits[:, 0]) & (a <= limits[:, 1])).all(1)


def metrics(actual, score, t):
    z = score >= t
    tn, fp, fn, tp = [int(np.sum((actual == a) & (z == b))) for a, b in
                      [(0, 0), (0, 1), (1, 0), (1, 1)]]
    rec, spec = tp/(tp+fn), tn/(tn+fp)
    return dict(threshold=t, TN=tn, FP=fp, FN=fn, TP=tp, sensitivity=rec, specificity=spec,
                accuracy=(tp+tn)/len(z), balanced_accuracy=(rec+spec)/2, f1=2*tp/(2*tp+fp+fn))


def select(items):
    top = max(v["balanced_accuracy"] for v in items)
    return max((v for v in items if v["balanced_accuracy"] >= top-.005),
               key=lambda v: (v["sensitivity"], v["balanced_accuracy"], -abs(v["threshold"]-.5)))


def tree(est):
    t = est.tree_
    return [[int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]), int(t.children_right[i])]
            if t.feature[i] >= 0 else [-1, float(t.value[i, 0, 1]/t.value[i, 0].sum())]
            for i in range(t.node_count)]


kinds = ["logistic", "forest"]
oof = {k: np.full(len(y), np.nan) for k in kinds + ["majority"]}
for i in sorted(set(fold[dev])):
    a, b = dev & (fold != i), dev & (fold == i)
    assert not set(cow[a]) & set(cow[b])
    b &= inside(x, bounds(x[a]))
    for k in kinds:
        oof[k][b] = fit(k, a).predict_proba(x[b])[:, 1]
    oof["majority"][b] = int(y[a].mean() > .5)
valid = dev & np.isfinite(oof["majority"])
cv = {k: select([metrics(y[valid], oof[k][valid], t/100) for t in range(25, 76)])
      for k in kinds}
winner = select(list(cv.values()))
kind = next(k for k in kinds if cv[k] is winner)
cv["majority"] = metrics(y[valid], oof["majority"][valid], .5)
limits = bounds(x[dev])
model = fit(kind, dev)
export = dict(kind=kind, version="sauqadam-pair-1", schema=data["schema"], features=data["features"],
              units=["s", "s", "span", "span", "r", "r", "ratio", "ratio", "abs_r"],
              classes=model.classes_.tolist(), threshold=winner["threshold"], bounds=limits.tolist(),
              target="T-LEAP hard_vote > 1", pose="RTMPose-m AP-10K 256 / T-LEAP",
              seed=SEED, hz=15, python=platform.python_version(), numpy=np.__version__,
              sklearn=sklearn.__version__, node=data["node"])
if kind == "forest":
    export.update(trees=[tree(e) for e in model.estimators_])
else:
    scaler, lr = model.steps[0][1], model.steps[1][1]
    export.update(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                  coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
Path("weights.js").write_text("globalThis.strideWeights=" + json.dumps(
    export, separators=(",", ":"), allow_nan=False) + ";\n", encoding="utf8")
accepted = test & inside(x, limits)
p = model.predict_proba(x)[:, 1]
report = dict(selected=kind, validation=cv, validation_n=int(valid.sum()),
              holdout=metrics(y[accepted], p[accepted], winner["threshold"]),
              baseline=metrics(y[accepted], np.full(accepted.sum(), int(y[dev].mean() > .5)), .5))
for tag, mask in [("dev", dev), ("test", test), ("accepted_test", accepted)]:
    report[tag] = dict(records=np.bincount(y[mask]).tolist(), cows=len(set(cow[mask])),
                       cows_per_class=[len(set(cow[mask & (y == c)])) for c in [0, 1]])
(OUT / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")
with (OUT / "holdout.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["sample_id", "label", "score", "prediction"])
    for i in np.where(test)[0]:
        writer.writerow([rows[i]["sample_id"], y[i], p[i] if accepted[i] else "",
                         int(p[i] >= winner["threshold"]) if accepted[i] else "abstain"])
Path(".local/sklearn.json").write_text(json.dumps([dict(x=a, score=b) for a, b in zip(x.tolist(), p.tolist())]))
print(json.dumps(report, indent=2))
# Optional parity check on a fresh browser run, after selection and evaluation.
for path in Path(".local").glob("ui-*.json"):
    record = json.loads(path.read_text(encoding="utf8"))
    if record.get("score") is not None:
        ref = model.predict_proba([record["features"]])[0, 1]
        assert abs(ref-record["score"]) < 1e-10
        print(path.name, "sklearn parity", ref)
