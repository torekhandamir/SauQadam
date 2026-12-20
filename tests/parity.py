"""Identical inputs for browser and Python, including the untouched reference scores."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "classifier"))
import sauqadam

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, help="Additional original T-LEAP data directory")
args = parser.parse_args()
model = json.loads((sauqadam.HERE / "model.json").read_text())
embedded = (ROOT / "data.js").read_text()
assert model == json.loads(embedded.split("const model=")[1].split(";")[0])
assert model["threshold"] == 0.42 and len(model["features"]) == 82
examples = json.loads(embedded.split("const cases=")[1].split(";")[0])
with (sauqadam.HERE / "holdout.csv").open() as stream:
    reference = {r["Video"]: r for r in csv.DictReader(stream)}
with (sauqadam.HERE / "split.csv").open() as stream:
    split = list(csv.DictReader(stream))
groups = {group: {r["ID"] for r in split if r["subset"] == group} for group in ("dev", "test")}
assert not groups["dev"] & groups["test"]
assert len(groups["test"]) == 21 and len(groups["dev"]) == 77
inputs = {}
for case in examples:
    name = case["v"]
    assert reference[name]["ID"] == case["id"] and case["id"] in groups["test"]
    dest = io.StringIO()
    writer = csv.writer(dest)
    writer.writerow(["frame", *sauqadam.COLS])
    writer.writerows([i, *row] for i,row in enumerate(case["rows"]))
    inputs[name] = dest.getvalue()
    if args.data:
        inputs["raw-"+name] = (args.data/"videos_keypoints"/(name+".csv")).read_text()
assert len(examples) == len(reference) == 54
for path in sauqadam.HERE.glob("example*.csv"):
    inputs[path.name] = path.read_text(encoding="utf-8-sig")

js = embedded + (ROOT / "classifier.js").read_text(encoding="utf8") + """
const data=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const results={};
for(const [name,txt] of Object.entries(data)){
  const {score,features}=infer(parseCSV(txt));
  results[name]={score,features};
}
console.log(JSON.stringify(results));
"""
# Keep the large embedded model out of the command line on Windows.
node = "const fs=require('node:fs');const j=JSON.parse(fs.readFileSync(0,'utf8'));new Function('require','inputs',j.code)(require,j.data)"
js = js.replace("JSON.parse(require('node:fs').readFileSync(0,'utf8'))","inputs")
results = json.loads(subprocess.check_output(["node","-e",node],input=json.dumps({"code":js,"data":inputs}).encode()))
worst_feature = worst_score = 0
for name, txt in inputs.items():
    features, sequence = sauqadam.extract(sauqadam.read(io.StringIO(txt)))
    score = sauqadam.score(model, features, sequence)
    other = results[name]
    diff = max(abs(features[k]-other["features"][k]) for k in model["features"])
    worst_feature = max(worst_feature, diff)
    worst_score = max(worst_score, abs(score-other["score"]))
    if name in reference:
        assert abs(score-float(reference[name]["score"])) < 1e-6, name
    if name.startswith("raw-"):
        ref = float(reference[name[4:]]["score"])
        if abs(score-ref)>1e-6:
            print("Source vs archived coordinates:", name, score, ref)
        assert (score>=.42)==(ref>=.42)
    if diff>1e-9 or abs(score-other["score"])>1e-10:
        print("Mismatch",name,diff,score,other["score"])
print(len(inputs),"passages, max feature error",worst_feature,"max score error",worst_score)
assert worst_feature<1e-9 and worst_score<1e-10
