"""Paired comparison. Scoring never feeds back into the candidate."""
import hashlib
import json
from collections import Counter
import numpy as np
from role_arbiter import B, read, metrics

def guarded(rows):
    out = []
    for r in rows:
        x = r["x"]
        size, sal, depth = [(z+1)/2 for z in x[3:6]]
        q = r["q"]
        result = r["old"]
        if r["active"] and r["k"] and not result:
            if q >= .30 and size >= .75 and x[15] >= -.10 and depth >= .5:
                result = 1
            if q >= .4 and sal >= .60 and depth >= .4:
                result = 1
        if r["active"] and not r["k"] and result:
            if size < .35 and 0 <= sal < .2 and 0 <= depth < .35 and x[15] < -.35:
                result = 0
        out.append(result)
    return out

def floor(rows):
    # With current routing and gates, thresholds cannot change inactive rows.
    clear = [r for r in rows if r["y"] is not None]
    fixed = sum(not r["active"] and r["y"] != r["k"] for r in clear)
    print("Fixed outside decisions:", fixed)
    # Allow separate thresholds for rescues, ordinary vetoes and additional vetoes.
    # Predictions are constant between distinct scores. Include both constant predictions.
    errors = fixed
    for name in ("rescue", "veto", "additional"):
        group = [r for r in clear if r["active"] and
                 ("rescue" if not r["k"] else "additional" if r["extra"] else "veto") == name]
        points = sorted({r["q"] for r in group} | {-1., 2.})
        best = min(sum((r["q"] > p) != r["y"] for r in group) for p in points)
        print(name, "best possible errors", best, "of", len(group))
        errors += best
    print("Exact independent-threshold minimum errors", errors, "of", len(clear))


def evaluate(test):
    rows = read(test, "original")
    alt = read(test, "intent")
    assert len(rows) == len(alt)
    assert all((r["pid"], r["idx"], r["y"]) == (s["pid"], s["idx"], s["y"])
               for r, s in zip(rows, alt))
    before = [r["old"] for r in rows]
    after = guarded(rows)
    print("photos", len({r["pid"] for r in rows}), "routed", len({r["pid"] for r in rows if r["ask"]}),
          "labels", Counter(r["y"] for r in rows))
    for label, pred in (("initial", [r["k"] for r in rows]), ("before", before),
                        ("candidate", after), ("new prompt only", [r["old"] for r in alt])):
        print(label, metrics(rows, pred))
    diff = {}
    for r, a, b in zip(rows, before, after):
        diff.setdefault(r["pid"], 0)
        if r["y"] is not None:
            diff[r["pid"]] += int(a != r["y"]) - int(b != r["y"])
    rng = np.random.default_rng(746)
    samples = rng.choice(list(diff.values()), size=(20000, len(diff))).sum(axis=1)
    print("net corrections by photo", Counter(diff.values()), "paired photo bootstrap 95%", np.percentile(samples,[2.5,97.5]))
    floor(rows)
    # Give a perfect selector all model outputs, ignoring gates and granting missing replies for free.
    stuck = 0
    for r, s in zip(rows, alt):
        if r["y"] is None or r["y"] == r["k"] or None in (r["q"], s["q"]):
            continue
        def wrong(q):
            return q > .50 if r["k"] else q < .70
        stuck += int(wrong(r["q"]) and wrong(s["q"]))
    print("Errors even with perfect selection between first pass and either prompt at fixed thresholds", stuck)


if __name__ == "__main__":
    for p in ("role_v2_labels_a.json", "role_v2_labels_b.json", "role_v2_labels_consensus.json",
              "v2_qwen_f16.jsonl", "v2_qwen_intent.jsonl"):
        print(p, hashlib.sha256((B / p).read_bytes()).hexdigest())
    a,b,c = [json.loads((B / ("role_v2_labels_"+suffix+".json")).read_text()) for suffix in ("a","b","consensus")]
    assert a.keys() == b.keys() == c.keys()
    assert all(len(a[p]) == len(b[p]) and c[p] == "".join(x if x == y else "A" for x,y in zip(a[p],b[p])) for p in a)
    votes = Counter((x,y) for p in a for x,y in zip(a[p], b[p]) if "A" not in (x,y))
    print("paired determinate votes", votes)
    dev, test = [{p["source_path"] for p in json.loads((B / name).read_text(encoding="utf8"))["photos"]}
                 for name in ("role_bench_features.json", "role_v2_features.json")]
    assert dev.isdisjoint(test)
    evaluate(False)
    evaluate(True)
