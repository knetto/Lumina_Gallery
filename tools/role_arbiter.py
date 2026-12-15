"""Photo-grouped development and locked evaluation for the Qwen role arbiter.
Run with build/bench-python/python.exe from the repo root. Requires local evaluation caches.
"""
import json
import sys
from pathlib import Path
import numpy as np

B = Path("build/eval")
sys.path.insert(0, str(B / "vlm_bench"))
import test_qwen_optimized as gates

# The replay doesn't contain Android's print labels. Never infer them from ground truth.
gates.is_poster_cue = lambda p: False


def records(path):
    return [json.loads(line) for line in (B / path).read_text(encoding="utf8").splitlines()]


def read(test, variant):
    stem = "role_v2" if test else "role_bench"
    photos = json.loads((B / (stem + "_features.json")).read_text(encoding="utf8"))["photos"]
    if test:
        labels = json.loads((B / "role_v2_labels_consensus.json").read_text())
        rows = records("replay_v2_aux.jsonl")
    else:
        rows = sum((records("replay_before_" + s + ".jsonl") for s in ("dev", "holdout", "aux")), [])
    base = {(r["photo_id"], r["face_idx"]): r for r in rows}
    source = "v2_qwen_f16.jsonl" if test else "vlm_bench/results_qwen35_2b_q40_f16mm_v1json_768.jsonl"
    if variant == "intent":
        source = "v2_qwen_intent.jsonl"
    if variant == "q8":
        source = "v2_qwen_q8.jsonl" if test else "vlm_bench/results_qwen35_2b_q40_q8mm_v1json.jsonl"
    responses = {r["photo_id"]: r for r in records(source)}
    data = []
    for p in photos:
        if p["source_dataset"] == "user_upload":
            continue
        pid = p["photo_id"]
        response = responses[pid]
        assert len(p["faces"]) <= 24
        probs = {i: response["probs"].get(num) for num, i in response.get("num_to_face_idx", {}).items()}
        fs = p["faces"]
        initial = [base[pid, f["idx"]] for f in fs]
        uncertain = [gates.classify_face_gate(p, f, r) == "UNCERTAIN" for f, r in zip(fs, initial)]
        kept = [int(r["pred_primary"]) for r in initial]
        small = [.028 <= f["rel_w"] < .095 for f in fs]
        scene = p["scene_person_count"]
        normal = (len(fs) >= 2 or p["has_no_fg"] or scene >= 2) and any(
            u and (not k or f["ai_saliency"] < .35) for u, k, f in zip(uncertain, kept, fs))
        extra = [(scene >= 4 or sum(small) >= 2) and s and k and not (normal and u)
                 for s, k, u in zip(small, kept, uncertain)]
        ask = bool(normal or any(extra))
        for i, f in enumerate(fs):
            idx = f["idx"]
            y = {"S": 1, "B": 0}.get(labels[pid][idx]) if test else {
                "GROUP_MEMBER": 1, "SUBJECT": 1, "BYSTANDER": 0}.get(f["label"])
            q = probs.get(idx)
            k = kept[i]
            active = bool(ask and (uncertain[i] or extra[i]) and q is not None)
            old = k
            if active:
                old = int(q > (.15 if extra[i] else .50)) if k else int(q >= .70)
            data.append(dict(pid=pid, idx=idx, y=y, q=q, old=old, k=k, active=active,
                             extra=extra[i], ask=ask, x=features(fs, f, q, kept, scene, i)))
    return data


def features(fs, f, q, kept, scene, i):
    q = .5 if q is None else q
    l, t, r, b = f["norm_box"]
    w = f["rel_w"]
    sal = f["ai_saliency"]
    dep = f["ai_depth"]
    sharp = f["sharpness"]
    size = w / max(a["rel_w"] for a in fs)
    return [1., 2*q-1, 2*kept[i]-1, 2*size-1, 2*sal-1, 2*dep-1,
            min(sharp/20, 2)-1, abs(l+r-1), abs(t+b-1), min(f["abs_euler_y"]/60, 1),
            min(w*10, 1), f["matched_person_height"], sum(kept)/len(fs), min(scene/12, 1),
            sal-max(a["ai_saliency"] for a in fs), dep-max(a["ai_depth"] for a in fs),
            min(sharp/max(1, max(a["sharpness"] for a in fs)), 1)]


def fit(rows, n, reg):
    train = [r for r in rows if r["active"] and r["y"] is not None]
    x = np.array([r["x"][:n] for r in train])
    y = np.array([r["y"] for r in train])
    w = np.zeros(n)
    penalty = np.eye(n)*reg
    penalty[0, 0] = 0
    for _ in range(25):
        p = 1/(1+np.exp(-x@w))
        w -= np.linalg.solve((x.T*(p*(1-p)))@x + penalty, x.T@(p-y)+penalty@w)
    return w.round(6)


def apply(r, w):
    if not r["active"]:
        return r["k"]
    score = r["x"][:len(w)] @ w
    if r["k"]:
        return int(r["q"] > (.15 if r["extra"] else .5) or score >= 0)
    return int(r["q"] >= .50 and score >= 0)


def metrics(rows, pred):
    fp = fn = s = b = 0
    for r, v in zip(rows, pred, strict=True):
        if r["y"] == 0:
            b += 1
            fp += v
        if r["y"] == 1:
            s += 1
            fn += 1-v
    return dict(fp=fp, fn=fn, s=s, b=b, errors=fp+fn, acc=round(100*(1-(fp+fn)/(s+b)), 3),
                balanced=round(100*(1-.5*(fp/b+fn/s)), 3))


def dev(variant):
    rows = read(False, variant)
    print(variant, "unchanged rule", metrics(rows, [r["old"] for r in rows]))
    ids = sorted({r["pid"] for r in rows})
    np.random.default_rng(746).shuffle(ids)
    folds = {pid: i % 8 for i, pid in enumerate(ids)}
    for n in (6, 12, 17):
        for reg in (1, 5, 20):
            weights = [fit([r for r in rows if folds[r["pid"]] != i], n, reg) for i in range(8)]
            print(n, reg, metrics(rows, [apply(r, weights[folds[r["pid"]]]) for r in rows]))
    return rows


if __name__ == "__main__":
    for variant in sys.argv[1:]:
        dev(variant)
