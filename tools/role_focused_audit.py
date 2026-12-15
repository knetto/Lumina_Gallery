"""Secondary experiment using the original Qwen scores and a narrower second view."""
from role_arbiter import read, records, metrics
from role_decision_audit import floor

def focused(rows, replies):
    probs = {(pid, idx): r["probs"].get(n) for pid, r in replies.items()
             for n, idx in r["num_to_face_idx"].items()}
    output = []
    calls = set()
    for r in rows:
        result = r["old"]
        if (r["ask"] and not r["active"] and not r["k"] and (r["q"] or 0) >= .70
                and r["x"][12] >= 1/3 and (r["x"][3]+1)/2 >= .35):
            calls.add(r["pid"])
            assert r["pid"] in replies
            if (probs.get((r["pid"], r["idx"])) or 0) >= .90:
                result = 1
        output.append(result)
    return output, calls


def audit(test):
    models = [read(test, key) for key in ("original", "q8", "intent")]
    focused_answers = []
    for rows, suffix in zip(models[:2], ("", "_q8")):
        replies = {r["photo_id"]: r for r in records(f"v2_qwen_focused{suffix}.jsonl")}
        focused_answers.append({(pid, i): r["probs"].get(n) for pid, r in replies.items()
                                for n, i in r["num_to_face_idx"].items()})
        pred, calls = focused(rows, replies)
        print(suffix or "F16", "extra calls", len(calls), "ms", sum(replies[pid]["wall_ms"] for pid in calls))
        print("original", metrics(rows, [r["old"] for r in rows]))
        print("focused", metrics(rows, pred))
        print("changed faces", [(r["pid"],r["idx"],r["y"]) for r, p in zip(rows, pred) if r["old"] != p])
        floor(rows)

    # Give the oracle all recorded scores, even on boxes that production would never review.
    # A missing full-scene response is credited as correct. Focused responses can only rescue.
    stuck = 0
    for trio in zip(*models, strict=True):
        r = trio[0]
        key = (r["pid"], r["idx"])
        assert all((s["pid"], s["idx"]) == key and s["y"] == r["y"] for s in trio)
        if r["y"] is None or r["k"] == r["y"] or any(s["q"] is None for s in trio):
            continue
        if r["k"]:
            stuck += int(all(s["q"] > .50 for s in trio))
        else:
            stuck += int(all(s["q"] < .70 for s in trio) and
                         all(key not in scores or (scores[key] is not None and scores[key] < .90)
                             for scores in focused_answers))
    print("Unavoidable errors for these fixed actions", stuck)


if __name__ == "__main__":
    audit(False)
    audit(True)
