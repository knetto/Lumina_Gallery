"""Reproduce the local role experiments using the evaluation cache and local llama-server."""
import argparse
import base64
import io
import json
from pathlib import Path
import time
import urllib.request
import zipfile

from PIL import Image
from role_arbiter import B, gates, read
from ablate_qwen import parse_json_with_logprobs


def prompt(n, focused):
    if focused:
        source = Path("app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerCore.kt")
        text = source.read_text(encoding="utf8").split("fun focusedPrompt", 1)[1].split('"""')[1]
        return "\n".join(line[8:] for line in text.splitlines() if line.strip()).replace("$n", str(n))
    return f"""Which people was the photographer trying to capture? The numbered boxes only locate faces. The main subject may have NO box or be facing away.
First identify the main action and who is performing it. For each number check that person's body, activity and relationship to the main subject.
S = intended subject or member of the same group posing or acting together. Include back rows, children, teammates in play and ceremony participants.
B = incidental person, passerby, spectator, separate group, or face on a sign or screen. Being close, centered or sharp is not enough. At parades and street events distinguish the performers from people merely watching. In a wide anonymous crowd without a specific subject all may be B.
Return only JSON with a short scene description and a role for each number from 1 to {n}. Example format:
{{"scene":"players on field with spectators","roles":{{"1":"S","2":"B"}}}}"""


def infer(image, faces, focused):
    jpeg, numbered = gates.render_som_all(image, faces, 768)
    n = len(faces)
    payload = dict(model="local", temperature=0., max_tokens=min(320, max(96, n*10+48)),
                   cache_prompt=True, logprobs=True, top_logprobs=6,
                   messages=[
                       dict(role="system", content="You are a photo gallery assistant."),
                       dict(role="user", content=[
                           dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," +
                                                                 base64.b64encode(jpeg).decode())),
                           dict(type="text", text=prompt(n, focused))])])
    request = urllib.request.Request(gates.BASE_URL + "/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        body = json.load(response)
    ms = 1000*(time.perf_counter()-start)
    choice = body["choices"][0]
    scene, roles, probs, missing = parse_json_with_logprobs(
        choice["message"].get("content") or "", (choice.get("logprobs") or {}).get("content") or [], n)
    return dict(skipped=False, wall_ms=ms, roles=roles, probs=probs, missing=missing,
                num_to_face_idx={str(k): f["idx"] for k, f in numbered})


def run(tag):
    focused = tag.startswith("focused")
    q8 = tag.endswith("_q8")
    cache = B / f"v2_qwen_{tag}.jsonl"
    done = {json.loads(line)["photo_id"] for line in cache.read_text().splitlines()} if cache.exists() else set()
    targets = {}
    if focused:
        for split in (False, True):
            for r in read(split, "q8" if q8 else "original"):
                if r["ask"] and not r["k"] and not r["active"] and (r["q"] or 0) >= .70:
                    targets.setdefault(r["pid"], set()).add(r["idx"])
    photos = [p for name in ("role_bench_features", "role_v2_features")
              for p in json.loads((B / (name + ".json")).read_text(encoding="utf8"))["photos"]
              if p["source_dataset"] != "user_upload" and p["photo_id"] not in done
              and (not focused or p["photo_id"] in targets)]
    if not photos:
        return
    models = gates.MODELS_DIR / "qwen35_2b"
    projector = "mmproj-Q8_0.gguf" if q8 else "mmproj-F16.gguf"
    proc, log, _ = gates.start_server(models / "Qwen3.5-2B-Q4_0.gguf", models / projector, "role_" + tag)
    try:
        with zipfile.ZipFile("build/WIDER_val.zip") as wider, zipfile.ZipFile("build/coco-val.zip") as coco, \
                cache.open("a", encoding="utf8") as out:
            for p in photos:
                pid = p["photo_id"]
                faces = p["faces"]
                if focused:
                    faces = sorted((f for f in faces if f["idx"] in targets[pid]), key=lambda f: f["norm_box"][0])
                raw = (wider.read("WIDER_val/images/" + p["source_path"]) if p["source_dataset"] == "WIDER_val"
                       else coco.read("val2017/" + p["source_path"]))
                result = infer(Image.open(io.BytesIO(raw)).convert("RGB"), faces, focused)
                print(json.dumps(dict(photo_id=pid, **result)), file=out, flush=True)
    finally:
        proc.terminate()
        proc.wait(10)
        log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=["intent", "focused", "focused_q8"])
    run(parser.parse_args().tag)
