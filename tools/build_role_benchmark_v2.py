"""Build the second, sealed role benchmark (Q000...) and render blind contact sheets.

Disjoint from the 72 photos of role_benchmark_labels.json, the legacy scenes and all recognition fixtures.
Only SCRFD-10G proposes boxes; no role, salience, depth or VLM output exists when the labels are written.
"""
import hashlib
import io
import json
import random
import zipfile

from PIL import Image, ImageDraw, ImageFont

from build_role_benchmark import (
    BUILD, NON_PERSON_FG_IDS, ROOT, SCRFD_PATH, ScrfdProposer, load_exclusions, load_wider_annotations,
)

SEED = 20261215
PER_CATEGORY = 18
OUT_JSON = BUILD / "eval" / "role_v2_samples.json"
SHEETS_DIR = BUILD / "eval" / "role_v2_sheets"
CATEGORIES = {
    "posed_group": (("20--Family_Group/", "12--Group/"), (4, 18)),
    "ceremony_dining": (("17--Ceremony/", "16--Award_Ceremony/", "50--Celebration_Or_Party/", "31--Waiter_Waitress/"), (3, 16)),
    "portrait_with_crowd": (("0--Parade/", "13--Interview/", "9--Press_Conference/", "52--Photographers/"), (2, 14)),
    "sports_team_action": (("37--Soccer/", "35--Basketball/", "55--Sports_Coach_Trainer/"), (3, 16)),
    "wide_crowd_event": (("2--Demonstration/", "18--Concerts/", "10--People_Marching/", "3--Riot/"), (5, 24)),
    "everyday": (("19--Couple/", "22--Picnic/", "29--Students_Schoolkids/", "21--Festival/", "23--Shoppers/", "11--Meeting/"), (2, 14)),
}
PALETTE = [(255, 65, 54), (46, 204, 64), (60, 160, 255), (255, 133, 27), (220, 90, 240), (255, 220, 0), (57, 224, 224), (255, 120, 190)]


def used_before():
    hashes, names = load_exclusions()
    for p in json.loads((ROOT / "tools" / "role_benchmark_labels.json").read_text(encoding="utf8"))["photos"]:
        hashes.add(p["sha256"])
        names.add(p["source_path"])
    return hashes, names


def sample():
    rng = random.Random(SEED)
    hashes, names = used_before()
    proposer = ScrfdProposer(SCRFD_PATH)
    records = load_wider_annotations()
    out = []

    def add(dataset, path, raw, category, lo, hi):
        sha = hashlib.sha256(raw).hexdigest()
        if sha in hashes:
            return False
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        if min(image.size) < 320:
            return False
        faces = proposer.detect(image)
        if not lo <= len(faces) <= hi:
            return False
        widths = [(f["box"][2] - f["box"][0]) / image.width for f in faces]
        if category == "portrait_with_crowd" and (max(widths) < 0.06 or min(widths) > max(widths) * 0.65):
            return False
        hashes.add(sha)
        names.add(path)
        out.append(dict(source_dataset=dataset, source_path=path, category=category, sha256=sha,
                        width=image.width, height=image.height, faces=faces))
        return True

    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as archive:
        for category, (prefixes, (lo, hi)) in CATEGORIES.items():
            pool = [name for name, _, _ in records if name.startswith(prefixes) and name not in names]
            rng.shuffle(pool)
            count = 0
            for name in pool:
                count += add("WIDER_val", name, archive.read("WIDER_val/images/" + name), category, lo, hi)
                if count == PER_CATEGORY:
                    break
            print(category, count, flush=True)
    with zipfile.ZipFile(BUILD / "coco-instances.zip") as archive:
        coco = json.loads(archive.read("annotations/instances_val2017.json"))
    annotations = {}
    for a in coco["annotations"]:
        annotations.setdefault(a["image_id"], []).append(a)
    pool = []
    for info in coco["images"]:
        area = info["width"] * info["height"]
        anns = annotations.get(info["id"], [])
        if info["file_name"] not in names and any(a["category_id"] == 1 for a in anns) and any(
                not a.get("iscrowd") and a["category_id"] in NON_PERSON_FG_IDS and a["area"] >= 0.10 * area for a in anns):
            pool.append(info["file_name"])
    rng.shuffle(pool)
    with zipfile.ZipFile(BUILD / "coco-val.zip") as archive:
        count = 0
        for name in pool:
            count += add("coco_val2017", name, archive.read("val2017/" + name), "non_face_subject", 1, 8)
            if count == PER_CATEGORY:
                break
        print("non_face_subject", count)
    order = list(range(len(out)))
    random.Random(SEED + 1).shuffle(order)
    out = [out[i] for i in order]  # Category order never shows in the IDs.
    for i, photo in enumerate(out):
        photo["photo_id"] = f"Q{i:03d}"
        photo["split"] = "sealed2"
    return out


def render(photos):
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 17)
    tw, th, head = 960, 720, 26
    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wider, zipfile.ZipFile(BUILD / "coco-val.zip") as coco:
        tiles = []
        for p in photos:
            raw = wider.read("WIDER_val/images/" + p["source_path"]) if p["source_dataset"] == "WIDER_val" else coco.read("val2017/" + p["source_path"])
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            scale = min(tw / image.width, (th - head) / image.height)
            w, h = round(image.width * scale), round(image.height * scale)
            ox, oy = (tw - w) // 2, head + (th - head - h) // 2
            tile = Image.new("RGB", (tw, th), (20, 20, 24))
            tile.paste(image.resize((w, h), Image.Resampling.LANCZOS), (ox, oy))
            draw = ImageDraw.Draw(tile)
            draw.text((8, 3), f"{p['photo_id']}  ({len(p['faces'])} faces)", fill=(255, 255, 255), font=font)
            for f in p["faces"]:
                l, t, r, b = f["norm_box"]
                box = [ox + l * w, oy + t * h, ox + r * w, oy + b * h]
                color = PALETTE[f["idx"] % len(PALETTE)]
                draw.rectangle(box, outline=color, width=2)
                label = str(f["idx"])
                lw = draw.textlength(label, font=font) + 4
                ly = box[1] - 18 if box[1] - 18 >= head else box[3] + 1
                draw.rectangle([box[0], ly, box[0] + lw, ly + 17], fill=color)
                draw.text((box[0] + 2, ly - 1), label, fill=(0, 0, 0), font=font)
            tiles.append(tile)
    for s in range(0, len(tiles), 4):
        sheet = Image.new("RGB", (tw * 2, th * 2))
        for k, tile in enumerate(tiles[s:s + 4]):
            sheet.paste(tile, ((k % 2) * tw, (k // 2) * th))
        sheet.save(SHEETS_DIR / f"sheet_{s // 4:02d}.jpg", quality=90)


if __name__ == "__main__":
    photos = sample()
    OUT_JSON.write_text(json.dumps(photos), encoding="utf8")
    render(photos)
    print(len(photos), "photos", sum(len(p["faces"]) for p in photos), "faces")
