"""Export build/eval/role_bench_features.json to a flat TSV for zero-dependency Java replay."""
import json
from pathlib import Path

ROOT = Path(r"c:\Users\corne\Documents\Custom_gallery_app")
FEAT_PATH = ROOT / "build" / "eval" / "role_bench_features.json"
OUT_TSV = ROOT / "build" / "eval" / "role_replay_in.tsv"


def main():
    doc = json.loads(FEAT_PATH.read_text(encoding="utf8"))
    lines = []
    # Header: tab-separated per face, photo metadata repeated on each row
    cols = [
        "photo_id", "split", "category", "scene_truth",
        "img_w", "img_h", "has_no_fg", "mask_fg_cov",
        "scene_person_cnt", "max_scene_ph", "scene_fg_depth",
        "has_larger_non_face_fg", "max_non_person_area", "incidental_margin",
        "s6_posed", "s6_candid", "s6_portrait", "s6_incidental", "s6_crowd", "s6_printed",
        "face_idx", "label",
        "left", "top", "right", "bottom",
        "scrfd_score", "abs_euler_y", "roll", "sharpness", "contrast",
        "edge_acuity", "min_axis_edge", "max_axis_edge",
        "matched_ph", "ai_saliency", "face_only_sal", "sal_contrast", "sal_conn",
        "rel_max_dim", "ai_depth", "raw_norm", "yolo_score",
        "matched_body_sal", "role_margin", "face_only_depth", "matched_person_area",
    ]
    lines.append("\t".join(cols))
    for p in doc["photos"]:
        s6 = p["scene_6way"]
        for f in p["faces"]:
            nb = f["norm_box"]
            row = [
                p["photo_id"], p["split"], p["category"], p["scene_truth"],
                str(p["width"]), str(p["height"]),
                "1" if p["has_no_fg"] else "0",
                str(p["mask_fg_coverage"]),
                str(p["scene_person_count"]),
                str(p["max_scene_person_height"]),
                str(p["scene_fg_depth"]),
                "1" if p["has_larger_non_face_fg_person"] else "0",
                str(p["max_non_person_fg_area"]),
                str(p["incidental_scene_margin"]),
                str(s6["scenePosedGroup"]),
                str(s6["sceneCandidGroup"]),
                str(s6["scenePortraitFg"]),
                str(s6["sceneIncidentalScenic"]),
                str(s6["sceneDenseCrowd"]),
                str(s6["scenePrintedDepiction"]),
                str(f["idx"]), f["label"],
                str(nb[0]), str(nb[1]), str(nb[2]), str(nb[3]),
                str(f["scrfd_score"]), str(f["abs_euler_y"]), str(f["roll"]),
                str(f["sharpness"]), str(f["contrast"]),
                str(f["edge_acuity"]), str(f["min_axis_edge"]), str(f["max_axis_edge"]),
                str(f["matched_person_height"]),
                str(f["ai_saliency"]), str(f["face_only_saliency"]),
                str(f["saliency_local_contrast"]), "1" if f["saliency_connected_to_anchor"] else "0",
                str(f["rel_max_dim"]), str(f["ai_depth"]),
                str(f["raw_feature_norm"]), str(f["yolo_person_score"]),
                str(f["matched_person_body_saliency"]), str(f["role_margin"]),
                str(f["face_only_depth"]), str(f["matched_person_area"]),
            ]
            lines.append("\t".join(row))
    OUT_TSV.write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"Exported {len(lines) - 1} face rows across {len(doc['photos'])} photos -> {OUT_TSV}")


if __name__ == "__main__":
    main()
