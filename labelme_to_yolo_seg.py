from __future__ import annotations

import argparse
import json
import re
import shutil
from hashlib import md5
from pathlib import Path


HASH_SUFFIX_RE = re.compile(r"_(?P<hash>[0-9a-f]{8})$")


def clamp01(v: float) -> float:
    if v < 0:
        return 0.0
    if v > 1:
        return 1.0
    return v


def build_json_index(raw_root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}

    for p in raw_root.rglob("*.json"):
        stem = p.stem
        if stem in index and index[stem] != p:
            duplicates.setdefault(stem, [index[stem]]).append(p)
            continue
        index[stem] = p

    if duplicates:
        lines = []
        for stem, paths in sorted(duplicates.items()):
            joined = ", ".join(str(x) for x in paths)
            lines.append(f"{stem}: {joined}")
        raise RuntimeError(
            "Duplicate JSON stems found under raw_root; cannot map split images uniquely.\n"
            + "\n".join(lines[:20])
            + ("\n..." if len(lines) > 20 else "")
        )
    return index


def file_md5(path: Path) -> str:
    h = md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_json_for_stem(base_stem: str, split_img_path: Path, json_index: dict[str, Path]) -> Path | None:
    # Exact match is preferred.
    if base_stem in json_index:
        return json_index[base_stem]

    # Some split filenames were shortened (e.g., WhatsApp names without seconds).
    prefix_matches = [p for stem, p in json_index.items() if stem.startswith(base_stem)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]

    if len(prefix_matches) > 1:
        split_hash = file_md5(split_img_path)
        content_matches: list[Path] = []
        for json_path in prefix_matches:
            try:
                data = json.loads(json_path.read_text())
                raw_img_name = data.get("imagePath")
                if not raw_img_name:
                    continue
                raw_img_path = json_path.parent / raw_img_name
                if not raw_img_path.exists():
                    continue
                if file_md5(raw_img_path) == split_hash:
                    content_matches.append(json_path)
            except Exception:
                continue
        if len(content_matches) == 1:
            return content_matches[0]
    return None


def original_stem_from_split_name(split_image_name: str) -> str:
    stem = Path(split_image_name).stem
    m = HASH_SUFFIX_RE.search(stem)
    return stem[: m.start()] if m else stem


def shape_to_seg_row(shape: dict, w: int, h: int, class_map: dict[str, int]) -> str | None:
    if shape.get("shape_type") != "polygon":
        return None

    label = str(shape.get("label", "")).strip()
    if label not in class_map:
        raise ValueError(f"Unknown label '{label}' (class_map={class_map})")
    cls_id = class_map[label]

    pts = shape.get("points") or []
    if len(pts) < 3:
        return None

    coords: list[str] = []
    for pt in pts:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"Bad point: {pt!r}")
        x, y = float(pt[0]), float(pt[1])
        x_n = clamp01(x / float(w))
        y_n = clamp01(y / float(h))
        coords.append(f"{x_n:.6f}")
        coords.append(f"{y_n:.6f}")

    return " ".join([str(cls_id), *coords])


def convert_one(json_path: Path, label_out_path: Path, class_map: dict[str, int]) -> int:
    data = json.loads(json_path.read_text())
    # Override label based on parent folder name
    folder_name = json_path.parent.name
    w = int(data["imageWidth"])
    h = int(data["imageHeight"])
    shapes = data.get("shapes", [])

    rows: list[str] = []
    for shape in shapes:
        shape["label"] = folder_name  # override toilet → Aquapro/Montecarlo/Smart
        row = shape_to_seg_row(shape, w, h, class_map)
        if row:
            rows.append(row)

    label_out_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        label_out_path.write_text("\n".join(rows) + "\n")
    else:
        label_out_path.write_text("")
    return len(rows)


def backup_labels(label_dirs: list[Path], backup_root: Path) -> None:
    if backup_root.exists():
        shutil.rmtree(backup_root)
    for d in label_dirs:
        if d.exists():
            target = backup_root / d.relative_to(Path("."))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(d, target)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert LabelMe polygon JSONs to YOLO segmentation labels using an existing train/val image split.")
    ap.add_argument("--raw-root", default="data/raw", type=Path)
    ap.add_argument("--dataset-root", default="yolo_dataset", type=Path)
    ap.add_argument("--class-map", default="toilet:0", help="Comma-separated label:id pairs, e.g. 'toilet:0,seat_cover:1'")
    ap.add_argument("--backup-dir", default="yolo_dataset_labels_detect_backup", type=Path)
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    class_map: dict[str, int] = {}
    for item in args.class_map.split(","):
        if not item.strip():
            continue
        name, cid = item.split(":", 1)
        class_map[name.strip()] = int(cid.strip())
    if not class_map:
        raise SystemExit("Empty class map")

    images_root = args.dataset_root / "images"
    labels_root = args.dataset_root / "labels"
    splits = ["train", "val"]
    label_dirs = [labels_root / s for s in splits]

    if not args.no_backup:
        backup_labels(label_dirs, args.backup_dir)
        print(f"Backed up current labels to {args.backup_dir}")

    json_index = build_json_index(args.raw_root)
    converted = 0
    missing_json = []
    total_rows = 0

    for split in splits:
        img_dir = images_root / split
        out_dir = labels_root / split
        if not img_dir.exists():
            print(f"Skip missing image dir: {img_dir}")
            continue

        # Clear old txt labels only (leave cache files alone).
        if out_dir.exists():
            for txt in out_dir.glob("*.txt"):
                txt.unlink()
        out_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            base_stem = original_stem_from_split_name(img_path.name)
            json_path = resolve_json_for_stem(base_stem, img_path, json_index)
            if not json_path:
                missing_json.append((split, img_path.name, base_stem))
                continue

            label_path = out_dir / f"{img_path.stem}.txt"
            rows = convert_one(json_path, label_path, class_map)
            total_rows += rows
            converted += 1

    print(f"Converted labels for {converted} images")
    print(f"Total polygon rows written: {total_rows}")
    if missing_json:
        print(f"Missing JSON for {len(missing_json)} split images")
        for split, img_name, base_stem in missing_json[:50]:
            print(f"  {split}/{img_name} -> looked for stem '{base_stem}'")
        if len(missing_json) > 50:
            print(f"  ... and {len(missing_json) - 50} more")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
