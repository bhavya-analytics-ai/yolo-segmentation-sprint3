# save as validate_seg_labels.py
from pathlib import Path

LABEL_DIRS = [Path("yolo_dataset/labels/train"), Path("yolo_dataset/labels/val")]
ALLOWED_CLASSES = {0}  # change if you have more classes

def is_float(x):
    try:
        float(x)
        return True
    except:
        return False

bad = []
stats = {"files": 0, "rows": 0, "detect_like": 0}

for label_dir in LABEL_DIRS:
    if not label_dir.exists():
        bad.append((str(label_dir), "missing label directory"))
        continue

    for f in sorted(label_dir.glob("*.txt")):
        stats["files"] += 1
        text = f.read_text().strip()

        if not text:
            bad.append((str(f), "empty file"))
            continue

        for ln, line in enumerate(text.splitlines(), 1):
            stats["rows"] += 1
            parts = line.strip().split()

            if not parts:
                bad.append((str(f), f"line {ln}: blank line"))
                continue

            if not all(is_float(p) for p in parts):
                bad.append((str(f), f"line {ln}: non-numeric value"))
                continue

            # class id
            cls = float(parts[0])
            if int(cls) != cls:
                bad.append((str(f), f"line {ln}: class id is not integer ({parts[0]})"))
                continue
            cls = int(cls)
            if cls not in ALLOWED_CLASSES:
                bad.append((str(f), f"line {ln}: unexpected class id {cls}"))
                continue

            n = len(parts)

            # detect format is exactly 5 tokens: class xc yc w h
            if n == 5:
                stats["detect_like"] += 1
                bad.append((str(f), f"line {ln}: looks like DETECT label (5 tokens), not SEGMENT"))
                continue

            if n < 7:
                bad.append((str(f), f"line {ln}: too few tokens for polygon ({n})"))
                continue

            coords = [float(x) for x in parts[1:]]
            if len(coords) % 2 != 0:
                bad.append((str(f), f"line {ln}: odd number of polygon coords ({len(coords)})"))
                continue

            if len(coords) < 6:
                bad.append((str(f), f"line {ln}: fewer than 3 polygon points"))
                continue

            for i, c in enumerate(coords, 1):
                if c < 0 or c > 1:
                    bad.append((str(f), f"line {ln}: coord #{i} out of range [0,1]: {c}"))
                    break

print("Checked files:", stats["files"])
print("Checked rows:", stats["rows"])
print("Detect-like rows:", stats["detect_like"])
print("Problems found:", len(bad))

for path, msg in bad[:200]:
    print(f"{path} -> {msg}")

if len(bad) > 200:
    print(f"... and {len(bad)-200} more")
