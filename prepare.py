"""Build deterministic 64x64 grayscale trials from the original archives."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

import cv2
import numpy as np

DATA = Path("data")
RAW = DATA / "raw"
cv2.setNumThreads(1)


def annotations(split):
    with ZipFile(RAW / "wider_face_split.zip") as z:
        lines = iter(
            z.read(f"wider_face_split/wider_face_{split}_bbx_gt.txt")
            .decode()
            .splitlines()
        )
        for name in lines:
            n = int(next(lines))
            # Images with zero boxes still have a placeholder row.
            rows = [tuple(map(int, next(lines).split())) for _ in range(max(1, n))]
            if n:
                yield split, name, rows


def resize(gray):
    return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)


def overlaps(x, y, side, boxes):
    return any(
        x < a + w and x + side > a and y < b + h and y + side > b
        for a, b, w, h, *_ in boxes
    )


def pairs(im, boxes, rng, count):
    height, width = im.shape
    candidates = [
        (x, y, w, h)
        for x, y, w, h, _, _, _, invalid, occ, _ in boxes
        if not invalid
        and occ < 2
        and w >= 12
        and h >= 12
        and x >= 0
        and y >= 0
        and x + w <= width
        and y + h <= height
    ]
    if not candidates:
        return
    found = 0
    for _ in range(count * 8):
        x, y, w, h = rng.choice(candidates)
        side = round(w * 64 / rng.uniform(12, 36))
        if not max(h, 64) <= side <= min(height, width):
            continue
        for _ in range(12):
            u = rng.randint(0, width - side)
            v = rng.randint(0, height - side)
            if not overlaps(u, v, side, boxes):
                break
        else:
            continue
        a = rng.randint(max(0, x + w - side), min(x, width - side))
        b = rng.randint(max(0, y + h - side), min(y, height - side))
        yield resize(im[b : b + side, a : a + side]), 1, w * 64 / side
        yield resize(im[v : v + side, u : u + side]), 0, 0
        found += 1
        if found == count:
            return


archives = {}


def decode(task):
    split, name, boxes = task
    if split not in archives:
        archives[split] = ZipFile(RAW / f"WIDER_{split}.zip")
    raw = archives[split].read(f"WIDER_{split}/images/{name}")
    digest = sha256(raw).hexdigest()
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    part = (
        "test"
        if split == "val"
        else ("dev" if int(digest[:8], 16) % 10 == 0 else "train")
    )
    rng = random.Random(digest)
    samples = [
        (part, *row, digest)
        for row in pairs(im, boxes, rng, 4 if part == "train" else 1)
    ]
    if part == "test":
        widths = [row[2] for row in boxes if not row[7] and row[2] > 0]
        if widths:
            samples.append(
                ("scene", resize(im), 1, max(widths) * 64 / im.shape[1], digest)
            )
    return digest, samples


def save(part, rows):
    images, labels, widths, ids = zip(*rows)
    print(
        part, len(images), "positive", sum(labels), "sources", len(set(ids)), flush=True
    )
    np.savez(
        DATA / f"{part}.npz",
        images=np.stack(images),
        labels=np.uint8(labels),
        widths=np.float32(widths),
        ids=np.array(ids, dtype="S64"),
    )


def wider():
    parts = {k: [] for k in ("train", "dev", "test", "scene")}
    seen = set()
    with ProcessPoolExecutor(8) as pool:
        for split in ("val", "train"):
            for digest, samples in pool.map(decode, annotations(split), chunksize=32):
                if digest in seen:
                    continue
                seen.add(digest)
                for part, *row in samples:
                    parts[part].append(row)
    for part, rows in parts.items():
        save(part, rows)


def coco():
    with ZipFile(RAW / "annotations_trainval2017.zip") as z:
        meta = json.loads(z.read("annotations/instances_val2017.json"))
    people = {a["image_id"] for a in meta["annotations"] if a["category_id"] == 1}
    rows = []
    with ZipFile(RAW / "val2017.zip") as z:
        for item in meta["images"]:
            if item["id"] not in people:
                raw = z.read("val2017/" + item["file_name"])
                im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                rows.append((resize(im), 0, 0, sha256(raw).hexdigest()))
    save("coco", rows)


if __name__ == "__main__":
    for task in sys.argv[1:] or ["wider", "coco"]:
        {"wider": wider, "coco": coco}[task]()
