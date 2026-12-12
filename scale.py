"""Re-read original scenes at several resolutions without retraining."""

import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from evaluate import restore, threshold
from prepare import RAW
from train import predict


def frames(part, sides):
    ids = np.load(f"data/{part}.npz")["ids"]
    lookup = {digest.decode(): i for i, digest in enumerate(ids)}
    arrays = {side: np.empty((len(ids), side, side), np.uint8) for side in sides}
    with ZipFile(RAW / ("val2017.zip" if part == "coco" else "WIDER_val.zip")) as z:
        for name in z.namelist():
            if not name.endswith(".jpg"):
                continue
            raw = z.read(name)
            idx = lookup.pop(sha256(raw).hexdigest(), None)
            if idx is not None:
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                for side, array in arrays.items():
                    array[idx] = cv2.resize(
                        image, (side, side), interpolation=cv2.INTER_AREA
                    )
    assert not lookup
    assert np.array_equal(arrays[64], np.load(f"data/{part}.npz")["images"])
    return arrays


def main():
    sizes = [64, 96, 128]
    pos = frames("scene", sizes)
    neg = frames("coco", sizes)
    widths = np.load("data/scene.npz")["widths"]
    order = np.random.default_rng(17).permutation(len(neg[64]))
    rows = []
    for side in sizes:
        x = (
            torch.from_numpy(np.concatenate([pos[side], neg[side][order]]))
            .unsqueeze(1)
            .cuda()
        )
        for path in sorted(Path("runs").glob("base-*.pt")):
            model, _ = restore(path, "cuda")
            scores = predict(model, x).cpu().numpy()
            scene, calib, check = np.split(scores, [len(widths), len(widths) + 1100])
            t = threshold(calib)
            row = dict(
                model=path.stem,
                side=side,
                threshold=t,
                recall=(scene > t).mean(),
                coco_fpr=(check > t).mean(),
                small=(scene[widths < 8] > t).mean(),
                medium=(scene[(widths >= 8) & (widths < 16)] > t).mean(),
                large=(scene[widths >= 16] > t).mean(),
            )
            rows.append(row)
    with open("results/scale.csv", "w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
