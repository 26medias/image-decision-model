"""Evaluate held-out data with thresholds calibrated only on dev negatives."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from model import Decision
from train import load, predict


def restore(path, device):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    model = Decision(ck["head"], ck["channels"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), ck


def budget(model):
    # Convolution, attention aggregation and linear MACs only (no BN, softmax or pooling).
    side = 64
    macs = 0
    for layer in model.encoder:
        if isinstance(layer, torch.nn.Conv2d):
            side //= layer.stride[0]
            macs += side**2 * layer.weight.numel()
    if model.scores is None:
        macs += side**2 * model.readout.weight.numel()
    else:
        macs += 2 * side**2 * model.scores.weight.numel() + model.readout.weight.numel()
    return sum(p.numel() for p in model.parameters()), macs


def threshold(neg, fpr=0.01):
    # Strict greater-than at inference, including when scores are tied.
    return float(np.sort(neg)[-1 - int(len(neg) * fpr)])


def measure(path, data, widths, device):
    model, ck = restore(path, device)
    params, macs = budget(model)
    scores = {part: predict(model, x).cpu().numpy() for part, (x, _) in data.items()}
    t = threshold(scores["dev"][data["dev"][1] == 0])
    test = scores["test"]
    y = data["test"][1]
    scene = scores["scene"] > t
    result = dict(
        model=path.stem,
        epoch=ck["epoch"],
        params=params,
        macs=macs,
        accuracy=((test > 0) == y).mean(),
        auc=roc_auc_score(y, test),
        logit_threshold=t,
        recall=(test[y == 1] > t).mean(),
        fpr=(test[y == 0] > t).mean(),
        coco_fpr=(scores["coco"] > t).mean(),
        scene_recall=scene.mean(),
    )
    for lo, hi in [(0, 8), (8, 12), (12, 16), (16, 24), (24, np.inf)]:
        result[f"scene_{lo}_{hi}"] = scene[(widths >= lo) & (widths < hi)].mean()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    data = {}
    for part in ("dev", "test", "scene", "coco"):
        x, y = load(part, args.device)
        data[part] = x, y.cpu().numpy()
    widths = np.load("data/scene.npz")["widths"]
    rows = [
        measure(path, data, widths, args.device)
        for path in sorted(Path("runs").glob(f"{args.tag}-*.pt"))
    ]
    with open(f"results/{args.tag}.csv", "w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for head in sorted(set(row["model"].rsplit("-", 1)[0] for row in rows)):
        group = [row for row in rows if row["model"].rsplit("-", 1)[0] == head]
        print(
            head,
            len(group),
            "runs",
            group[0]["params"],
            "params",
            group[0]["macs"],
            "MACs",
        )
        print(
            " ".join(
                f"{key}={np.mean([r[key] for r in group]):.2%}"
                for key in list(rows[0])[4:]
                if key != "logit_threshold"
            )
        )
