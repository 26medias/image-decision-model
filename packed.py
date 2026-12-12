"""Pack q1 models into a small binary and check weight-only quantization."""

import csv
from io import BytesIO
from pathlib import Path
import struct
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

from evaluate import restore
from model import Decision
from train import load, predict

HEADER = struct.Struct("<4s5Bf")


def folded(model):
    for i in range(0, len(model.encoder), 3):
        model.encoder[i] = fuse_conv_bn_eval(model.encoder[i], model.encoder[i + 1])
        model.encoder[i + 1] = nn.Identity()
    return model


def layers(model):
    yield from model.encoder[::3]
    yield model.scores
    yield model.readout


@torch.no_grad()
def pack(model, threshold):
    if model.head != "q1" or len(model.encoder) != 15:
        raise ValueError("Expected a five-layer single-query network")
    channels = [layer.out_channels for layer in model.encoder[::3]]
    data = bytearray(HEADER.pack(b"IDM1", *channels, threshold))
    for layer in layers(model):
        w = layer.weight.flatten(1)
        scale = w.abs().amax(1).clamp_min(1e-12) / 127
        quant = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
        data.extend(scale.cpu().numpy().astype("<f4").tobytes())
        if layer.bias is not None:
            data.extend(layer.bias.cpu().numpy().astype("<f4").tobytes())
        data.extend(quant.cpu().numpy().tobytes())
    return bytes(data)


@torch.no_grad()
def unpack(data):
    stream = BytesIO(data)
    magic, *channels, threshold = HEADER.unpack(stream.read(HEADER.size))
    if magic != b"IDM1" or min(channels) == 0:
        raise ValueError("Invalid IDM1 header")
    model = folded(Decision("q1", channels).eval())

    def read(n, dtype="<f4"):
        raw = stream.read(n * np.dtype(dtype).itemsize)
        return torch.tensor(np.frombuffer(raw, dtype, count=n), dtype=torch.float32)

    for layer in layers(model):
        n = layer.weight.shape[0]
        scales = read(n)
        if layer.bias is not None:
            layer.bias.copy_(read(n))
        q = read(layer.weight.numel(), "i1").reshape(n, -1)
        layer.weight.copy_((q * scales[:, None]).view_as(layer.weight))
    if stream.read(1):
        raise ValueError("Unexpected trailing bytes")
    return model, threshold


def export():
    x, y = load("test", "cuda")
    scene, _ = load("scene", "cuda")
    coco, _ = load("coco", "cuda")
    rows = []
    Path("models").mkdir(exist_ok=True)
    for tag in ("base", "nano", "subk"):
        with open(f"results/{tag}.csv") as f:
            experiments = list(csv.DictReader(f))
        for run in experiments:
            name = run["model"]
            if "-q1-" not in name:
                continue
            model, _ = restore(f"runs/{name}.pt", "cpu")
            blob = pack(folded(model), float(run["logit_threshold"]))
            dest = Path(f"models/{name}.idm")
            dest.write_bytes(blob)
            packed, t = unpack(dest.read_bytes())
            packed.cuda()
            scores = predict(packed, x)
            positives = predict(packed, scene)
            negatives = predict(packed, coco)
            rows.append(
                dict(
                    model=name,
                    bytes=len(blob),
                    accuracy=((scores > 0) == y).float().mean().item(),
                    recall=(scores[y == 1] > t).float().mean().item(),
                    fpr=(scores[y == 0] > t).float().mean().item(),
                    default_scene_recall=(positives > 0).float().mean().item(),
                    default_coco_fpr=(negatives > 0).float().mean().item(),
                    scene_recall=(positives > t).float().mean().item(),
                    coco_fpr=(negatives > t).float().mean().item(),
                )
            )
    with open("results/packed.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def classify(path, image):
    model, t = unpack(Path(path).read_bytes())
    gray = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"Could not decode {image}")
    frame = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    score = predict(model, torch.from_numpy(frame)[None, None]).item()
    print("Face" if score > t else "None")


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    elif len(sys.argv) == 3:
        classify(*sys.argv[1:])
    else:
        raise SystemExit(
            "Usage: python packed.py export | python packed.py MODEL.idm IMAGE.jpg"
        )
