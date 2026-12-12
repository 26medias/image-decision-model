"""Send actual 64x64 grayscale held-out inputs to firmware instead of camera frames."""

import argparse
import sys
from pathlib import Path
from statistics import median
import numpy as np
import torch
from monitor import connect, request

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from packed import unpack, predict  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--port", default="/dev/ttyUSB0")
args = parser.parse_args()
inputs = np.load(root / "data/test.npz")["images"][:32]
model, t = unpack((root / "camera/base.idm").read_bytes())
expected = predict(model, torch.from_numpy(inputs)[:, None]).numpy()
errors = []
elapsed = []
labels = []
with connect(args.port) as link:
    for x, score in zip(inputs, expected):
        meta, _ = request(link, x.tobytes())
        errors.append(abs(float(score) - meta["logit"]))
        elapsed.append(meta["us"])
        labels.append(meta["label"])
        assert abs(meta["threshold"] - t) < 1e-5
        assert meta["label"] == ("Face" if score > t else "None")
assert max(errors) < 0.001
print(
    f"{len(labels)} agreed, Face={labels.count('Face')} None={labels.count('None')}, max logit error {max(errors):.7f}, median {median(elapsed) / 1000:.2f} ms"
)
