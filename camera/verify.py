"""Check identical quantized weights and all held-out crop logits."""

from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from packed import unpack, predict  # noqa: E402

blob = (root / "camera/base.idm").read_bytes()
images = np.load(root / "data/test.npz")["images"]
with tempfile.TemporaryDirectory() as tmp:
    exe = tmp + "/check"
    subprocess.run(
        ["g++", "-O3", str(root / "camera/check.cpp"), "-o", exe], check=True
    )
    got = np.fromstring(
        subprocess.check_output([exe], input=blob + images.tobytes()), sep=" "
    )
torch.set_num_threads(4)
net, t = unpack(blob)
expected = predict(net, torch.from_numpy(images)[:, None]).numpy()
print(
    "samples",
    len(got),
    "max logit error",
    np.abs(got - expected).max(),
    "decision differences",
    np.count_nonzero((got > t) != (expected > t)),
)
np.testing.assert_allclose(got, expected, atol=0.0001)
np.testing.assert_array_equal(got > t, expected > t)
