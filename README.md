# Image Decision Model

A tiny binary classifier for face presence on ESP32-CAM and Raspberry Pi Zero W. Each image produces `Face` or `None`. The first experiments compare average pooling, maximum pooling and one or four learned spatial queries.

The smallest [packed model](models/subk-q1-17.idm) is 965 bytes. The 6,977-byte [base model](models/base-q1-17.idm) is the better starting point for accuracy. Both struggle with small faces in full scenes. These are research prototypes. See the [experiment journal](JOURNAL.md) for thresholds, tradeoffs and limitations.

## Try a local image

Use Python 3.12 from the repository root. The included models run on CPU without datasets.

```sh
python -m pip install -r requirements.txt
python packed.py models/base-q1-17.idm /path/to/photo.jpg
```

The command converts the whole image to 64×64 grayscale and uses the stricter threshold stored in the file. For a quick comparison, substitute `models/subk-q1-17.idm`. Each binary contains five channel widths, a threshold, per-output scales, biases where used and signed eight-bit weights. The reference implementation restores floating-point weights for inference.

## Reproduce the pilot

Use a CUDA-enabled PyTorch installation for the full run. Allow about 3.2 GiB for archives and prepared arrays. Sources are [WIDER FACE](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html) via the [CUHK mirror](https://huggingface.co/datasets/CUHK-CSE/wider_face) and [COCO 2017](https://cocodataset.org/#download). Review source terms before reuse. No dataset images are committed.

```sh
./download.sh
python prepare.py
python -m unittest -v
python train.py
python evaluate.py base
python train.py --tag nano --heads avg q1 --channels 4 4 6 6 4
python evaluate.py nano
python scale.py
python train.py --tag subk --heads q1 --channels 4 4 6 4 4
python evaluate.py subk
python packed.py export
```

Training writes local checkpoints to `runs/` and development curves to `results/`. Evaluation writes per-seed CSVs. Reproducing a tag replaces its outputs. For new trials, choose a fresh tag and append a journal entry. The export command regenerates the nine pilot binaries under `models/`.

## Live camera

The [ESP32-S3 monitor](camera/README.md) streams frames over USB with a matching on-device decision and inference time. The firmware uses the base single-query weights. See the [journal](JOURNAL.md) for hardware validation and limitations.
