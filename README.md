# Image Decision Model

**Can one learned query tell whether a 64×64 image contains a face?** A small convolutional network turns the image into a grid of feature vectors. A single query learns how much each location should contribute to the answer. The output is one label per frame, `Face` or `None`. It doesn't identify people, count faces or draw boxes.

- **Architecture.** Replacing average pooling with a learned query added 16 weights and raised mean crop accuracy from 85.88% to 86.68% across three seeds.
- **Hardware.** The 6,977-byte base model ran in a median **29.75 ms** on an ESP32-S3. All 32 USB test predictions matched Python. The camera sensor is still offline.
- **Limit.** The smallest model fits in **965 bytes** and scored 81.10% on balanced crops. Even the base model caught only 11.05% of positive full scenes at its stored thresholds.

[Architecture](#architecture) · [Run on CPU](#try-it-on-cpu) · [Inspect a decision](#inspect-a-decision) · [Experiments](#experiments) · [ESP32-S3 test](#esp32-s3-inference-test) · [Training](#reproduce-the-experiments) · [Journal](JOURNAL.md)

## Architecture

![Base Q1 architecture. Five convolution blocks produce an 8 by 8 grid of 16-channel vectors. A scoring branch computes 64 softmax weights. The second branch supplies the original vectors for a weighted sum and a linear classifier.](examples/architecture.svg)

The [PyTorch model](model.py) borrows one idea from the Perceiver. A small set of learned queries summarizes many input locations. Here a convolutional encoder extracts local features, then a single query pools them in one pass. There is no latent transformer or pairwise attention between locations. In `base-q1-17`, `base` names the channel widths, `q1` means one query and `17` is the training seed.

### From pixels to 64 feature vectors

The model receives a grayscale image normalized to `pixel / 127.5 - 1`. Each block applies a bias-free 3×3 convolution with one pixel of zero padding, batch normalization and ReLU. The first three blocks halve the side length. The last two mix context without shrinking the grid further.

| Base Q1 stage | Output per image (H × W × C) | Receptive field | Trainable parameters | MACs |
|---|---:|---:|---:|---:|
| Conv 1 | 32 × 32 × 8 | 3 × 3 | 88 | 73,728 |
| Conv 2 | 16 × 16 × 8 | 7 × 7 | 592 | 147,456 |
| Conv 3 | 8 × 8 × 16 | 15 × 15 | 1,184 | 73,728 |
| Conv 4 | 8 × 8 × 16 | 31 × 31 | 2,336 | 147,456 |
| Conv 5 | 8 × 8 × 16 | 47 × 47 | 2,336 | 147,456 |
| Query scores + weighted sum | 16 values | Whole grid | 16 | 2,048 |
| Linear readout | 1 logit | Whole grid | 17 | 16 |
| **Total** | | | **6,569** | **591,888** |

A multiply–accumulate (MAC) counts one product added to a sum. For example, Conv 2 costs `16 × 16 × 8 × (3 × 3 × 8)` MACs. The [estimator](evaluate.py) counts dense convolutions, weighted sums and linear layers. It omits normalization, activation functions, softmax, pooling reductions and memory traffic. Parameter counts include batch normalization's trainable scale and offset.

The centers of neighboring grid cells are eight input pixels apart, but each cell can see a **47×47** region, including padding near the edges. Adjacent cells share much of their input. A bright cell in the attention map cannot locate a face to an 8×8 patch.

### What the query learns

Flatten the last feature map into a matrix $F$ with 64 rows and 16 columns. Each row $f_i$ describes one location. Two learned 16-element vectors have different jobs.

1. **Choose where to look.** A bias-free 1×1 convolution computes $s_i = q^T f_i$. The vector $q$ is shared across all locations and images. The resulting scores depend on the image.
2. **Pool across locations.** Softmax over the 64 scores gives weights $a_i$ that sum to one. The original features serve as values. Their weighted sum $z$ is the image embedding.
3. **Decide.** A separate vector $w$ and scalar bias $b$ turn the embedding into a logit $L$. Return `Face` only when $L$ exceeds the file's cutoff.

$$
a_i = \frac{\exp(s_i)}{\sum_{j=1}^{64}\exp(s_j)}, \qquad
z = \sum_{i=1}^{64} a_i f_i, \qquad
L = w^T z + b
$$

Why is a 1×1 convolution enough? With a fixed learned query $u$ and a linear key projection $K$, the score $u^T K f_i$ equals $(K^T u)^T f_i$. Learning the combined vector $q$ directly removes the separate key projection. There are only 64 attention scores per image. The four-query variant learns four such vectors, normalizes each map independently and concatenates four embeddings before classification.

## Try it on CPU

The repository includes [nine packed models](models/) and two synthetic examples. No dataset, camera or GPU is needed. From the repository root on Linux with Python 3.12, run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

python packed.py models/base-q1-17.idm examples/portrait.jpg
# Face
python packed.py models/base-q1-17.idm examples/workbench.jpg
# None
```

Replace the last argument with a local photo, or try `models/subk-q1-17.idm` for the smallest model. The CLI resizes the entire frame to 64×64 grayscale, so start with a face that fills roughly a third of the image width.

The [portrait](examples/portrait.jpg) and [workbench](examples/workbench.jpg) were generated with GPT Image for this demo. They were excluded from training and benchmark results.

## Inspect a decision

![Two real model traces. The portrait scores 13.26 and the workbench scores −0.68 against a cutoff of 2.74. Each row shows the input, attention map, pooled features and decision.](examples/trace.svg)

Both inputs give their highest weight to **row 2, column 4** of the grid, counting from zero. The portrait puts 65.86% of its weight there. The workbench puts only 12.32% there. The heatmaps scale brightness separately for each image, while the green bars share a common scale. Regenerate the figure with `python -m examples.trace`.

Because the readout is linear with a bias and the weights sum to one, we can score every cell **before** pooling. The final logit is the weighted average of those local logits. The [ESP32 implementation](camera/src/decision.h) uses this identity to avoid constructing the embedding explicitly.

$$
w^T \left(\sum_i a_i f_i\right) + b = \sum_i a_i (w^T f_i + b)
$$

**How does the query learn without a label for each cell?** Call the local logit $e_i = w^T f_i + b$. The derivative of the image logit with respect to a cell's attention score is $\partial L / \partial s_i = a_i(e_i - L)$. On a positive example, the loss pushes up the scores of cells with above-average evidence. On a negative example, the direction reverses. Training needs only the image label for this gradient.

Run this from the repo root after the CPU setup. It keeps the trained features and classifier fixed, then replaces the learned weights with a uniform average.

```python
from pathlib import Path
import torch
from examples.trace import trace
from packed import unpack
from train import normalize

net, cutoff = unpack(Path("models/base-q1-17.idm").read_bytes())
with torch.inference_mode():
    for name in ("portrait", "workbench"):
        gray, weights, _, logit = trace(net, name)
        x = normalize(torch.from_numpy(gray)[None, None])
        cells = net.encoder(x).flatten(2)[0].T       # [64, 16]
        local = net.readout(cells).squeeze(-1)      # [64]
        torch.testing.assert_close(weights @ local, net(x)[0])
        peak = int(weights.argmax())
        print(name, divmod(peak, 8), f"{weights[peak]:.2%}",
              f"uniform={local.mean():.2f}", f"learned={logit:.2f}",
              "Face" if logit > cutoff else "None")
```

```text
portrait (2, 4) 65.86% uniform=-1.34 learned=13.26 Face
workbench (2, 4) 12.32% uniform=-2.61 learned=-0.68 None
```

At the stored cutoff of 2.7435, uniform pooling would miss the portrait. This intervention shows what the trained query does for these two images. To compare architectures fairly, we also trained each pooling method from scratch.

## Experiments

### Does attention earn its cost?

All four heads use the same encoder architecture and training recipe. Each run trains its own encoder end to end. The average and maximum baselines reduce **scalar local logits** across the grid. Taking the maximum of each feature channel separately would be a different model.

| Base model before packing | Parameters | MACs | Crop accuracy | ROC AUC | Crop recall | Crop false positives |
|---|---:|---:|---:|---:|---:|---:|
| Average | 6,553 | 590,848 | 85.88% | 0.9380 | 36.87% | 0.60% |
| Maximum | 6,553 | 590,848 | 85.40% | 0.9375 | 45.84% | 0.91% |
| One query | 6,569 | 591,888 | 86.68% | 0.9455 | 53.24% | 1.16% |
| Four queries | 6,665 | 598,080 | 86.60% | 0.9445 | 50.81% | 1.01% |

[Results for seeds 17, 29 and 43](results/base.csv) show that one query beat average pooling on crop accuracy in all three runs at an added cost of 1,040 MACs. Four queries gave no consistent advantage. The one-query model also triggered more false alarms. For a fixed false-alarm budget, compare the heads at matched false-positive rates before choosing one.

**Two thresholds answer different questions.** Accuracy uses a zero logit cutoff on balanced crops. For recall and false-positive rates, [evaluation](evaluate.py) chooses each model's 11th-highest score among 1,084 negative development crops. The strict `>` rule permits at most ten false positives on those crops. Export preserves that cutoff without recalibration. Unseen images can exceed the 1% target.

### How small is the whole file?

Each row reports mean performance across [three seeds after packing and reloading](results/packed.csv). The channel widths shrink from `8/8/16/16/16` to `4/4/6/6/4` in Nano. Reducing the fourth block to four channels in Subk saves another 196 bytes.

| Single-query model | Parameters | File size | Crop accuracy¹ | Crop recall² | Scene recall² | COCO false positives² |
|---|---:|---:|---:|---:|---:|---:|
| [Base](models/base-q1-17.idm) | 6,569 | 6,977 B | 86.65% | 52.88% | 11.05% | 4.61% |
| [Nano](models/nano-q1-17.idm) | 993 | 1,161 B | 81.46% | 28.43% | 7.65% | 3.63% |
| [Subk](models/subk-q1-17.idm) | 809 | 965 B | 81.10% | 23.23% | 6.70% | 3.09% |

¹ Accuracy uses a zero logit cutoff on 5,558 balanced face and background crops. Each pair comes from the same photo.

² The CLI uses a stricter cutoff chosen on development crops to keep false positives below 1% there. Recall counts positive frames classified as `Face`. The scene test contains 3,222 positive WIDER FACE images. The separate false-positive test contains 2,307 COCO images without person annotations. These labels are an imperfect proxy for an empty scene.

### What breaks on full images?

[Each training pair](prepare.py) contains a face crop and an equal-sized background crop from the same WIDER FACE photo. The positive target is roughly 12–36 pixels wide after resizing. The background crop avoids all annotated boxes. Pairing limits shortcuts based on image source, but it makes the training distribution quite different from a full camera frame.

In 2,281 of 3,222 full scenes, the largest face was **under eight pixels wide** at 64×64. In the [base Q1 runs before packing](results/base.csv), recall was 1.78% for that group and 68.75% for faces at least 24 pixels wide. With the packed model, lowering the cutoff to zero raised overall scene recall from 11.05% to 45.44%, but the COCO false-positive rate jumped from 4.61% to 37.00%.

A separate [resolution sweep](results/scale.csv) doubled input width and height while keeping the weights fixed. Recall improved for medium faces but fell for large ones. That sweep recalibrated on COCO negatives, so compare sizes within that experiment. The [next experiment proposed in the journal](JOURNAL.md) keeps compute fixed and changes the face sizes seen during training.

## ESP32-S3 inference test

**The physical ESP32-S3 ran the classifier in a median 29.75 ms per input.** We tested `base-q1-17` on an ESP32-S3-CAM N16R8 with an ESP32-CAM-MB V1541 USB base. The sensor failed to initialize with `0x105`, so this test used known pixels over USB. Live camera classification and streaming frame rate remain unverified.

The [test harness](camera/device_test.py) sends the first 32 held-out crops as 4,096 grayscale bytes each. The [firmware](camera/src/main.cpp) times `idm::predict` on the microcontroller, including pixel normalization, convolutions, attention and readout. The timer excludes USB transfer, camera capture, JPEG decoding and resizing. Python runs the same packed weights independently and checks the returned threshold, logit and label.

| Check | Measured result |
|---|---|
| ESP32-S3 vs. Python | 32/32 labels agreed, maximum absolute logit difference 0.0000036 |
| Predictions vs. annotations | 6/16 faces detected, 16/16 backgrounds rejected |
| Host C++ vs. Python | 5,558/5,558 labels agreed using [the same C++ implementation](camera/verify.py) |

The board and Python agreed on every prediction, including ten missed faces. Comparing those predictions with the annotations gives **22/32 correct** at the stored cutoff. This small sample checks implementation parity. Use the full benchmark above to evaluate the model.

### Reproduce the hardware check

Prepare the data as described [below](#reproduce-the-experiments), install the [camera firmware](camera/README.md) and stop the serial monitor. The host check requires g++. The board check uses 115200 baud and waits for the startup banner because opening this USB adapter resets the board.

```bash
python camera/verify.py
python camera/device_test.py --port /dev/ttyUSB0
```

Recorded output from the [on-device run](JOURNAL.md#2026-12-12--07--first-on-device-decisions)

```text
32 agreed, Face=6 None=26, max logit error 0.0000036, median 29.75 ms
```

### Flash and RAM

[Export](packed.py) folds batch normalization into the convolutions, then rounds each output channel's weights to signed INT8 using a separate scale. The base file contains **13 header bytes + 6,440 weight bytes + 66 FP32 scales + 65 FP32 biases = 6,977 bytes**. The header includes the cutoff.

The ESP32 expands the weights to FP32 once at startup. [Two alternating activation buffers](camera/src/decision.h) use 48 KiB. Including the expanded weights, biases and threshold brings static model storage in RAM to 75,176 bytes. This count excludes the stack, camera buffers and runtime. The board implementation is specialized for the base channel widths. Nano, Subk, the original ESP32-CAM and Raspberry Pi Zero W have no hardware timing here.

## Reproduce the experiments

[Training](train.py) uses 12 epochs of AdamW with a 0.003 starting learning rate, cosine decay, batches of 512 and binary cross-entropy on logits. Each batch gets random horizontal flips, brightness and contrast changes, and Gaussian noise. The checkpoint with the lowest development loss wins. The source JPEG hashes separate training, development and evaluation. The scene and crop tests share 2,779 validation photos.

Run `python -m unittest -v` to check the models, example predictions and serial protocols. The split-integrity test skips when no prepared data is present.

For the complete training and evaluation run, use a separate Python 3.12 environment with a CUDA-capable PyTorch 2.8.0 installation. The original run used an RTX 3080 and PyTorch 2.8.0+cu128. Allow about 3.2 GiB for the archives and arrays. The download script uses Bash, curl and sha256sum. Review the [dataset terms](#license-and-data) before downloading.

```bash
python -m pip install -r requirements.txt
./download.sh
python prepare.py
python -m unittest -v

python train.py
python evaluate.py base
python train.py --tag nano --heads avg q1 --channels 4 4 6 6 4
python evaluate.py nano
python train.py --tag subk --heads q1 --channels 4 4 6 4 4
python evaluate.py subk
python scale.py
python packed.py export
```

The [download script](download.sh) verifies five archives against [SHA-256 hashes](checksums.sha256). The preparation step builds 81,324 training crops, 2,168 development crops and the evaluation sets. Local data and checkpoints stay in `data/` and `runs/`. Reusing a tag replaces its files in [results](results/), and export regenerates the nine tracked model files. For a new experiment, use a fresh `--tag` and record the question, comparison and outcome in the journal.

## License and data

The [MIT license](LICENSE) covers the source code and documentation. The trained weights are provided as research artifacts. The code license does not grant rights to the training data or separately license the weights.

- [WIDER FACE](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/) provides the training images and face annotations. The [CUHK dataset card](https://huggingface.co/datasets/CUHK-CSE/wider_face) lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
- [COCO 2017](https://cocodataset.org/#download) supplies evaluation images and person annotations. See the [COCO terms of use](https://cocodataset.org/#termsofuse).

The repository contains no downloaded dataset images, annotations, camera recordings or board backups.
