# Image Decision Model

**How small can a model get and still tell whether a frame contains a face?** This project trains tiny classifiers that return one answer for the whole image, `Face` or `None`. They don't identify people, count faces, or draw boxes.

The smallest model fits in **965 bytes** and scored **81.10% accuracy** on balanced crops. The main challenge is distance. At the threshold used by the demo, the larger base model detected faces in only **11.05% of uncropped WIDER FACE scenes**. In 71% of those scenes the largest annotated face was under eight pixels wide after resizing.

![The base model turns two 64 by 64 images into spatial weights, 16 features and a binary decision. The portrait scores 13.26 and the workbench scores −0.68 against a cutoff of 2.74.](examples/trace.svg)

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

## How the decision works

The [encoder](model.py) applies five 3×3 convolutions. The base model produces an 8×8 grid with 16 features at each location. A learned query scores those 64 locations. Softmax turns the scores into weights, and a weighted sum combines the grid into one 16-value vector. A linear layer produces a score called a logit. The model returns `Face` when that score exceeds the threshold stored in its file.

The figure shows the actual intermediate values for `base-q1-17`. Brighter squares indicate larger weights within each image. The green bars share a scale across rows. Rebuild it with `python -m examples.trace`.

In the [comparison of four pooling methods](results/base.csv), one query averaged 86.68% crop accuracy before packing, compared with 85.88% for average pooling, 85.40% for maximum pooling and 86.60% for four queries. The single query adds 16 trainable parameters over average pooling.

## Results

Each row averages three training seeds using the same held-out images. File sizes include INT8 weights, floating-point scales and biases, the header and the decision threshold. Both reference implementations expand the weights to FP32. Runtime memory also includes feature buffers and, on a camera, frame storage.

| Single-query model | Parameters | File size | Crop accuracy¹ | Crop recall² | Scene recall² | COCO false positives² |
|---|---:|---:|---:|---:|---:|---:|
| [Base](models/base-q1-17.idm) | 6,569 | 6,977 B | 86.65% | 52.88% | 11.05% | 4.61% |
| [Nano](models/nano-q1-17.idm) | 993 | 1,161 B | 81.46% | 28.43% | 7.65% | 3.63% |
| [Subk](models/subk-q1-17.idm) | 809 | 965 B | 81.10% | 23.23% | 6.70% | 3.09% |

¹ Accuracy uses a zero logit cutoff on 5,558 balanced face and background crops. Each pair comes from the same photo.

² The CLI uses a stricter cutoff chosen on development crops to keep false positives below 1% there. Recall counts positive frames classified as `Face`. The scene test contains 3,222 full WIDER FACE images. The separate false-positive test contains 2,307 COCO images without person annotations. These labels are an imperfect proxy for an empty scene.

The threshold matters. With a zero cutoff the packed base model detected 45.44% of positive scenes but also triggered on 37.00% of COCO negatives. The [per-seed results](results/packed.csv) include both settings. The [experiment journal](JOURNAL.md) covers split construction, the resolution experiment and open questions.

## Reproduce the experiments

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

## Embedded deployment

The [ESP32-S3 camera prototype](camera/README.md) builds for an N16R8 board. Its C++ classifier matched the Python decisions on all 5,558 held-out crops **on the host**. Serial communication blocked installation. Live video, inference latency and memory use on the board remain unverified. The original ESP32-CAM and Raspberry Pi Zero W are future targets.

## License and data

The [MIT license](LICENSE) covers the source code and documentation. The trained weights are provided as research artifacts. The code license does not grant rights to the training data or separately license the weights.

- [WIDER FACE](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/) provides the training images and face annotations. The [CUHK dataset card](https://huggingface.co/datasets/CUHK-CSE/wider_face) lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
- [COCO 2017](https://cocodataset.org/#download) supplies evaluation images and person annotations. See the [COCO terms of use](https://cocodataset.org/#termsofuse).

The repository contains no downloaded dataset images, annotations, camera recordings or board backups.
