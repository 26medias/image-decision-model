# Image Decision Model experiment journal

Keep this log in chronological order. For each experiment, record the question, the change and control, commands, data, measurements, limitations and decision. Preserve failures and cite the raw results. Give follow-up runs new tags so earlier evidence stays available.

## 2026-12-12 · 00 · Benchmark and GPU check

**Question.** Can the local GPU run a reproducible comparison of tiny binary face-presence heads?

The RTX 3080 completed a synchronized PyTorch CUDA convolution, backward pass and SGD update. The machine reported about 6 GB free after the check. Training used PyTorch 2.8.0+cu128 on driver 580.196.07. The base sweep peaked at 444,435,456 bytes allocated by PyTorch. This measures training allocation on the workstation. Board RAM and latency are unknown.

Ran `./download.sh` to verify all five archives against [SHA-256 hashes](checksums.sha256). Ran `python prepare.py wider` and `python prepare.py coco`. The archives and arrays live under ignored `data/`.

| Split | Images | Source photos | Construction |
|---|---:|---:|---|
| Train | 81,324 | 10,345 | Up to four pairs per WIDER training photo |
| Dev | 2,168 | 1,084 | One pair per reserved WIDER training photo |
| Test | 5,558 | 2,779 | One pair per eligible WIDER validation photo |
| Scene | 3,222 | 3,222 | WIDER validation frames with a valid positive-width face |
| COCO | 2,307 | 2,307 | COCO 2017 validation frames without a person annotation |

Every pair has one crop with a fully contained face and an equal-sized crop from the same photo avoiding every annotated box. The target face spans approximately 12–36 pixels after resizing, with random position. Heavy occlusion and invalid flags exclude positive targets. These rules select easier faces and backgrounds. Missing annotations can introduce label noise. Uncropped frames are resized directly to a square, which can distort faces.

Source JPEG hashes are disjoint across training, development and evaluation. The crop and scene evaluations share 2,779 photos by design. No near-duplicate or identity separation was attempted. COCO negatives are a proxy and may contain unannotated faces. The two full-frame classes come from different datasets, so keep their rates separate.

**Shared training protocol.** Each configuration used seeds 17, 29 and 43, 12 epochs, batch 512, AdamW at 0.003 with cosine decay, binary cross entropy on logits, random flips, brightness, contrast and Gaussian noise. The lowest dev loss selected each checkpoint. Data order and augmentation generators reset per seed and head. CUDA kernels may vary slightly between runs.

**Metrics.** Accuracy uses a logit threshold of zero on balanced crops. For the stricter operating point, each model uses the 11th highest of 1,084 dev negative logits, with a strict greater-than decision. This permits at most ten dev false positives. Report actual held-out false-positive rates (FPR). Unless specified, recall and FPR below use the stricter threshold. Percentages are means over three independent training seeds on the same images. These are exploratory comparisons, with no untouched final benchmark after follow-up choices.

## 2026-12-12 · 01 · Does a learned query help?

**Hypothesis.** A learned spatial weighting can preserve sparse facial evidence that average pooling dilutes. Compare it with a maximum over local scores and four learned queries on the same encoder.

Ran `python train.py` and `python evaluate.py base`. Each model uses five 3×3 convolution blocks with channels 8, 8, 16, 16, 16 and strides 2, 2, 2, 1, 1. The last feature grid is 8×8. A 1×1 projection produces one spatial score map per query. Spatial softmax weights the shared value vectors, then a linear readout scores the concatenated sums. This simplifies fixed-query cross-attention by folding each query into its scoring weights. There is no iterative latent stage.

| Head | Parameters | MACs | Accuracy | ROC AUC | Crop recall | Crop FPR | Scene recall | COCO FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Average | 6,553 | 590,848 | 85.88% | .9380 | 36.87% | 0.60% | 7.86% | 3.21% |
| Maximum | 6,553 | 590,848 | 85.40% | .9375 | 45.84% | 0.91% | 9.12% | 3.42% |
| One query | 6,569 | 591,888 | 86.68% | .9455 | 53.24% | 1.16% | 11.19% | 4.71% |
| Four queries | 6,665 | 598,080 | 86.60% | .9445 | 50.81% | 1.01% | 10.46% | 4.07% |

[Per-seed results](results/base.csv). MAC estimates count convolutions, linear layers and weighted sums. They exclude softmax, pooling, normalization, memory movement and preprocessing.

**Decision.** Keep one query for compression tests. It led average pooling in crop accuracy for all three seeds. Four queries gave no clear improvement. The one-query model also had higher false-positive rates, so the recall gap alone cannot establish superiority. Full scenes were a failure. Recall was 1.78% when the largest face was under eight pixels, versus 68.75% at 24 pixels or wider. Test input scale separately.

## 2026-12-12 · 02 · Can we stay below 1,000 parameters?

Ran `python train.py --tag nano --heads avg q1 --channels 4 4 6 6 4` and `python evaluate.py nano`. All other training settings matched experiment 01.

| Head | Parameters | MACs | Accuracy | Crop recall | Crop FPR | Scene recall | COCO FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Average | 989 | 122,368 | 80.36% | 19.10% | 0.82% | 6.20% | 3.31% |
| One query | 993 | 122,628 | 81.44% | 28.72% | 0.72% | 7.78% | 3.63% |

[Per-seed results](results/nano.csv). The smaller query head retained an advantage over averaging. Against the base query model, cutting MACs by about 79% cost 5.24 percentage points of crop accuracy. Measure serialized size with all metadata next.

## 2026-12-12 · 03 · Is input resolution the bottleneck?

Ran `python scale.py`. Read the original JPEGs again at three sizes with the same base weights. Verified the 64×64 frames matched the prior arrays exactly. For this separate diagnostic, recalibrate each model and size on 1,100 COCO negatives shuffled with seed 17, then check the remaining 1,207. This changes the threshold protocol from experiment 01. The face-width groups are fixed by width at 64×64, so each column tracks the same images across rows.

| One query | Overall recall | Under 8 px (2,281) | 8 to under 16 px (624) | 16 px or more (317) | COCO FPR |
|---|---:|---:|---:|---:|---:|
| 64×64 | 5.99% | 0.22% | 7.00% | 45.53% | 1.05% |
| 96×96 | 8.15% | 0.54% | 19.28% | 41.01% | 0.80% |
| 128×128 | 10.37% | 2.37% | 32.53% | 24.29% | 1.27% |

[All heads and sizes](results/scale.csv). Higher resolution recovered medium faces while losing larger ones. The smallest group remained difficult. The evidence is consistent with a mismatch between training and deployment face sizes. It cannot isolate the effects of distortion, context or face pose. Doubling resolution also roughly quadruples convolution work.

## 2026-12-12 · 04 · Can a complete weight file fit below 1 KB?

Folded batch normalization into each convolution and rounded each output channel to signed INT8 with a separate FP32 scale. Biases and threshold remain FP32. The 993-parameter model needed 1,161 bytes. To get below 1,000 bytes, reduced the fourth layer from six channels to four. Ran `python train.py --tag subk --heads q1 --channels 4 4 6 4 4`, `python evaluate.py subk`, then `python packed.py export`. Reloaded each binary and reused its original dev threshold.

| Model | File bytes | Float crop accuracy | Packed crop accuracy | Packed crop recall | Packed crop FPR | Scene recall | COCO FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 6,977 | 86.68% | 86.65% | 52.88% | 1.14% | 11.05% | 4.61% |
| Nano | 1,161 | 81.44% | 81.46% | 28.43% | 0.73% | 7.65% | 3.63% |
| Subk | 965 | 81.09% | 81.10% | 23.23% | 0.62% | 6.70% | 3.09% |

[Subk float results](results/subk.csv) and [reloaded binaries](results/packed.csv). Subk has 809 trainable parameters and 111,108 estimated MACs. At the default zero threshold the packed base model caught 45.44% of scenes and fired on 37.00% of COCO negatives. Lowering the threshold alone is insufficient.

**Verification.** The CPU image classifier agreed with batched predictions on the first 32 held-out crops for each of nine packed files. The first positive crop was missed by the base seed 17 model. File size excludes code, activation buffers and runtime. The Python reader expands weights to float. No integer runtime or physical board has been benchmarked.

**Next experiment.** Hold the base one-query architecture and compute fixed. Compare current training with a wider face-size distribution and scene-like context, using same-source backgrounds. Track recall by size and false alarms on new matched camera scenes. Establish the minimum useful face width for the intended camera before shrinking further.

## 2026-12-12 · 05 · ESP32-S3 camera bring-up

**Question.** Can the same packed base-q1-17 model classify the JPEG shown in a browser while running on the connected camera board?

The board responded as an ESP32-S3 revision 0.2 with 8 MB embedded PSRAM and 16 MB flash through a CH340 USB base. Camera pin assignments came from the earlier serial capture project. Built a standalone C++ reader and inference implementation with static buffers. The embedded model remains INT8 in flash and runs in FP32.

**Host controls.** `python camera/verify.py` compared all 5,558 held-out crops. Maximum absolute logit error was 0.00000954, with zero label changes. `pio run -d camera` reported 105,392 bytes of static RAM and 346,237 bytes of program space. That includes the firmware and excludes runtime allocations such as camera frame buffers.

A temporary serial emulator supplied synthetic numbered test frames to the loopback relay. Chrome displayed both labels, froze and resumed the frame counter, cleared stale results on disconnect, and recovered. No horizontal overflow at 320, 390, 768, 1024 or 1440 pixels. This is a software test.

**Connection issue.** Default esptool reset attempts often received no bytes. A custom DTR/RTS sequence and explicit serial sync reached the bootloader. A full 16 MB flash read at 921600 baud failed during packet transfer. No write was attempted during that failed read.

The second transfer stopped at 460800 baud. A 115200 baud attempt with 16 KiB application chunks failed in the first chunk. The esptool stub still uses a 4 KiB packet internally. Each failure left the CH340 connection unresponsive to serial reset. Reconnecting the USB cable restored communication. The camera firmware and relay now also use 115200 baud. JPEG transport will limit the preview frame rate.

**Outcome.** The direct boot ROM path uses 64-byte reads. On the final connection the listener received no synchronization reply, so this path never reached a flash read. No backup completed and no flash write was issued. The board's existing firmware is unchanged. The browser page on port 8765 returned HTTP 200, and the real frame endpoint returned HTTP 503 while waiting for firmware. There is no verified live video, on-board inference timing or board prediction yet.

The [installer](camera/install.py) checks for a compatible factory partition before writing. Host checks accepted the expected layout and rejected OTA, oversized firmware, a missing app header and a wrong partition address. The flash procedure remains unverified on hardware. Local serial logs are under `runs/`, including `board5.log`, `install4.log`, `install7.log` and `manual.log`. Next test with an independent USB-to-UART adapter or native USB port if available, then run the device parity test before assessing live scenes.

### Follow-up after the manual BOOT and RESET sequence

Paused the monitor to release the serial port and tried a direct boot ROM sync on USB device 041. About 20 seconds of sync requests with no reset produced no reply. The next attempt used the DTR/RTS sequence that had synchronized previously. All six boot reads returned zero bytes. Independent control-line readback matched all requested states, and the USB request count changed during writes, but the UART supplied zero bytes on reset and three further sync probes. That confirms host-side activity only. The failure is still before flash access. No backup or write occurred. See local logs `runs/rom-retry.log` and `runs/reconnect.log`.

### 2026-12-12 · Earlier streaming projects

Checked whether an existing local webpage could recover the stream without flashing. The local `Electronics/s3cam-test` source responds to a serial capture request at 921600 baud. Its original grab script saw no header or bytes. The Arduino CameraWebServer sketches expose HTTP streams but select ESP-EYE and AI-Thinker pin maps. The car console documents a V380 camera bridge on port 8090. None establishes which firmware is currently running on this S3.

Added USB JPEG compatibility to the monitor. Two tests failed before the parser and timeout fallback were added. All four monitor tests passed afterward. An isolated browser test with simulated responses verified that switching from classification to video-only clears the previous decision, and that pause, resume and reconnect work. Physical requests at both 115200 and 921600 baud still timed out. No camera frame or prediction was obtained, and flash was untouched.

### 2026-12-12 · USB reconnect with the monitor stopped

**Question.** Was the web monitor sending capture requests before the bootloader could synchronize?

After the manual reset on device 042, the monitor was stopped. The direct ROM reader and a second test setting both control lines together received zero bytes. Linux recorded a new CH340 on the same port as device 043 at 02:15:30 local time. The monitor was already stopped when this device appeared. An installer waiting for the new serial device opened it first. Six boot reads and 15 further serial probes produced no bytes. An independent esptool attempt with `--no-stub` also failed before reading the partition table. A normal reset produced zero boot bytes and capture requests timed out at both 115200 and 921600 baud. The device had the ModemManager ignore flag set.

**Result.** Monitor activity cannot explain this failure on its own. No backup, flash write, frame or inference result. Local logs are `runs/replug42.log`, `runs/line42.log` and `runs/clean-replug.log`. Left the relay stopped to keep the serial port free. Before another reset retry, identify the exact camera carrier and any direct USB connector from the board markings.

## 2026-12-12 · 06 · CPU examples for a fresh checkout

**Question.** Can a reader reproduce both labels without fetching the training data? The baseline test suite exited 1 in a clean clone because the split check expected `data/train.npz`. The check now skips when all five prepared splits are absent. A partial set still fails.

Used GPT Image (`gpt-image-2.6-sunburst`) to generate a [workshop portrait](examples/portrait.jpg) and an [empty workbench](examples/workbench.jpg). All nine existing packed models returned `Face` and `None`, respectively. For `base-q1-17`, the logits were 13.2570 and −0.6796 at a stored cutoff of 2.7435. The [figure](examples/trace.svg) shows this model's actual inputs, spatial weights and pooled features. Run `python -m examples.trace` to regenerate it. The weight maps scale brightness relative to their individual maxima. The feature bars use one shared maximum.

In a Python 3.12 environment with PyTorch 2.8.0+cpu, `python -m unittest -v` exited 0 with nine passes and the expected skip on a clean checkout. All ten tests passed with the prepared data. The two synthetic examples check the software path only. They do not change the benchmark or establish camera performance.

## 2026-12-12 · 07 · First on-device decisions

**Question.** Does the ESP32-S3 run the same classifier as the Python reference?

The ESP32-S3-CAM on an ESP32-CAM-MB V1541 responded after a manual reset. The ROM confirmed 16 MB flash. The partition table contained a 1 MiB factory app at 0x10000. Stopped the backup before the application and discarded the three partial blocks. After validating the layout, wrote just the 346,608-byte application using the ROM at 115200 baud with compression. The transfer took 20.7 s and both digest checks passed. The bootloader, partition table and data partitions were left in place. This run used a local esptool script, so the backup workflow in `camera/install.py` still needs hardware validation.

Opening the serial port reset this board. The first parity run sent data before startup finished and failed with a camera initialization error. Waiting for the firmware banner fixed the timing issue. The monitor now waits for `IDM ready` at 115200 baud, with a timeout for already running firmware.

**Result.** Ran `python camera/device_test.py` with base-q1-17. All 32 held-out grayscale inputs sent over USB matched Python (6 Face, 26 None). Maximum absolute logit error was 0.0000036. Median inference took 29.75 ms on the ESP32-S3, excluding image preprocessing and serial transfers. This measures implementation agreement, not classification accuracy. The sensor probe initially failed with 0x105 on three consecutive boots.

**Label check.** Replayed the first 32 images in `data/test.npz` on the host with the same packed file and stored threshold. Comparing the predictions that matched the board to the corresponding labels gave 6 true positives, 10 false negatives, 16 true negatives and zero false positives. This was a follow-up analysis of the same inputs. No additional board run was needed.

### Camera control and earlier JPEG path

Neither the camera driver nor an independent address scan received a sensor response on GPIO4/5. Tested XCLK on GPIO15 at 20, 10 and 16 MHz, then used a separate software probe with both orders of the control lines. The bus was idle high on both lines. These tests cannot distinguish a different board mapping, power or connector problems, or a sensor fault.

The earlier serial sketch configured VGA JPEG at quality 12 after an 800 ms wait. On a `c` command it discarded three frames, then returned the fourth over 921600 baud UART. The saved build used two OTA slots, while the hardware had a single factory app. There is no confirmed capture from that sketch. Two older HTTP examples used ESP-EYE and AI-Thinker configurations.

The final verified write was a diagnostic build with base-q1-17 and an extra startup probe. Its boot log reported `camera=0` and `sensor=0`. The 32-input parity result above is from the first, unmodified model build. The serial link subsequently stopped responding before the VGA comparison could be written. No automatic writer is running. The repository source retains the QVGA configuration. Local evidence is in `runs/app-update.log`, `runs/parity-direct.log`, `runs/probe3.log` and `runs/probe4.log`. The untested comparison is in `runs/legacy-init.cpp`.
