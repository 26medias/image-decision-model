# ESP32-S3 camera monitor

**Hardware status.** The ESP32-S3-CAM N16R8 on an ESP32-CAM-MB V1541 matched Python on all 32 test inputs sent over USB. Median model execution time was 29.75 ms. Camera initialization initially returned 0x105 (sensor not found).

The firmware is designed to capture a 320×240 JPEG, decode it, area-average it to 64×64 grayscale and evaluate [base-q1-17](base.idm). The response format pairs the original JPEG with the board’s decision, logit, threshold and inference time. The Python relay serves only the loopback interface and needs no ML dependencies. The browser displays a sigmoid score, which is not a calibrated probability. Inference timing excludes image preparation and serial transmission.

## Run

Once the board has the firmware, start the monitor from the repository root.

```sh
python -m pip install pyserial==3.5
python camera/monitor.py --port /dev/ttyUSB0
```

Open [the monitor](http://127.0.0.1:8765/). Pause freezes the last displayed image and decision. Hiding the tab suspends requests. When the connection fails the monitor clears both. The relay does not save camera frames. Stop the foreground relay with Ctrl+C before using the port for another task.

## Build and test

This build targets the ESP32-S3 N16R8 with the [camera pin assignments in setupCamera](src/main.cpp). The original ESP32-CAM needs different settings and pin assignments. Build using PlatformIO Core 6.1.19. The validation commands also need the project Python dependencies and prepared test crops.

```sh
pio run -d camera
python camera/verify.py
python camera/device_test.py --port /dev/ttyUSB0
```

The host check compiles the same C++ implementation with g++ and compares logits to the Python model across all test crops. The hardware check sends 32 known inputs and compares board replies against reference logits and labels. It requires the firmware already running. A matching answer verifies implementation parity. Camera accuracy requires labeled scenes.

## Serial protocol

Use 115200 baud, 8N1. Send byte `c` for a capture or `t` immediately followed by 4,096 grayscale bytes for inference on known data. The board responds with one ASCII line and then exactly the advertised JPEG byte count, zero for test inputs.

```text
IDM1 <sequence> <bytes> <logit> <threshold> <inference_microseconds> <Face|None>
```

The binary weights occupy 6,977 bytes in flash. The firmware expands them to floating point once, then uses float32 math and two static convolution buffers. It uses PSRAM for camera frames and the decoded image. The threshold is the stricter one selected in the original experiment. A face that occupies a small fraction of the frame may be missed.

## Installation on the 16 MB factory-layout board

From the repository root, install `esptool==5.3.1` and build the firmware above. Stop any serial monitor first. The helper uses the ESP32-S3 boot ROM directly at 115200 baud. Run `python camera/install.py` for a backup-only attempt. Hold BOOT, tap RESET, and release BOOT when prompted.

The optional `python camera/install.py --write` command will **replace the factory application**. It verifies a local backup of the first 512 KiB against the device, checks for a factory app at 0x10000 and limits the replacement to the backed-up region. The backup includes device data and stays in the ignored `runs/board-*/` folder. If verification fails, inspect the connection and backup before retrying. Other partition layouts are unsupported.

The installer is experimental. See [the journal](../JOURNAL.md) for the serial issues encountered during bring-up.

## Earlier camera firmware

The monitor can also display the USB JPEGs from earlier firmware that responds to `c` with a `<<JPEG n>>` line followed by `n` JPEG bytes. After a timeout, the next request switches between 115200 and 921600 baud. A successful connection keeps its baud rate. The earlier firmware sends a length-prefixed JPEG without a classifier result. In that mode the page displays **Original firmware · Video only** and clears all model fields. The frame number then counts frames received by the relay.

The Arduino Wi-Fi CameraWebServer sketch uses a separate HTTP interface. It does not use either USB frame protocol.
