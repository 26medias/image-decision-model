"""Back up and verify the first 512 KiB of an ESP32-S3 factory layout before a demo update."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import struct
import time

import esptool
from esptool.targets.esp32s3 import ESP32S3ROM
import serial

ROOT = Path(__file__).resolve().parents[1]
OFFSET = 0x10000
LIMIT = 512 * 1024


def check_layout(data, app):
    if len(data) != LIMIT or data[OFFSET] != 0xE9 or not app.startswith(b"\xe9"):
        raise ValueError("Missing application header or incomplete backup")
    if not 0 < len(app) <= LIMIT - OFFSET:
        raise ValueError("Application exceeds the backed up region")
    factory = False
    for i in range(0x8000, 0x8C00, 32):
        magic, typ, sub, addr, size = struct.unpack_from("<HBBII", data, i)
        if magic != 0x50AA:
            break
        if typ == 1 and sub == 0:
            raise ValueError("OTA layout requires a different installation procedure")
        if typ == sub == 0 and addr == OFFSET and size >= len(app):
            factory = True
    if not factory:
        raise ValueError("Expected a factory app at 0x10000")


def backup_flash(rom, folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "original-first-512k.bin"
    if not path.exists():
        data = bytearray()
        for addr in range(0, LIMIT, 16384):
            part = folder / f"orig-{addr:05x}.part"
            if not part.exists():
                raw = rom.read_flash_slow(addr, 16384, None)
                if len(raw) != 16384:
                    raise ValueError("Short read")
                part.write_bytes(raw)
            data.extend(part.read_bytes())
            print(f"Backed up {len(data) // 1024} KiB", flush=True)
        if len(data) != LIMIT:
            raise ValueError("Incomplete backup")
        path.write_bytes(data)
    print(path, sha256(path.read_bytes()).hexdigest())
    esptool.verify_flash(rom, [(0, str(path))])
    return path.read_bytes()


def wait_for_rom(link, rom):
    print("Hold BOOT, tap RESET, then release BOOT.", flush=True)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        link.write(bytes.fromhex("c0000824000000000007071220") + b"\x55" * 32 + b"\xc0")
        link.flush()
        if b"\xc0\x01\x08" in link.read(240):
            rom.flush_input()
            if rom.read_reg(0x40001000) != 9:
                raise ValueError("Unexpected device")
            return
    raise TimeoutError("No bootloader reply")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Replace the factory application after backup and verification",
    )
    args = parser.parse_args()
    os.umask(0o077)
    app = (ROOT / "camera/.pio/build/s3cam/firmware.bin").read_bytes()
    link = serial.Serial(None, 115200, timeout=0.35, exclusive=True)
    link.dtr = link.rts = False
    link.port = args.port
    with link:
        rom = ESP32S3ROM(link)
        wait_for_rom(link, rom)
        rom._post_connect()
        print(rom.get_chip_description(), rom.get_chip_features())
        esptool.attach_flash(rom)
        if esptool.detect_flash_size(rom) != "16MB":
            raise ValueError("Expected 16 MB flash")
        data = backup_flash(
            rom, ROOT / "runs" / ("board-" + bytes(rom.read_mac()).hex())
        )
        check_layout(data, app)
        if args.write:
            items = [(OFFSET, app)]
            esptool.write_flash(rom, items)
            esptool.verify_flash(rom, items)
            print("Installed and verified")
        rom.hard_reset()


if __name__ == "__main__":
    main()
