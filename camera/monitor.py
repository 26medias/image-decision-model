"""Loopback-only, request-driven JPEG relay. All classification happens over UART."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import math
import re
import threading
import time

import serial


def connect(port, baud=115200):
    link = serial.Serial(None, baud, timeout=1.5, write_timeout=1, exclusive=True)
    link.port = port
    link.dtr = link.rts = False
    link.open()
    # Opening this CH340 resets the S3. Sending pixels during boot loses
    # the command byte. Already-running boards can skip the banner on timeout.
    if baud == 115200:
        try:
            link.read_until(b"IDM ready", 4096)
        except OSError:
            link.close()
            raise
    return link


def read_jpeg(link, size):
    if not 4 <= size <= 100000:
        raise ValueError("Unexpected frame size")
    image = link.read(size)
    if (
        len(image) != size
        or not image.startswith(b"\xff\xd8")
        or not image.endswith(b"\xff\xd9")
    ):
        raise ValueError("Incomplete JPEG")
    return image


def request(link, test=None):
    link.reset_input_buffer()
    link.write(b"c" if test is None else b"t" + test)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        line = link.read_until(b"\n", 180)
        if line.startswith(b"ERROR"):
            raise ValueError(line.decode(errors="replace").strip())
        if test is None:
            old = re.fullmatch(rb"<<JPEG ([0-9]+)>>", line.strip())
            if old:
                return {"source": "s3cam-test"}, read_jpeg(link, int(old[1]))
            if line.startswith((b"capture refused", b"capture FAILED")):
                raise ValueError("The original firmware could not capture a frame")
        if not line.startswith(b"IDM1 "):
            continue
        _, seq, size, logit, threshold, us, label = line.decode("ascii").split()
        size = int(size)
        if not (0 < size <= 100000 if test is None else size == 0):
            raise ValueError("Unexpected frame size")
        if label not in ("Face", "None") or not all(
            map(math.isfinite, [float(logit), float(threshold)])
        ):
            raise ValueError("Bad result")
        meta = dict(
            seq=int(seq),
            logit=float(logit),
            threshold=float(threshold),
            us=int(us),
            label=label,
        )
        return meta, b"" if test is not None else read_jpeg(link, size)
    raise TimeoutError("No camera reply on USB")


class Camera:
    def __init__(self, port):
        self.lock = threading.Lock()
        self.link = None
        self.port = port
        self.baud = 115200
        self.legacy_seq = 0

    def capture(self):
        with self.lock:
            try:
                if self.link is None:
                    self.link = connect(self.port, self.baud)
                meta, image = request(self.link)
                if meta.get("source") == "s3cam-test":
                    self.legacy_seq += 1
                    meta["seq"] = self.legacy_seq
                return meta, image
            except (OSError, ValueError) as exc:
                if isinstance(exc, TimeoutError):
                    self.baud = 921600 if self.baud == 115200 else 115200
                if self.link:
                    self.link.close()
                self.link = None
                raise


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if (
            self.headers.get("Host") not in {"127.0.0.1:8765", "localhost:8765"}
            or self.headers.get("Sec-Fetch-Site") == "cross-site"
        ):
            return self.send_error(403)
        if self.path == "/":
            return self.reply(
                200,
                "text/html; charset=utf-8",
                Path(__file__).with_name("index.html").read_bytes(),
            )
        if self.path == "/frame":
            try:
                meta, image = self.server.camera.capture()
            except (OSError, ValueError) as e:
                error = (
                    str(e)
                    if isinstance(e, (ValueError, TimeoutError))
                    else "Camera disconnected or serial port busy"
                )
                return self.reply(503, "text/plain", error.encode())
            return self.reply(200, "image/jpeg", image, meta)
        self.send_error(404)

    def reply(self, status, mime, data, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header("X-" + key, str(value))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyUSB0")
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    server.camera = Camera(parser.parse_args().port)
    print("http://127.0.0.1:8765/", flush=True)
    server.serve_forever()
