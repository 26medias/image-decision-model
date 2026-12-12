"""Rebuild the README figure with python -m examples.trace from the project root."""

import base64
from pathlib import Path

import cv2
import torch

from packed import unpack
from train import normalize


@torch.no_grad()
def trace(net, name):
    image = cv2.imread(f"examples/{name}.jpg", cv2.IMREAD_GRAYSCALE)
    gray = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    x = normalize(torch.from_numpy(gray)[None, None])
    grid = net.encoder(x)
    weights = net.scores(grid).flatten().softmax(0)
    vector = grid.flatten(2)[0] @ weights
    logit = net(x).item()
    torch.testing.assert_close(net.readout(vector), torch.tensor([logit]))
    return gray, weights, vector, logit


def main():
    net, threshold = unpack(Path("models/base-q1-17.idm").read_bytes())
    rows = [trace(net, name) for name in ("portrait", "workbench")]
    peak = max(vector.max().item() for _, _, vector, _ in rows)
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 960 398">
<title>How the base single-query model scores two examples</title>
<rect width="960" height="398" rx="16" fill="#10212b"/>
<g fill="#f1f7f6" text-anchor="middle" font-family="DejaVu Sans, sans-serif">
<path d="M28 228H932" stroke="#334751"/>"""
    ]
    for x, title, subtitle in [
        (114, "Input", "64 × 64 grayscale"),
        (347, "Spatial weights", "8 × 8 locations"),
        (590, "Pooled features", "16 channels"),
        (835, "Decision", f"Logit > {threshold:.2f}"),
    ]:
        svg.append(
            f'<text x="{x}" y="33" font-size="19" font-weight="bold">{title}</text>'
        )
        svg.append(
            f'<text x="{x}" y="56" font-size="15" fill="#adc0c9">{subtitle}</text>'
        )
    for y, (gray, weights, vector, logit) in zip((83, 251), rows):
        png = base64.b64encode(cv2.imencode(".png", gray)[1]).decode()
        svg.append(
            f'<image x="50" y="{y}" width="128" height="128" style="image-rendering:pixelated" xlink:href="data:image/png;base64,{png}"/>'
        )
        for x in (211, 440, 709):
            svg.append(
                f'<path d="M{x} {y + 64}h30m-8 -8l8 8 -8 8" stroke="#8aa5b1" stroke-width="2" fill="none"/>'
            )
        for i, w in enumerate(weights.tolist()):
            opacity = 0.09 + 0.91 * (w / weights.max().item()) ** 0.5
            svg.append(
                f'<rect x="{284 + 16 * (i % 8)}" y="{y + 1 + 16 * (i // 8)}" width="14" height="14" rx="2" fill="#ffd07d" opacity="{opacity:.3f}"/>'
            )
        for i, v in enumerate(vector.tolist()):
            height = 118 * v / peak
            svg.append(
                f'<rect x="{504 + 11 * i}" y="{y + 123 - height:.2f}" width="8" height="{height:.2f}" fill="#86dec4"/>'
            )
        svg.append(f'<path d="M502 {y + 124}h176" stroke="#7f9ba6"/>')
        label, color = ("Face", "#86dec4") if logit > threshold else ("None", "#edf4f8")
        svg.append(
            f'<text x="835" y="{y + 60}" font-size="32" fill="{color}" font-weight="bold">{label}</text>'
        )
        svg.append(
            f'<text x="835" y="{y + 91}" font-size="18" fill="#c4d3d9">Logit {logit:.2f}</text>'
        )
    svg.append("</g></svg>")
    Path("examples/trace.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    main()
