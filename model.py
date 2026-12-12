"""A shared spatial encoder and interchangeable binary decision heads."""

import torch
from torch import nn


class Decision(nn.Module):
    def __init__(self, head, channels=(8, 8, 16, 16, 16)):
        super().__init__()
        self.head = head
        layers = []
        inp = 1
        for i, out in enumerate(channels):
            layers.extend(
                [
                    nn.Conv2d(
                        inp, out, 3, stride=2 if i < 3 else 1, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(out),
                    nn.ReLU(),
                ]
            )
            inp = out
        self.encoder = nn.Sequential(*layers)
        q = {"avg": 0, "max": 0, "q1": 1, "q4": 4}[head]
        # Fixed queries folded into the key projection. Values are the encoder features.
        self.scores = nn.Conv2d(inp, q, 1, bias=False) if q else None
        self.readout = nn.Linear(inp * max(q, 1), 1)

    def forward(self, x):
        features = self.encoder(x)
        if self.scores is None:
            evidence = self.readout(features.permute(0, 2, 3, 1)).flatten(1)
            return evidence.mean(1) if self.head == "avg" else evidence.amax(1)
        weights = self.scores(features).flatten(2).softmax(dim=-1)
        latents = torch.bmm(weights, features.flatten(2).transpose(1, 2))
        return self.readout(latents.flatten(1)).squeeze(1)
