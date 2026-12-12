import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import Decision


def load(part, device):
    with np.load(f"data/{part}.npz") as data:
        return (
            torch.as_tensor(data["images"], device=device).unsqueeze(1),
            torch.as_tensor(data["labels"], device=device, dtype=torch.float),
        )


def normalize(x):
    return x.float() / 127.5 - 1


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(normalize(batch)) for batch in x.split(512)])


def train(args, data, head, seed):
    (images, labels), (dev, targets) = data
    torch.manual_seed(seed)
    device = images.device
    model = Decision(head, args.channels).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, fused=device.type == "cuda"
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    generator = torch.Generator(device=device).manual_seed(seed)
    best = float("inf")
    name = f"{args.tag}-{head}-{seed}"
    print(name, sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        order = torch.randperm(len(images), device=device, generator=generator)
        for idx in order.split(args.batch):
            x = normalize(images[idx])

            def rand():
                return torch.rand(
                    (len(idx), 1, 1, 1), generator=generator, device=device
                )

            x = torch.where(rand() < 0.5, x.flip(-1), x)
            x = x * (0.7 + 0.6 * rand()) + 0.4 * rand() - 0.2
            x = (
                x
                + torch.randn(x.shape, device=device, generator=generator)
                * 0.08
                * rand()
            ).clamp(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x), labels[idx])
            loss.backward()
            optimizer.step()
        schedule.step()
        pred = predict(model, dev)
        bce = F.binary_cross_entropy_with_logits(pred, targets).item()
        acc = ((pred > 0) == targets).float().mean().item()
        history.append(dict(epoch=epoch, dev_bce=bce, dev_acc=acc))
        if bce < best:
            best = bce
            torch.save(
                dict(
                    head=head,
                    seed=seed,
                    channels=args.channels,
                    epoch=epoch,
                    state=model.state_dict(),
                ),
                f"runs/{name}.pt",
            )
        print(
            f"{name} {epoch:2} dev BCE {bce:.4f} acc {acc:.3%} {time.monotonic() - start:.2f}s",
            flush=True,
        )
    Path(f"results/{name}.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--heads", nargs="+", default=["avg", "max", "q1", "q4"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--channels", type=int, nargs="+", default=[8, 8, 16, 16, 16])
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--tag", default="base")
    args = parser.parse_args()
    for folder in ("runs", "results"):
        Path(folder).mkdir(exist_ok=True)
    print(vars(args), torch.__version__, flush=True)
    if args.device == "cuda":
        print(torch.cuda.get_device_name(), flush=True)
        torch.backends.cudnn.allow_tf32 = True
    data = [load(part, args.device) for part in ("train", "dev")]
    for seed in args.seeds:
        for head in args.heads:
            train(args, data, head, seed)
    if args.device == "cuda":
        print("peak CUDA allocated bytes", torch.cuda.max_memory_allocated())
