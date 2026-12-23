"""Train one method with one seed. Every method gets the same network, data, steps and optimiser.

python scripts/train.py --method flow --seed 0
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsfm.data import load_fashion_mnist  # noqa: E402
from fsfm.methods import METHODS  # noqa: E402
from fsfm.unet import UNet  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", choices=list(METHODS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (do not use on GTX 16xx cards)")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    x, _ = load_fashion_mnist(args.data, train=True, device=dev)
    method, net = METHODS[args.method](), UNet().to(dev)
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 1 - max(0, s - warm) / (args.steps - warm))
    )

    scaler = torch.amp.GradScaler(dev, enabled=args.amp)
    t0, losses, running = time.time(), [], 0.0
    for step in range(1, args.steps + 1):
        batch = x[torch.randint(len(x), (args.batch,), device=dev)]
        with torch.autocast(dev, torch.float16, enabled=args.amp):
            loss = method.loss(net, batch)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            decay = min(args.ema, (1 + step) / (10 + step))
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 1 - decay)
        running += loss.detach()
        if step % 500 == 0:
            losses.append(float(running) / 500)
            running = 0.0
            print(f"{args.method} s{args.seed} step {step} loss {losses[-1]:.4f} {time.time() - t0:.0f}s", flush=True)

    out = ROOT / "results" / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(ema.state_dict(), out / f"{args.method}_s{args.seed}.pt")
    (out / f"{args.method}_s{args.seed}.json").write_text(
        json.dumps(
            dict(
                method=args.method,
                seed=args.seed,
                steps=args.steps,
                batch=args.batch,
                lr=args.lr,
                params=sum(p.numel() for p in net.parameters()),
                seconds=time.time() - t0,
                loss=losses,
            ),
            indent=1,
        )
    )
