"""Score every checkpoint at every sampling budget. Writes results/evaluation.json and sample grids.

python scripts/evaluate.py --samples 5000
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsfm.data import load_fashion_mnist  # noqa: E402
from fsfm.methods import METHODS  # noqa: E402
from fsfm.metrics import frechet_distance, precision_recall, train_feature_net  # noqa: E402
from fsfm.unet import UNet  # noqa: E402

NFE = (1, 2, 4, 8, 16, 32, 64)


def generate(method, net, noise, nfe, solver, batch=500):
    return torch.cat([method.sample(net, b, nfe, solver).clamp(-1, 1) for b in noise.split(batch)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=int, default=5000)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast while sampling")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    x, y = load_fashion_mnist(args.data, True, dev)
    xt, yt = load_fashion_mnist(args.data, False, dev)
    feat = train_feature_net(x, y)
    with torch.no_grad():
        acc = float((torch.cat([feat(b) for b in xt.split(1000)]).argmax(1) == yt).float().mean())
    real = feat.features(xt)
    pick = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[: args.samples]
    floor = feat.features(x[pick.to(dev)])
    out = dict(
        classifier_accuracy=acc,
        samples=args.samples,
        floor=frechet_distance(floor, real),
        floor_precision_recall=precision_recall(real, floor),
        runs=[],
        curvature={},
    )
    print(f"classifier {acc:.4f}, floor (real training images) {out['floor']:.3f}", flush=True)

    noise = torch.randn(args.samples, 1, 28, 28, generator=torch.Generator().manual_seed(123)).to(dev)
    grids = {}
    for path in sorted((ROOT / "results" / "checkpoints").glob("*.pt")):
        name, seed = path.stem.rsplit("_s", 1)
        method, net = METHODS[name](), UNet().to(dev)
        net.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
        net.eval()
        if hasattr(method, "curvature"):
            out["curvature"].setdefault(name, []).append(method.curvature(net, noise[:500]))
        for solver in method.solvers:
            for nfe in NFE:
                if solver == "heun" and not 2 <= nfe <= 32:
                    continue
                t0 = time.time()
                with torch.autocast(dev, torch.float16, enabled=args.amp):
                    img = generate(method, net, noise, nfe, solver).float()
                f = feat.features(img)
                p, r = precision_recall(real, f)
                fd = frechet_distance(f, real)
                out["runs"].append(
                    dict(method=name, seed=int(seed), solver=solver, nfe=nfe, fd=fd, precision=p, recall=r)
                )
                print(
                    f"{name:<9} s{seed} {solver:<5} nfe {nfe:3d}  FD {fd:7.3f}  "
                    f"P {p:.3f} R {r:.3f}  {time.time() - t0:.0f}s",
                    flush=True,
                )
                if seed == "0" and solver in ("ddim", "euler"):
                    grids[f"{name}_{nfe}"] = ((img[:12, 0] + 1) * 127.5).round().byte().cpu().numpy()
    (ROOT / "results" / "evaluation.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(ROOT / "results" / "samples.npz", **grids)
