"""Offline training of the DL channel estimators on RTX GPU (AdamW + cosine schedule)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import dataset as ds
from . import models as M
from . import preprocessing as pre


def nmse_db(err2: float, ref2: float) -> float:
    return float(10 * np.log10(max(err2, 1e-30) / max(ref2, 1e-30)))


def train_one(key: str, run_dir: Path, epochs=60, batch_size=256, lr=2e-3, seed=20261123, device="cuda"):
    disp, model_key, aware = M.CONFIGS[key]
    torch.manual_seed(seed)
    np.random.seed(seed)
    ch_file = run_dir / ("train_channels_aware.h5" if aware else "train_channels_unaware.h5")
    h_tr, h_va = ds.load_channels(ch_file)
    prof = ds.load_dump_profile(run_dir / "dump_profile.json")
    aug = ds.Augmenter(aware, gain_range=(prof["gain_lo"], prof["gain_hi"]))
    h_tr = torch.as_tensor(h_tr, device=device)
    h_va = torch.as_tensor(h_va, device=device)
    gen_val = torch.Generator(device=device)
    gen_val.manual_seed(1234)
    lat_v, v_v, tgt_v, _, _ = ds.make_example(h_va, aug, gen_val)
    model = M.build(model_key).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(h_tr) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    hist, best, best_state = [], float("inf"), None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(h_tr), device=device, generator=gen)
        tot = 0.0
        nb = len(h_tr) // batch_size
        for b in range(nb):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            lat, v, tgt, _, _ = ds.make_example(h_tr[idx], aug, gen)
            out = model(lat, v)
            loss = (out - tgt).abs().pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        model.eval()
        with torch.no_grad():
            out = torch.cat([model(lat_v[i:i + 1000], v_v[i:i + 1000]) for i in range(0, len(lat_v), 1000)])
            err2 = float((out - tgt_v).abs().pow(2).sum())
            ref2 = float(tgt_v.abs().pow(2).sum())
        val = nmse_db(err2, ref2)
        hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_nmse_db": val})
        if val < best:
            best = val
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"[{key}] epoch {ep + 1:3d}/{epochs} train_loss={tot / nb:.4f} val_nmse={val:.2f} dB "
                  f"({time.time() - t0:.0f}s)", flush=True)
    # LS + interpolation reference on the same aligned validation set
    from . import ssb_geometry as geo
    coarse = geo.ls_linear_interp_2d(lat_v, v_v)
    ls_db = nmse_db(float((coarse - tgt_v).abs().pow(2).sum()), float(tgt_v.abs().pow(2).sum()))
    mdir = run_dir / "models"
    mdir.mkdir(exist_ok=True)
    torch.save({"state_dict": best_state, "key": key, "params": nparams, "best_val_nmse_db": best},
               mdir / f"{key}.pt")
    (mdir / f"{key}_history.json").write_text(json.dumps(
        {"key": key, "display": disp, "aware": aware, "params": nparams, "best_val_nmse_db": best,
         "ls_interp_val_nmse_db": ls_db, "history": hist}, indent=1), encoding="utf-8")
    print(f"[{key}] best val NMSE {best:.2f} dB (LS+interp on same set {ls_db:.2f} dB), params={nparams}")
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--models", nargs="+", default=list(M.CONFIGS))
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    for k in args.models:
        train_one(k, Path(args.run_dir), epochs=args.epochs)
