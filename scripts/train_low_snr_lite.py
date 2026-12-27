"""Train unified low-SNR (-8 to +2 dB) TDL-B+D Complex12x3LiteGated estimator."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.eval.low_snr_sim import resolve_asset_path
from src.eval.runner import EarlyStopping, generate_noisy_pilots_multi_pci
from src.eval.step1_runner import build_ls2d_preinterpolator
from src.models.lightweight_ce import Complex12x3LiteGated, estimate_lightweight_model_flops
from src.standard.ssb import SSBGridSpec, unvec_grid, vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything


class MultiPCIPilotExtractor:
    """GPU-batched pilot extraction and per-sample log-NMSE loss over PBCH-432 REs."""

    def __init__(self, device: torch.device, grid_mode: str = "pbch_symbols") -> None:
        pilot_idx = []
        pbch_idx = []
        for v in range(4):
            spec = SSBGridSpec(pci=v, grid_mode=grid_mode, device=str(device))
            pilot_idx.append(spec.pilot_flat_indices.to(device))
            pbch_idx.append(spec.pbch_flat_indices.to(device))
        self.pilot_idx = torch.stack(pilot_idx, dim=0)  # (4, 144)
        self.pbch_idx = torch.stack(pbch_idx, dim=0)    # (4, 432)

    def make_noisy_pilots(
        self,
        h_vec: torch.Tensor,
        pci: torch.Tensor,
        snr_db: torch.Tensor,
    ) -> torch.Tensor:
        v = (pci % 4).long()
        h_p = torch.gather(h_vec, 1, self.pilot_idx[v])
        sig_pwr = h_vec.abs().square().mean(dim=1)
        sigma2 = sig_pwr * torch.pow(10.0, -snr_db / 10.0)
        std = torch.sqrt(sigma2 * 0.5)[:, None]
        z = torch.complex(
            torch.randn(h_p.shape, device=h_vec.device, dtype=torch.float32) * std,
            torch.randn(h_p.shape, device=h_vec.device, dtype=torch.float32) * std,
        )
        return (h_p + z).to(torch.complex64)

    def log_pbch_nmse_loss(
        self,
        h_pred: torch.Tensor,
        h_true: torch.Tensor,
        pci: torch.Tensor,
    ) -> torch.Tensor:
        v = (pci % 4).long()
        idx = self.pbch_idx[v]
        hp = torch.gather(h_pred, 1, idx)
        ht = torch.gather(h_true, 1, idx)
        err = (hp - ht).abs().square().sum(dim=1)
        pwr = ht.abs().square().sum(dim=1) + 1e-12
        return torch.log(err / pwr + 1e-5).mean()


def train_low_snr_lite_from_config(cfg: dict[str, Any]) -> Path:
    """Train Complex12x3LiteGated on combined TDL-B + TDL-D over continuous [-8, +2] dB."""
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    dev_str = configure_sionna_device(str(cfg.get("device", "cuda:0")))
    dev = torch.device(dev_str)

    scenarios: list[str] = list(cfg["scenarios"])
    data_cfg = cfg["data"]
    n_traj = int(data_cfg["num_trajectories"])
    n_tr = int(data_cfg["train_trajectories"])
    n_va = int(data_cfg["val_trajectories"])
    n_te = int(data_cfg["test_trajectories"])
    grid_mode = str(data_cfg.get("grid_mode", "pbch_symbols"))

    lite_cfg = dict(cfg["lite_model"])
    snr_lo = float(lite_cfg.get("train_snr_min_db", -8.0))
    snr_hi = float(lite_cfg.get("train_snr_max_db", 2.0))
    epochs = int(lite_cfg.get("epochs", 80))
    batch_size = int(lite_cfg.get("batch_size", 256))
    lr = float(lite_cfg.get("lr", 2e-3))
    weight_decay = float(lite_cfg.get("weight_decay", 1e-4))
    ckpt_path = _REPO_ROOT / str(lite_cfg.get("checkpoint_path", "models/low_snr_complex_12x3_lite_gated.pt"))

    print(f"[Train] Device={dev} | Scenarios={scenarios} | SNR=[{snr_lo}, {snr_hi}] dB", flush=True)
    splits: dict[str, Any] = {}
    for sc in scenarios:
        ds_path = resolve_asset_path(f"data/processed/{sc}_{n_traj}t_seed{seed}.pt", repo_root=_REPO_ROOT)
        print(f"[Data] Loading {ds_path}", flush=True)
        ds = torch.load(ds_path, map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, n_tr, n_va, n_te)
        verify_zero_leakage(sp)
        splits[sc] = sp

    h_tr_all = torch.cat(
        [vec_grid(splits[sc].train["H"].to(device=dev, dtype=torch.complex64)) for sc in scenarios],
        dim=0,
    )
    pci_tr_all = torch.cat([splits[sc].train["pci"].to(dev) for sc in scenarios], dim=0)

    ls2d = build_ls2d_preinterpolator(grid_mode=grid_mode, boundary_mode="hold", device=dev)
    extractor = MultiPCIPilotExtractor(device=dev, grid_mode=grid_mode)

    val_snrs = [-7.0, -5.0, -3.0, -1.0, 2.0]
    val_sets: list[tuple[str, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for sc in scenarios:
        H_va = splits[sc].val["H"][:1000]
        pci_va = splits[sc].val["pci"][:1000].to(dev)
        for snr_db in val_snrs:
            snr_tag = int(round(snr_db * 100))
            rp_v, h_v, _ = generate_noisy_pilots_multi_pci(
                H_va, pci_va, snr_db, seed=seed + 100000 + snr_tag, grid_mode=grid_mode, device=dev
            )
            with torch.no_grad():
                hi_v = ls2d.estimate(rp_v, pci_va)
                base_v = unvec_grid(hi_v, 240, 3)
            val_sets.append((sc, snr_db, base_v, rp_v, h_v, pci_va))

    model_cfg = {
        "arch": "complex_12x3_lite_gated",
        "n_sc": 240,
        "n_sym": 3,
        "d_model": int(lite_cfg.get("d_model", 64)),
        "d_token_mix": int(lite_cfg.get("d_token_mix", 32)),
        "d_channel_mix": int(lite_cfg.get("d_channel_mix", 128)),
        "num_layers": int(lite_cfg.get("num_layers", 2)),
        "use_sss_mask": bool(lite_cfg.get("use_sss_mask", True)),
        "use_rb_pos_emb": bool(lite_cfg.get("use_rb_pos_emb", True)),
        "use_freq_dwconv": bool(lite_cfg.get("use_freq_dwconv", True)),
        "use_gated_phase_derot": bool(lite_cfg.get("use_gated_phase_derot", True)),
        "act": str(lite_cfg.get("act", "leaky_relu")),
        "negative_slope": float(lite_cfg.get("negative_slope", 0.2)),
        "rms_scale_equivariant": bool(lite_cfg.get("rms_scale_equivariant", True)),
    }
    ctor_cfg = {k: v for k, v in model_cfg.items() if k != "arch"}

    torch.manual_seed(seed)
    model = Complex12x3LiteGated(**ctor_cfg).to(dev)
    n_params = int(sum(p.numel() for p in model.parameters()))
    nn_flops = estimate_lightweight_model_flops(model)
    print(f"[Model] Complex12x3LiteGated | params={n_params:,} | NN FLOPs={nn_flops/1e6:.3f}M", flush=True)

    opt = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    stopper = EarlyStopping(patience=20)
    use_bf16 = dev.type == "cuda"

    n_total_tr = int(h_tr_all.shape[0])
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_total_tr, device=dev)
        tr_loss_sum = 0.0
        for s in range(0, n_total_tr, batch_size):
            idx = perm[s : s + batch_size]
            hb = h_tr_all[idx]
            pb = pci_tr_all[idx]
            snr_b = torch.empty((hb.shape[0],), device=dev, dtype=torch.float32).uniform_(snr_lo, snr_hi)
            with torch.no_grad():
                rpb = extractor.make_noisy_pilots(hb, pb, snr_b)
                hib = ls2d.estimate(rpb, pb)
                base_b = unvec_grid(hib, 240, 3)

            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_hat = model(base_b, rpb)
                    loss = extractor.log_pbch_nmse_loss(h_hat, hb, pb)
            else:
                h_hat = model(base_b, rpb)
                loss = extractor.log_pbch_nmse_loss(h_hat, hb, pb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item()) * int(hb.shape[0])
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _, _, base_v, rp_v, h_v, pci_v in val_sets:
                    hv = model(base_v, rp_v)
                    lv = extractor.log_pbch_nmse_loss(hv, h_v, pci_v)
                    val_losses.append(float(lv.item()))
            mean_val_log = sum(val_losses) / len(val_losses)
            approx_db = 10.0 * mean_val_log / math.log(10.0)
            if (ep + 1) % 10 == 0 or ep == 1 or ep == epochs - 1:
                print(
                    f"  ep {ep+1:02d}/{epochs} | train_log={tr_loss_sum/n_total_tr:+.4f} "
                    f"| val_log={mean_val_log:+.4f} (~{approx_db:+.2f} dB) "
                    f"| lr={opt.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
            if stopper.step(mean_val_log, model, ep):
                print(f"  [EarlyStop] ep {ep+1}, best_ep={stopper.best_epoch + 1}", flush=True)
                break

    elapsed = time.perf_counter() - t0
    stopper.restore_best(model)
    model.eval()

    # Log learned confidence gate parameters and SNR-wise mean gate activations
    gate_meta: dict[str, Any] = {}
    if model.use_gated_phase_derot:
        gate_meta = {
            "gate_alpha_f": round(float(model.gate_alpha_f.item()), 4),
            "gate_beta_f": round(float(model.gate_beta_f.item()), 4),
            "gate_alpha_t": round(float(model.gate_alpha_t.item()), 4),
            "gate_beta_t": round(float(model.gate_beta_t.item()), 4),
            "val_gate_by_snr": {},
        }
        print(
            f"[Gate] alpha_f={gate_meta['gate_alpha_f']:.3f}, beta_f={gate_meta['gate_beta_f']:.3f} | "
            f"alpha_t={gate_meta['gate_alpha_t']:.3f}, beta_t={gate_meta['gate_beta_t']:.3f}",
            flush=True,
        )
        for snr_db in val_snrs:
            rps = [rp_v for _, s_v, _, rp_v, _, _ in val_sets if abs(s_v - snr_db) < 1e-6]
            stats = model.compute_gate_stats(torch.cat(rps, dim=0))
            gate_meta["val_gate_by_snr"][f"{snr_db:+.1f}dB"] = {k: round(v, 4) for k, v in stats.items()}
            print(
                f"  SNR={snr_db:+4.1f} dB: cf={stats['mean_cf']:.3f}->gf={stats['mean_gf']:.3f} | "
                f"ct={stats['mean_ct']:.3f}->gt={stats['mean_gt']:.3f}",
                flush=True,
            )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "complex_12x3_lite_gated",
            "config": model_cfg,
            "meta": {
                "seed": seed,
                "scenarios": scenarios,
                "train_snr_range_db": [snr_lo, snr_hi],
                "best_epoch": int(stopper.best_epoch),
                "best_val_log_nmse": round(float(stopper.best_loss), 6),
                "n_params": n_params,
                "nn_flops": nn_flops,
                "train_time_s": round(elapsed, 2),
                "gate": gate_meta,
            },
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )
    print(f"[Saved] {ckpt_path} ({elapsed:.1f}s)", flush=True)
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train low-SNR unified Complex12x3LiteGated.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/low_snr_lightweight_ce.json"),
        help="Path to low-SNR lightweight CE JSON config.",
    )
    args = parser.parse_args()
    cfg_path = args.config if args.config.is_absolute() else (_REPO_ROOT / args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    train_low_snr_lite_from_config(cfg)


if __name__ == "__main__":
    main()
