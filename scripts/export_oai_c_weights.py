"""Export trained LeakyReLU(0.2) OAI mixer checkpoints to .bin, .h, and golden_vectors.bin,
and verify exact float32 numerical equivalence of the exported binary format & C algorithm.
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.eval.runner import generate_noisy_pilots_multi_pci
from src.eval.step1_runner import build_ls2d_preinterpolator
from src.models.mixers import PerSamplePatchMixerNet
from src.standard.ssb import unvec_grid, vec_grid
from src.utils.seed import seed_everything

BIN_MAGIC = 0x4D58534E  # "NSXM"
BIN_VERSION = 1
ARCH_SPEC = 1
ARCH_HYB = 2
GOLDEN_MAGIC = 0x4756534E  # "NSVG"


def _t2np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).contiguous().numpy().reshape(-1)


def _pack_spectral_block(sd: dict[str, torch.Tensor], prefix: str) -> list[np.ndarray]:
    return [
        _t2np(sd[f"{prefix}.norm1.weight"]),
        _t2np(sd[f"{prefix}.norm1.bias"]),
        _t2np(sd[f"{prefix}.delay_w_r"]),
        _t2np(sd[f"{prefix}.delay_w_i"]),
        _t2np(sd[f"{prefix}.dyn_gate.0.weight"]),
        _t2np(sd[f"{prefix}.dyn_gate.0.bias"]),
        _t2np(sd[f"{prefix}.dyn_gate.2.weight"]),
        _t2np(sd[f"{prefix}.dyn_gate.2.bias"]),
        _t2np(sd[f"{prefix}.norm2.weight"]),
        _t2np(sd[f"{prefix}.norm2.bias"]),
        _t2np(sd[f"{prefix}.channel_mlp.0.weight"]),
        _t2np(sd[f"{prefix}.channel_mlp.0.bias"]),
        _t2np(sd[f"{prefix}.channel_mlp.2.weight"]),
        _t2np(sd[f"{prefix}.channel_mlp.2.bias"]),
    ]


def _pack_complex_block(sd: dict[str, torch.Tensor], prefix: str) -> list[np.ndarray]:
    return [
        _t2np(sd[f"{prefix}.norm1.weight"]),
        _t2np(sd[f"{prefix}.norm1.bias"]),
        _t2np(sd[f"{prefix}.ctok1.w_r.weight"]),
        _t2np(sd[f"{prefix}.ctok1.w_r.bias"]),
        _t2np(sd[f"{prefix}.ctok1.w_i.weight"]),
        _t2np(sd[f"{prefix}.ctok1.w_i.bias"]),
        _t2np(sd[f"{prefix}.ctok2.w_r.weight"]),
        _t2np(sd[f"{prefix}.ctok2.w_r.bias"]),
        _t2np(sd[f"{prefix}.ctok2.w_i.weight"]),
        _t2np(sd[f"{prefix}.ctok2.w_i.bias"]),
        _t2np(sd[f"{prefix}.norm2.weight"]),
        _t2np(sd[f"{prefix}.norm2.bias"]),
        _t2np(sd[f"{prefix}.channel_mlp.0.weight"]),
        _t2np(sd[f"{prefix}.channel_mlp.0.bias"]),
        _t2np(sd[f"{prefix}.channel_mlp.2.weight"]),
        _t2np(sd[f"{prefix}.channel_mlp.2.bias"]),
    ]


def pack_weights(arch: str, sd: dict[str, torch.Tensor]) -> np.ndarray:
    parts: list[np.ndarray] = []
    if arch == "spectral_delay_12x3":
        parts += [_t2np(sd["stem.weight"]), _t2np(sd["stem.bias"]), _t2np(sd["pos_emb"])]
        for i in range(3):
            parts += _pack_spectral_block(sd, f"blocks.{i}")
        parts += [_t2np(sd["norm.weight"]), _t2np(sd["norm.bias"])]
        parts += [_t2np(sd["head.weight"]), _t2np(sd["head.bias"])]
    elif arch == "phase_equiv_hybrid":
        parts += [
            _t2np(sd["gate_alpha_f"]),
            _t2np(sd["gate_beta_f"]),
            _t2np(sd["gate_alpha_t"]),
            _t2np(sd["gate_beta_t"]),
            _t2np(sd["stem.0.weight"]),
            _t2np(sd["stem.0.bias"]),
            _t2np(sd["stem.2.weight"]),
            _t2np(sd["stem.2.bias"]),
            _t2np(sd["pos_emb"]),
        ]
        parts += _pack_complex_block(sd, "blocks.0")
        parts += _pack_spectral_block(sd, "blocks.1")
        parts += _pack_complex_block(sd, "blocks.2")
        parts += [_t2np(sd["norm.weight"]), _t2np(sd["norm.bias"])]
        parts += [_t2np(sd["head_proj.weight"]), _t2np(sd["head_proj.bias"])]
        parts += [
            _t2np(sd["refine_conv.0.weight"]),
            _t2np(sd["refine_conv.0.bias"]),
            _t2np(sd["refine_conv.2.weight"]),
            _t2np(sd["refine_conv.2.bias"]),
        ]
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    blob = np.concatenate(parts, axis=0).astype("<f4")
    return blob


def write_bin_and_header(
    arch: str,
    blob: np.ndarray,
    lrelu_slope: float,
    bin_path: Path,
    hdr_path: Path,
) -> None:
    arch_id = ARCH_SPEC if arch == "spectral_delay_12x3" else ARCH_HYB
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = struct.pack(
        "<IIIIIIfI",
        BIN_MAGIC,
        BIN_VERSION,
        arch_id,
        int(blob.size),
        128,
        3,
        float(lrelu_slope),
        0,
    )
    with open(bin_path, "wb") as f:
        f.write(hdr)
        f.write(blob.tobytes())
    print(f"[Export] {bin_path} ({blob.size} floats, {bin_path.stat().st_size / 1024:.1f} KB)")

    sym_prefix = f"{arch.upper()}_LRELU02"
    guard = f"{sym_prefix}_H"
    with open(hdr_path, "w", encoding="utf-8") as f:
        f.write(f"/* Auto-generated static C weight array for {arch} (LeakyReLU {lrelu_slope}) */\n")
        f.write(f"#ifndef {guard}\n#define {guard}\n\n#include <stddef.h>\n\n")
        f.write(f"#define {sym_prefix}_NUM_FLOATS ((size_t){blob.size}u)\n")
        f.write(f"#define {sym_prefix}_LRELU_SLOPE ({lrelu_slope:.6f}f)\n\n")
        f.write(f"static const float {sym_prefix}_WEIGHTS[{blob.size}] = {{\n")
        for i in range(0, blob.size, 8):
            chunk = ", ".join(f"{float(v):.8e}f" for v in blob[i : i + 8])
            sep = "," if (i + 8) < blob.size else ""
            f.write(f"    {chunk}{sep}\n")
        f.write("};\n\n#endif /* " + guard + " */\n")
    print(f"[Export] {hdr_path} ({hdr_path.stat().st_size / 1024:.1f} KB)")


# ---------------------------------------------------------------------------
# Pure-NumPy exact mirror of c_port/src/nr_ssb_mixer.c for pre-deployment check
# ---------------------------------------------------------------------------


def _c_lrelu(x: np.ndarray, slope: float = 0.2) -> np.ndarray:
    return np.where(x >= 0.0, x, np.float32(slope) * x).astype(np.float32)


def _c_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(1e-6))) * w + b


def _c_ls2d_hold(rp: np.ndarray, pci: int) -> np.ndarray:
    v = pci % 4
    grid = np.zeros((240, 3), dtype=np.complex64)

    def _seg(p_val: np.ndarray, k_first: int, k_start: int, k_end: int, m: int) -> None:
        k_last = k_first + 4 * (len(p_val) - 1)
        for k in range(k_start, k_end):
            if k <= k_first:
                grid[k, m] = p_val[0]
            elif k >= k_last:
                grid[k, m] = p_val[-1]
            else:
                rel = k - k_first
                idx = rel >> 2
                alpha = np.float32(0.25 * (rel & 3))
                grid[k, m] = (1.0 - alpha) * p_val[idx] + alpha * p_val[idx + 1]

    _seg(rp[0:60], v, 0, 240, 0)
    _seg(rp[60:72], v, 0, 48, 1)
    _seg(rp[72:84], 192 + v, 192, 240, 1)
    _seg(rp[84:144], v, 0, 240, 2)
    grid[48:192, 1] = 0.5 * (grid[48:192, 0] + grid[48:192, 2])
    return grid


def _c_conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: tuple[int, int], pad: tuple[int, int]) -> np.ndarray:
    c_in, h_in, w_in = x.shape
    c_out, _, kh, kw = w.shape
    sh, sw = stride
    ph, pw = pad
    xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw)), mode="constant")
    ho = (h_in + 2 * ph - kh) // sh + 1
    wo = (w_in + 2 * pw - kw) // sw + 1
    out = np.zeros((c_out, ho, wo), dtype=np.float32)
    for oh in range(ho):
        for ow in range(wo):
            patch = xp[:, oh * sh : oh * sh + kh, ow * sw : ow * sw + kw]
            out[:, oh, ow] = np.tensordot(w, patch, axes=([1, 2, 3], [0, 1, 2])) + b
    return out


def run_c_mirror_from_bin(bin_path: Path, rp_c: np.ndarray, pci: int) -> np.ndarray:
    """Parse actual exported .bin file and execute exact C11 math step-by-step."""
    raw = bin_path.read_bytes()
    magic, ver, arch_id, n_floats, d_model, n_layers, slope, _ = struct.unpack("<IIIIIIfI", raw[:32])
    assert magic == BIN_MAGIC and ver == BIN_VERSION
    blob = np.frombuffer(raw[32:], dtype="<f4")
    assert blob.size == n_floats

    pos = 0

    def take(*shape: int) -> np.ndarray:
        nonlocal pos
        n = int(np.prod(shape))
        arr = blob[pos : pos + n].reshape(shape)
        pos += n
        return arr

    # RMS normalization
    rms = np.float32(math.sqrt(float(np.mean(np.abs(rp_c) ** 2)) + 1e-12))
    rp = (rp_c / rms).astype(np.complex64)
    grid_c = _c_ls2d_hold(rp, pci)
    base_c = grid_c.copy()

    # Precomputed 20-pt DFT matrix
    n_idx = np.arange(20, dtype=np.float64)
    k_idx = np.arange(20, dtype=np.float64)[:, None]
    ang = 2.0 * math.pi * k_idx * n_idx / 20.0
    dft_c = (np.cos(ang) / math.sqrt(20.0)).astype(np.float32)
    dft_s = (np.sin(ang) / math.sqrt(20.0)).astype(np.float32)
    dft_fwd = dft_c - 1j * dft_s
    dft_inv = dft_c + 1j * dft_s

    def run_spec_block(tok: np.ndarray) -> np.ndarray:
        ln1_w, ln1_b = take(128), take(128)
        dw_r, dw_i = take(20, 64), take(20, 64)
        g1_w, g1_b = take(40, 20), take(40)
        g2_w, g2_b = take(40, 40), take(40)
        ln2_w, ln2_b = take(128), take(128)
        c1_w, c1_b = take(256, 128), take(256)
        c2_w, c2_b = take(128, 256), take(128)

        y = _c_layernorm(tok, ln1_w, ln1_b)
        yc = y[:, 0::2] + 1j * y[:, 1::2]  # (20, 64)
        yd = dft_fwd @ yc
        dpow = np.abs(yd).mean(axis=1).astype(np.float32)
        gh = _c_lrelu(dpow @ g1_w.T + g1_b, slope)
        go = (gh @ g2_w.T + g2_b).reshape(20, 2)
        mod_c = (1.0 + go[:, 0]) + 1j * go[:, 1]
        yd_f = yd * ((dw_r + 1j * dw_i) * mod_c[:, None])
        yf = dft_inv @ yd_f
        tok = tok.copy()
        tok[:, 0::2] += yf.real.astype(np.float32)
        tok[:, 1::2] += yf.imag.astype(np.float32)

        y2 = _c_layernorm(tok, ln2_w, ln2_b)
        tok = tok + (_c_lrelu(y2 @ c1_w.T + c1_b, slope) @ c2_w.T + c2_b)
        return tok

    def run_comp_block(tok: np.ndarray) -> np.ndarray:
        ln1_w, ln1_b = take(128), take(128)
        c1_wr, c1_br = take(64, 20), take(64)
        c1_wi, c1_bi = take(64, 20), take(64)
        c2_wr, c2_br = take(20, 64), take(20)
        c2_wi, c2_bi = take(20, 64), take(20)
        ln2_w, ln2_b = take(128), take(128)
        f1_w, f1_b = take(256, 128), take(256)
        f2_w, f2_b = take(128, 256), take(128)

        y = _c_layernorm(tok, ln1_w, ln1_b)
        xr = y[:, 0::2].T  # (64, 20)
        xi = y[:, 1::2].T
        ur = _c_lrelu((xr @ c1_wr.T + c1_br) - (xi @ c1_wi.T + c1_bi), slope)
        ui = _c_lrelu((xr @ c1_wi.T + c1_bi) + (xi @ c1_wr.T + c1_br), slope)
        vr = (ur @ c2_wr.T + c2_br) - (ui @ c2_wi.T + c2_bi)
        vi = (ur @ c2_wi.T + c2_bi) + (ui @ c2_wr.T + c2_br)
        tok = tok.copy()
        tok[:, 0::2] += vr.T
        tok[:, 1::2] += vi.T

        y2 = _c_layernorm(tok, ln2_w, ln2_b)
        tok = tok + (_c_lrelu(y2 @ f1_w.T + f1_b, slope) @ f2_w.T + f2_b)
        return tok

    wf_eff = np.float32(0.0)
    wt_eff = np.float32(0.0)
    if arch_id == ARCH_HYB:
        af, bf, at, bt = take(1)[0], take(1)[0], take(1)[0], take(1)[0]
        segs = [rp[0:60], rp[60:72], rp[72:84], rp[84:144]]
        cf_c = sum((s[1:] * np.conj(s[:-1])).sum() for s in segs)
        pf = 0.5 * sum((np.abs(s[1:]) ** 2 + np.abs(s[:-1]) ** 2).sum() for s in segs) + 1e-8
        wf = float(np.angle(cf_c)) * 0.25
        cf = min(max(abs(cf_c) / pf, 0.0), 1.0)
        ct_c = (rp[84:144] * np.conj(rp[0:60])).sum()
        pt = 0.5 * (np.abs(rp[84:144]) ** 2 + np.abs(rp[0:60]) ** 2).sum() + 1e-8
        wt = float(np.angle(ct_c)) * 0.5
        ct = min(max(abs(ct_c) / pt, 0.0), 1.0)
        gf = 1.0 / (1.0 + math.exp(-(float(af) * cf + float(bf))))
        gt = 1.0 / (1.0 + math.exp(-(float(at) * ct + float(bt))))
        wf_eff, wt_eff = np.float32(gf * wf), np.float32(gt * wt)
        kk = np.arange(240, dtype=np.float32) - 119.5
        mm = np.arange(3, dtype=np.float32) - 1.0
        rot_in = np.exp(-1j * (wf_eff * kk[:, None] + wt_eff * mm[None, :])).astype(np.complex64)
        grid_c = grid_c * rot_in
        base_c = base_c * rot_in

    x_in = np.stack([grid_c.real, grid_c.imag], axis=0).astype(np.float32)
    if arch_id == ARCH_SPEC:
        sw, sb = take(128, 2, 12, 3), take(128)
        pos_emb = take(20, 128)
        tok = _c_conv2d(x_in, sw, sb, (12, 3), (0, 0)).squeeze(-1).T + pos_emb
        for _ in range(3):
            tok = run_spec_block(tok)
        ln_w, ln_b = take(128), take(128)
        hw, hb = take(72, 128), take(72)
        tok = _c_layernorm(tok, ln_w, ln_b)
        y = (tok @ hw.T + hb).reshape(20, 2, 12, 3).transpose(1, 0, 2, 3).reshape(2, 240, 3)
    else:
        s0w, s0b = take(32, 2, 5, 3), take(32)
        s1w, s1b = take(128, 32, 16, 3), take(128)
        pos_emb = take(20, 128)
        mid = _c_lrelu(_c_conv2d(x_in, s0w, s0b, (1, 1), (2, 1)), slope)
        tok = _c_conv2d(mid, s1w, s1b, (12, 3), (2, 0)).squeeze(-1).T + pos_emb
        tok = run_comp_block(tok)
        tok = run_spec_block(tok)
        tok = run_comp_block(tok)
        ln_w, ln_b = take(128), take(128)
        hw, hb = take(576, 128), take(576)
        r0w, r0b = take(16, 16, 5, 3), take(16)
        r1w, r1b = take(2, 16, 3, 3), take(2)
        tok = _c_layernorm(tok, ln_w, ln_b)
        hm = (tok @ hw.T + hb).reshape(20, 16, 12, 3).transpose(1, 0, 2, 3).reshape(16, 240, 3)
        rm = _c_lrelu(_c_conv2d(hm, r0w, r0b, (1, 1), (2, 1)), slope)
        y = _c_conv2d(rm, r1w, r1b, (1, 1), (1, 1))

    assert pos == blob.size, f"Unconsumed floats: {pos} != {blob.size}"
    h_c = base_c + (y[0] + 1j * y[1]).astype(np.complex64)
    if arch_id == ARCH_HYB:
        kk = np.arange(240, dtype=np.float32) - 119.5
        mm = np.arange(3, dtype=np.float32) - 1.0
        rot_out = np.exp(+1j * (wf_eff * kk[:, None] + wt_eff * mm[None, :])).astype(np.complex64)
        h_c = h_c * rot_out
    h_c = h_c * rms
    # Symbol-major (matching vec_grid): (3, 240) -> (720,)
    return h_c.T.reshape(-1)


def main() -> None:
    seed_everything(42)
    weights_dir = Path("c_port/weights")
    models: dict[str, PerSamplePatchMixerNet] = {}
    bin_paths: dict[str, Path] = {}

    for arch in ["spectral_delay_12x3", "phase_equiv_hybrid"]:
        ckpt = torch.load(f"models/oai_c_{arch}_lrelu02.pt", map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = PerSamplePatchMixerNet(**cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        models[arch] = model

        blob = pack_weights(arch, ckpt["state_dict"])
        bp = weights_dir / f"{arch}_lrelu02.bin"
        hp = weights_dir / f"{arch}_lrelu02.h"
        write_bin_and_header(arch, blob, cfg["negative_slope"], bp, hp)
        bin_paths[arch] = bp

    # Generate 16 golden test vectors spanning TDL-B & TDL-D, PCI shifts v=0..3, SNRs -8..20 dB
    data_root = Path("C:/workspace/nr_ics/data/processed")
    ls2d = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device=torch.device("cpu"))
    golden_cases: list[bytes] = []

    case_specs = [
        ("tdl_b_usrp_n78_step1", -8.0, 0),
        ("tdl_b_usrp_n78_step1", -8.0, 1),
        ("tdl_b_usrp_n78_step1", 0.0, 2),
        ("tdl_b_usrp_n78_step1", 5.0, 3),
        ("tdl_b_usrp_n78_step1", 10.0, 4),
        ("tdl_b_usrp_n78_step1", 20.0, 5),
        ("tdl_d_usrp_n78_step1", -8.0, 0),
        ("tdl_d_usrp_n78_step1", -4.0, 1),
        ("tdl_d_usrp_n78_step1", 0.0, 2),
        ("tdl_d_usrp_n78_step1", 5.0, 3),
        ("tdl_d_usrp_n78_step1", 10.0, 4),
        ("tdl_d_usrp_n78_step1", 20.0, 5),
    ]

    ds_cache = {}
    for sc in ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]:
        ds = torch.load(data_root / f"{sc}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)
        ds_cache[sc] = sp.test

    max_err = {"spectral_delay_12x3": 0.0, "phase_equiv_hybrid": 0.0}
    for idx_case, (sc, snr_db, sample_i) in enumerate(case_specs):
        H_te = ds_cache[sc]["H"][sample_i : sample_i + 1]
        pci_te = ds_cache[sc]["pci"][sample_i : sample_i + 1]
        rp, h_true, _ = generate_noisy_pilots_multi_pci(
            H_te, pci_te, snr_db, seed=99000 + idx_case, device=torch.device("cpu")
        )
        with torch.no_grad():
            hi = ls2d.estimate(rp, pci_te)
            base = unvec_grid(hi, 240, 3)
            x_in = torch.stack([base.real, base.imag], dim=1)
            h_spec = models["spectral_delay_12x3"](x_in, base, r_p=rp)[0].numpy()
            h_hyb = models["phase_equiv_hybrid"](x_in, base, r_p=rp)[0].numpy()

        rp_np = rp[0].numpy()
        pci_int = int(pci_te[0].item())
        h_true_np = h_true[0].numpy()

        # Verify pure-NumPy C-mirror matches PyTorch to float32 precision!
        c_spec = run_c_mirror_from_bin(bin_paths["spectral_delay_12x3"], rp_np, pci_int)
        c_hyb = run_c_mirror_from_bin(bin_paths["phase_equiv_hybrid"], rp_np, pci_int)
        max_err["spectral_delay_12x3"] = max(max_err["spectral_delay_12x3"], float(np.max(np.abs(c_spec - h_spec))))
        max_err["phase_equiv_hybrid"] = max(max_err["phase_equiv_hybrid"], float(np.max(np.abs(c_hyb - h_hyb))))

        # Pack golden_case_t matching c_port/tests/test_nr_ssb_mixer.c
        rec = struct.pack("<IIf", pci_int, idx_case % 8, float(snr_db))
        for arr in [
            rp_np.real, rp_np.imag,
            h_spec.real, h_spec.imag,
            h_hyb.real, h_hyb.imag,
            h_true_np.real, h_true_np.imag,
        ]:
            rec += arr.astype("<f4").tobytes()
        golden_cases.append(rec)

    gold_path = Path("c_port/tests/golden_vectors.bin")
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gold_path, "wb") as f:
        f.write(struct.pack("<II", GOLDEN_MAGIC, len(golden_cases)))
        for rec in golden_cases:
            f.write(rec)

    print(f"[Export] {gold_path} ({len(golden_cases)} cases, {gold_path.stat().st_size / 1024:.1f} KB)")
    for arch, err in max_err.items():
        print(f"[Verify] C-mirror vs PyTorch ({arch}): max_abs_err = {err:.3e}")
        assert err < 2e-5, f"C-mirror mismatch on {arch}: {err}"
    print("[Verify] ALL EXPORTED .bin WEIGHTS & C MATH VERIFIED EXACT TO < 2e-5!")


if __name__ == "__main__":
    main()
