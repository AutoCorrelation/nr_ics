"""Export trained U1WienerDC-OAI-Lite checkpoint to C11 .bin, .h, and golden_delay_ce_vectors.bin,
and verify exact float32 numerical parity using a line-for-line pure-NumPy C11 algorithm mirror.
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
from src.models.delay_ce import DelayDomainCEModel
from src.utils.seed import seed_everything

DCE_BIN_MAGIC = 0x4543444E  # "NDCE"
DCE_BIN_VERSION = 1
DCE_GOLDEN_MAGIC = 0x4744434E  # "NCDG"
HDR_FMT = "<IIIiiIIIIIII"  # 48 bytes


def _t2f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).contiguous().numpy().reshape(-1)


def _c2ri_f32(t: torch.Tensor) -> list[np.ndarray]:
    tc = t.detach().cpu().to(torch.complex64).contiguous()
    return [tc.real.numpy().reshape(-1).astype("<f4"), tc.imag.numpy().reshape(-1).astype("<f4")]


def pack_delay_ce_blob(model: DelayDomainCEModel) -> np.ndarray:
    """Pack exact fixed physical operators + learned float32 weights matching nr_ssb_delay_ce.c."""
    ops = model.ops
    sd = model.state_dict()
    parts: list[np.ndarray] = []

    # 1. Embedded exact physical operators (preserves bit-identical eigenvector signs!)
    parts += _c2ri_f32(ops.F0_adj)
    parts += _c2ri_f32(ops.F1_adj)
    parts += _c2ri_f32(ops.Q0_r)
    parts += [_t2f32(ops.lam0_r)]
    parts += _c2ri_f32(ops.Q1_r)
    parts += [_t2f32(ops.lam1_r)]
    parts += _c2ri_f32(ops.F_syn)
    parts += [_t2f32(ops.hann_win)]

    # 2. Global MLPs & stem_z
    parts += [
        _t2f32(sd["align_gate_net.0.weight"]),
        _t2f32(sd["align_gate_net.0.bias"]),
        _t2f32(sd["align_gate_net.2.weight"]),
        _t2f32(sd["align_gate_net.2.bias"]),
        _t2f32(sd["init_mu_net.0.weight"]),
        _t2f32(sd["init_mu_net.0.bias"]),
        _t2f32(sd["init_mu_net.2.weight"]),
        _t2f32(sd["init_mu_net.2.bias"]),
        _t2f32(sd["stem_z.w_r.weight"]),
        _t2f32(sd["stem_z.w_i.weight"]),
    ]

    # 3. U1WienerDCBlock weights per layer
    for l in range(model.num_layers):
        p = f"blocks.{l}"
        parts += [
            _t2f32(sd[f"{p}.dc.mu_net.0.weight"]),
            _t2f32(sd[f"{p}.dc.mu_net.0.bias"]),
            _t2f32(sd[f"{p}.dc.mu_net.2.weight"]),
            _t2f32(sd[f"{p}.dc.mu_net.2.bias"]),
            _t2f32(sd[f"{p}.in_proj.w_r.weight"]),
            _t2f32(sd[f"{p}.in_proj.w_i.weight"]),
            _t2f32(sd[f"{p}.dw_d1.conv_r.weight"]),
            _t2f32(sd[f"{p}.dw_d1.conv_i.weight"]),
            _t2f32(sd[f"{p}.dw_d2.conv_r.weight"]),
            _t2f32(sd[f"{p}.dw_d2.conv_i.weight"]),
            _t2f32(sd[f"{p}.pw.w_r.weight"]),
            _t2f32(sd[f"{p}.pw.w_i.weight"]),
            _t2f32(sd[f"{p}.gate_net.in_proj.weight"]),
            _t2f32(sd[f"{p}.gate_net.in_proj.bias"]),
            _t2f32(sd[f"{p}.gate_net.dw1.weight"]),
            _t2f32(sd[f"{p}.gate_net.dw1.bias"]),
            _t2f32(sd[f"{p}.gate_net.pw1.weight"]),
            _t2f32(sd[f"{p}.gate_net.pw1.bias"]),
            _t2f32(sd[f"{p}.gate_net.dw2.weight"]),
            _t2f32(sd[f"{p}.gate_net.dw2.bias"]),
            _t2f32(sd[f"{p}.gate_net.pw2.weight"]),
            _t2f32(sd[f"{p}.gate_net.pw2.bias"]),
            _t2f32(sd[f"{p}.gate_net.out_proj.weight"]),
            _t2f32(sd[f"{p}.gate_net.out_proj.bias"]),
            _t2f32(sd[f"{p}.out_proj.w_r.weight"]),
            _t2f32(sd[f"{p}.out_proj.w_i.weight"]),
        ]

    return np.concatenate(parts, axis=0).astype("<f4")


def write_bin_and_header(
    model: DelayDomainCEModel,
    blob: np.ndarray,
    bin_path: Path,
    hdr_path: Path,
) -> None:
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    hdr_bytes = struct.pack(
        HDR_FMT,
        DCE_BIN_MAGIC,
        DCE_BIN_VERSION,
        int(blob.size),
        int(model.d_min),
        int(model.d_max),
        int(model.num_delays),
        int(model.ops.r0),
        int(model.ops.r1),
        int(model.num_layers),
        int(model.d_latent),
        int(model.c_gate),
        int(model.n_fft),
    )
    with open(bin_path, "wb") as f:
        f.write(hdr_bytes)
        f.write(blob.tobytes())
    print(f"[Export] {bin_path} ({blob.size} floats, {bin_path.stat().st_size / 1024:.1f} KB)")

    with open(hdr_path, "w", encoding="utf-8") as f:
        f.write("/* Auto-generated static C11 weight & operator header for U1WienerDC-OAI-Lite */\n")
        f.write("#ifndef U1_WIENER_DC_OAI_LITE_H\n#define U1_WIENER_DC_OAI_LITE_H\n\n")
        f.write("#include <stddef.h>\n#include \"nr_ssb_delay_ce.h\"\n\n")
        f.write(f"#define U1_WIENER_DC_OAI_LITE_NUM_FLOATS ((size_t){blob.size}u)\n\n")
        f.write("static const nr_ssb_delay_ce_bin_header_t U1_WIENER_DC_OAI_LITE_HDR = {\n")
        f.write(f"    0x{DCE_BIN_MAGIC:08X}u, {DCE_BIN_VERSION}u, {blob.size}u,\n")
        f.write(f"    {model.d_min}, {model.d_max}, {model.num_delays}u,\n")
        f.write(f"    {model.ops.r0}u, {model.ops.r1}u, {model.num_layers}u,\n")
        f.write(f"    {model.d_latent}u, {model.c_gate}u, {model.n_fft}u\n")
        f.write("};\n\n")
        f.write(f"static const float U1_WIENER_DC_OAI_LITE_WEIGHTS[{blob.size}] = {{\n")
        for i in range(0, blob.size, 8):
            chunk = ", ".join(f"{float(v):.8e}f" for v in blob[i : i + 8])
            sep = "," if (i + 8) < blob.size else ""
            f.write(f"    {chunk}{sep}\n")
        f.write("};\n\n#endif /* U1_WIENER_DC_OAI_LITE_H */\n")
    print(f"[Export] {hdr_path} ({hdr_path.stat().st_size / 1024:.1f} KB)")


# ---------------------------------------------------------------------------
# Pure-NumPy line-for-line mirror of c_port/src/nr_ssb_delay_ce.c
# ---------------------------------------------------------------------------


def _c_lrelu(x: np.ndarray, slope: float = 0.2) -> np.ndarray:
    return np.where(x >= 0.0, x, np.float32(slope) * x).astype(np.float32)


def _c_sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _c_softplus(x: float) -> float:
    if x > 20.0:
        return x
    if x < -20.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _c_ifft_unnorm(x: np.ndarray, n: int) -> np.ndarray:
    re = np.zeros(n, dtype=np.float32)
    im = np.zeros(n, dtype=np.float32)
    re[: len(x)] = x.real.astype(np.float32)
    im[: len(x)] = x.imag.astype(np.float32)
    # Bit-reversal
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]
    length = 2
    while length <= n:
        half = length >> 1
        ang = 2.0 * math.pi / length
        wlen_r = np.float32(math.cos(ang))
        wlen_i = np.float32(math.sin(ang))
        for i in range(0, n, length):
            wr = np.float32(1.0)
            wi = np.float32(0.0)
            for k in range(half):
                i1, i2 = i + k, i + k + half
                ur, ui = re[i1], im[i1]
                vr = np.float32(re[i2] * wr - im[i2] * wi)
                vi = np.float32(re[i2] * wi + im[i2] * wr)
                re[i1] = ur + vr
                im[i1] = ui + vi
                re[i2] = ur - vr
                im[i2] = ui - vi
                nwr = np.float32(wr * wlen_r - wi * wlen_i)
                nwi = np.float32(wr * wlen_i + wi * wlen_r)
                wr, wi = nwr, nwi
        length <<= 1
    return (re + 1j * im).astype(np.complex64)


def run_c_delay_ce_mirror_from_bin(bin_path: Path, rp_c: np.ndarray, pci: int) -> np.ndarray:
    """Parse exported .bin file and execute exact C11 math step-by-step (symbol-major complex64)."""
    raw = bin_path.read_bytes()
    magic, ver, n_floats, d_min, d_max, D, r0, r1, num_layers, C, G, n_fft = struct.unpack(HDR_FMT, raw[:48])
    assert magic == DCE_BIN_MAGIC and ver == DCE_BIN_VERSION
    assert d_max - d_min == D
    blob = np.frombuffer(raw[48:], dtype="<f4")
    assert blob.size == n_floats

    pos = 0

    def take(*shape: int) -> np.ndarray:
        nonlocal pos
        n = int(np.prod(shape))
        arr = blob[pos : pos + n].reshape(shape).copy()
        pos += n
        return arr

    def take_c(*shape: int) -> np.ndarray:
        r = take(*shape)
        i = take(*shape)
        return (r + 1j * i).astype(np.complex64)

    # Operators
    F0_adj = take_c(D, 60)
    F1_adj = take_c(D, 24)
    Q0_r = take_c(D, r0)
    lam0_r = take(r0)
    Q1_r = take_c(D, r1)
    lam1_r = take(r1)
    F_syn = take_c(4, 240, D)
    hann_win = take(60)

    # Global weights
    al0_w, al0_b = take(24, 12), take(24)
    al2_w, al2_b = take(2, 24), take(2)
    im0_w, im0_b = take(24, 12), take(24)
    im2_w, im2_b = take(2, 24), take(2)
    stem_wr, stem_wi = take(C, 6), take(C, 6)

    # RMS normalize
    p_sum = float(np.sum(rp_c.real**2 + rp_c.imag**2))
    rms = np.float32(math.sqrt(p_sum / 144.0 + 1e-12))
    rp_norm = (rp_c / rms).astype(np.complex64)

    # Noise tail (128-pt Hann IFFT)
    zw0 = _c_ifft_unnorm(rp_norm[:60] * hann_win, 128)
    zw2 = _c_ifft_unnorm(rp_norm[84:144] * hann_win, 128)
    n0 = float(np.mean(np.abs(zw0[45:110]) ** 2))
    n2 = float(np.mean(np.abs(zw2[45:110]) ** 2))
    noise_hat = max(0.5 * (n0 + n2), 1e-6)

    # 3-sym 5-omega 256-pt periodogram
    s1_pad = np.zeros(60, dtype=np.complex64)
    s1_pad[:12] = rp_norm[60:72]
    s1_pad[48:] = rp_norm[72:84]
    Z0 = _c_ifft_unnorm(rp_norm[:60], 256)
    Z1 = _c_ifft_unnorm(s1_pad, 256)
    Z2 = _c_ifft_unnorm(rp_norm[84:144], 256)

    om_rad = np.array([-16.0, -8.0, 0.0, 8.0, 16.0], dtype=np.float32) * np.float32(math.pi / 180.0)
    ph_grid = (np.cos(om_rad) + 1j * np.sin(om_rad)).astype(np.complex64)
    search_idx = np.concatenate([np.arange(239, 256), np.arange(0, 25)])
    p_sub = np.full(42, -1.0, dtype=np.float32)
    best_om = np.zeros(42, dtype=np.int32)
    for h in range(5):
        ph = ph_grid[h]
        z_sum = Z0[search_idx] * ph + Z1[search_idx] + Z2[search_idx] * np.conj(ph)
        pw = (z_sum.real**2 + z_sum.imag**2).astype(np.float32)
        better = pw > p_sub
        p_sub = np.where(better, pw, p_sub)
        best_om = np.where(better, h, best_om)

    best = int(np.argmax(p_sub))
    idx_b = int(search_idx[best])
    idx_m, idx_p = (idx_b - 1) & 255, (idx_b + 1) & 255
    wph = ph_grid[best_om[best]]
    y3 = []
    for ii in (idx_m, idx_b, idx_p):
        zs = Z0[ii] * wph + Z1[ii] + Z2[ii] * np.conj(wph)
        pw = float(zs.real**2 + zs.imag**2)
        y3.append(math.log(max(pw, 1e-12)))
    denom = min(y3[0] - 2.0 * y3[1] + y3[2], -1e-6)
    delta = max(min(0.5 * (y3[0] - y3[2]) / denom, 0.5), -0.5)
    tau_peak = (best - 17.0 + delta) * 0.5
    cross_pk = Z2[idx_b] * np.conj(Z0[idx_b])
    omega_t_peak = 0.5 * math.atan2(float(cross_pk.imag), float(cross_pk.real) + 1e-12)

    # 12-dim context
    p_tot = float(np.sum(p_sub))
    p_sum_s, p_mean_s = p_tot + 1e-6, p_tot / 42.0 + 1e-6
    pk_pow = 0.5 * (abs(Z0[idx_b]) ** 2 + abs(Z2[idx_b]) ** 2) + 1e-6
    peak_coh = min(max(abs(cross_pk) / pk_pow, 0.0), 1.0)
    bi = np.arange(42, dtype=np.float32)
    top3_e = float(np.sum(p_sub[np.abs(bi - best) <= 1.0]))
    neg_e = float(np.sum(p_sub[bi < 17.0]))
    w_p = p_sub / p_sum_s
    mean_pos = float(np.sum(w_p * bi))
    delay_spread = math.sqrt(max(float(np.sum(w_p * (bi - mean_pos) ** 2)), 0.0)) / 10.0

    segs = [rp_norm[:60], rp_norm[60:72], rp_norm[72:84], rp_norm[84:144]]
    cf_c = sum((s[1:] * np.conj(s[:-1])).sum() for s in segs)
    pf = 0.5 * sum((np.abs(s[1:]) ** 2 + np.abs(s[:-1]) ** 2).sum() for s in segs) + 1e-8
    lag4_cf = min(max(abs(cf_c) / float(pf), 0.0), 1.0)
    ct_c = (rp_norm[84:144] * np.conj(rp_norm[:60])).sum()
    pt = 0.5 * (np.abs(rp_norm[84:144]) ** 2 + np.abs(rp_norm[:60]) ** 2).sum() + 1e-8
    lag2_ct = min(max(abs(ct_c) / float(pt), 0.0), 1.0)

    ctx = np.array(
        [
            math.log(noise_hat + 1e-6),
            math.log(max(1.0 - noise_hat, 1e-4) / (noise_hat + 1e-6)),
            math.log(float(p_sub[best]) / p_mean_s + 1e-6),
            math.log(float(p_sub[best]) / (144.0 * noise_hat + 1e-6) + 1e-6),
            peak_coh,
            tau_peak / 8.0,
            omega_t_peak / 0.3,
            top3_e / p_sum_s,
            delay_spread,
            neg_e / p_sum_s,
            lag4_cf,
            lag2_ct,
        ],
        dtype=np.float32,
    )

    def mlp(x: np.ndarray, w0: np.ndarray, b0: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> np.ndarray:
        return _c_lrelu(w0 @ x + b0) @ w2.T + b2

    al_raw = mlp(ctx, al0_w, al0_b, al2_w, al2_b)
    tau_eff = _c_sigmoid(float(al_raw[0])) * tau_peak
    omega_eff = _c_sigmoid(float(al_raw[1])) * omega_t_peak

    k_rel_p = np.concatenate([4 * np.arange(60), 4 * np.concatenate([np.arange(12), np.arange(48, 60)]), 4 * np.arange(60)]).astype(np.float32)
    m_rel_p = np.concatenate([np.full(60, -1.0), np.zeros(24), np.full(60, 1.0)]).astype(np.float32)
    ph_in = (2.0 * math.pi / n_fft) * tau_eff * k_rel_p - omega_eff * m_rel_p
    rp_al = (rp_norm * (np.cos(ph_in) + 1j * np.sin(ph_in))).astype(np.complex64)

    g_mf = np.stack([F0_adj @ rp_al[:60], F1_adj @ rp_al[60:84], F0_adj @ rp_al[84:144]], axis=-1)
    eig_mf0 = Q0_r.conj().T @ g_mf[:, 0]
    eig_mf1 = Q1_r.conj().T @ g_mf[:, 1]
    eig_mf2 = Q0_r.conj().T @ g_mf[:, 2]

    init_raw = mlp(ctx, im0_w, im0_b, im2_w, im2_b)
    n_cl = max(noise_hat, 1e-4)
    mu0_i = _c_softplus(float(init_raw[0])) * n_cl + 1e-4
    mu1_i = _c_softplus(float(init_raw[1])) * n_cl + 1e-4
    g0_i = Q0_r @ (eig_mf0 / np.maximum(lam0_r + mu0_i, 1e-6))
    g2_i = Q0_r @ (eig_mf2 / np.maximum(lam0_r + mu0_i, 1e-6))
    s2_p = 0.5 * (g0_i + g2_i)
    g1_i = s2_p + Q1_r @ ((eig_mf1 - lam1_r * (Q1_r.conj().T @ s2_p)) / np.maximum(lam1_r + mu1_i, 1e-6))
    g_cur = np.stack([g0_i, g1_i, g2_i], axis=-1).astype(np.complex64)

    stem_w = (stem_wr + 1j * stem_wi).astype(np.complex64)
    Z_cur = (stem_w @ np.concatenate([g_mf, g_cur], axis=-1).T).astype(np.complex64)  # (C, D)

    def c_dw(x: np.ndarray, wr: np.ndarray, wi: np.ndarray, dil: int) -> np.ndarray:
        out = np.zeros_like(x)
        pad = 2 * dil
        for c in range(C):
            wc = (wr[c, 0] + 1j * wi[c, 0]).astype(np.complex64)
            for d in range(D):
                acc = np.complex64(0.0)
                for k in range(5):
                    s = d + k * dil - pad
                    if 0 <= s < D:
                        acc += wc[k] * x[c, s]
                out[c, d] = acc
        return out

    def r_dw(x: np.ndarray, w: np.ndarray, b: np.ndarray, ksz: int, dil: int) -> np.ndarray:
        out = np.zeros_like(x)
        pad = dil * (ksz - 1) // 2
        for g in range(G):
            for d in range(D):
                acc = b[g]
                for k in range(ksz):
                    s = d + k * dil - pad
                    if 0 <= s < D:
                        acc += w[g, 0, k] * x[g, s]
                out[g, d] = acc
        return out

    for _ in range(num_layers):
        mu0_w, mu0_b = take(24, 12), take(24)
        mu2_w, mu2_b = take(3, 24), take(3)
        in_wr, in_wi = take(C, 9), take(C, 9)
        dw1_wr, dw1_wi = take(C, 1, 5), take(C, 1, 5)
        dw2_wr, dw2_wi = take(C, 1, 5), take(C, 1, 5)
        pw_wr, pw_wi = take(C, C), take(C, C)
        inv_ch = 38 + C
        gi_w, gi_b = take(G, inv_ch, 1).squeeze(-1), take(G)
        gd1_w, gd1_b = take(G, 1, 5), take(G)
        gp1_w, gp1_b = take(G, G, 1).squeeze(-1), take(G)
        gd2_w, gd2_b = take(G, 1, 3), take(G)
        gp2_w, gp2_b = take(G, 2 * G, 1).squeeze(-1), take(G)
        go_w, go_b = take(2 * C + 6, G, 1).squeeze(-1), take(2 * C + 6)
        out_wr, out_wi = take(3, C), take(3, C)

        mr = mlp(ctx, mu0_w, mu0_b, mu2_w, mu2_b)
        mu0 = _c_softplus(float(mr[0])) * n_cl + 1e-4
        mu1 = _c_softplus(float(mr[1])) * n_cl + 1e-4
        bl = _c_sigmoid(float(mr[2]))

        r0e = eig_mf0 - lam0_r * (Q0_r.conj().T @ g_cur[:, 0])
        u0 = Q0_r @ r0e
        g0_dc = g_cur[:, 0] + Q0_r @ (r0e / np.maximum(lam0_r + mu0, 1e-6))
        r2e = eig_mf2 - lam0_r * (Q0_r.conj().T @ g_cur[:, 2])
        u2 = Q0_r @ r2e
        g2_dc = g_cur[:, 2] + Q0_r @ (r2e / np.maximum(lam0_r + mu0, 1e-6))
        r1e = eig_mf1 - lam1_r * (Q1_r.conj().T @ g_cur[:, 1])
        u1 = Q1_r @ r1e
        sp = (1.0 - bl) * g_cur[:, 1] + bl * (0.5 * (g0_dc + g2_dc))
        g1_dc = sp + Q1_r @ ((eig_mf1 - lam1_r * (Q1_r.conj().T @ sp)) / np.maximum(lam1_r + mu1, 1e-6))
        g_dc = np.stack([g0_dc, g1_dc, g2_dc], axis=-1).astype(np.complex64)
        u = np.stack([u0, u1, u2], axis=-1).astype(np.complex64)

        Z_in = Z_cur + ((in_wr + 1j * in_wi) @ np.concatenate([g_cur, g_dc, u], axis=-1).T).astype(np.complex64)
        rms_z = np.sqrt(np.mean(Z_in.real**2 + Z_in.imag**2, axis=0, keepdims=True) + 1e-6)
        Z_n = (Z_in / rms_z).astype(np.complex64)
        Z_conv = c_dw(Z_n, dw1_wr, dw1_wi, 1) + c_dw(Z_n, dw2_wr, dw2_wi, 2)
        Z_mix = ((pw_wr + 1j * pw_wi) @ Z_conv).astype(np.complex64)

        mag_g, mag_d, mag_u = np.abs(g_cur).T, np.abs(g_dc).T, np.abs(u).T
        log_d = np.log(mag_d + 1e-4)
        c20 = g_dc[:, 2] * np.conj(g_dc[:, 0])
        c10 = g_dc[:, 1] * np.conj(g_dc[:, 0])
        c21 = g_dc[:, 2] * np.conj(g_dc[:, 1])
        pw02 = 0.5 * (mag_d[0] ** 2 + mag_d[2] ** 2) + 1e-4
        pw01 = 0.5 * (mag_d[0] ** 2 + mag_d[1] ** 2) + 1e-4
        pw12 = 0.5 * (mag_d[1] ** 2 + mag_d[2] ** 2) + 1e-4
        rc = np.stack([c20.real, c20.imag, c10.real, c10.imag, c21.real, c21.imag], axis=0)
        nc = np.stack([c20.real / pw02, c20.imag / pw02, c10.real / pw01, c10.imag / pw01, c21.real / pw12, c21.imag / pw12], axis=0)
        adj = np.zeros(D, dtype=np.complex64)
        adj[:-1] = 0.5 * (g_dc[1:, 0] * np.conj(g_dc[:-1, 0]) + g_dc[1:, 2] * np.conj(g_dc[:-1, 2]))
        adj_ri = np.stack([adj.real, adj.imag], axis=0)
        inv = np.concatenate([mag_g, mag_d, mag_u, log_d, rc, nc, adj_ri, np.abs(Z_in), np.repeat(ctx[:, None], D, axis=1)], axis=0).astype(np.float32)

        h = _c_lrelu(gi_w @ inv + gi_b[:, None])
        h = h + _c_lrelu(gp1_w @ r_dw(h, gd1_w, gd1_b, 5, 1) + gp1_b[:, None])
        h2 = r_dw(h, gd2_w, gd2_b, 3, 2)
        h_pool = np.repeat(np.mean(h2, axis=1, keepdims=True), D, axis=1)
        h = h + _c_lrelu(gp2_w @ np.concatenate([h2, h_pool], axis=0) + gp2_b[:, None])
        gout = go_w @ h + go_b[:, None]

        wz = (1.0 + np.tanh(gout[:C]) + 1j * 0.5 * np.tanh(gout[C : 2 * C])).astype(np.complex64)
        Z_cur = (Z_in + wz * Z_mix).astype(np.complex64)
        s_gate = (1.0 + 0.5 * np.tanh(gout[2 * C : 2 * C + 3]).T + 1j * 0.25 * np.tanh(gout[2 * C + 3 : 2 * C + 6]).T).astype(np.complex64)
        delta_g = ((out_wr + 1j * out_wi) @ Z_cur).T.astype(np.complex64)
        g_cur = (g_dc * s_gate + delta_g).astype(np.complex64)

    assert pos == blob.size, f"Unconsumed floats: {pos} != {blob.size}"

    v = pci % 4
    H_d = (F_syn[v] @ g_cur).astype(np.complex64)  # (240, 3)
    k_rel = (np.arange(240, dtype=np.float32) - float(v))[:, None]
    m_rel = np.array([-1.0, 0.0, 1.0], dtype=np.float32)[None, :]
    ph_out = (-2.0 * math.pi / n_fft) * tau_eff * k_rel + omega_eff * m_rel
    H_pred = H_d * (np.cos(ph_out) + 1j * np.sin(ph_out)).astype(np.complex64) * rms
    # Symbol-major (3, 240) -> (720,)
    return H_pred.T.reshape(-1)


def main() -> None:
    seed_everything(42)
    ckpt_path = _REPO_ROOT / "models" / "u1_wiener_dc_oai_lite.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DelayDomainCEModel(**ck["cfg"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    blob = pack_delay_ce_blob(model)
    bin_path = _REPO_ROOT / "c_port" / "weights" / "u1_wiener_dc_oai_lite.bin"
    hdr_path = _REPO_ROOT / "c_port" / "weights" / "u1_wiener_dc_oai_lite.h"
    write_bin_and_header(model, blob, bin_path, hdr_path)

    # Generate 16 golden test cases spanning TDL-B/D, v=0..3, SNRs -8..20 dB
    data_root = _REPO_ROOT / "data" / "processed"
    ds_cache = {}
    for sc in ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]:
        ds = torch.load(data_root / f"{sc}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)
        ds_cache[sc] = sp.test

    case_specs = [
        ("tdl_b_usrp_n78_step1", -8.0, 0),
        ("tdl_b_usrp_n78_step1", -6.0, 1),
        ("tdl_b_usrp_n78_step1", -4.0, 2),
        ("tdl_b_usrp_n78_step1", -2.0, 3),
        ("tdl_b_usrp_n78_step1", 0.0, 4),
        ("tdl_b_usrp_n78_step1", 5.0, 5),
        ("tdl_b_usrp_n78_step1", 10.0, 6),
        ("tdl_b_usrp_n78_step1", 20.0, 7),
        ("tdl_d_usrp_n78_step1", -8.0, 0),
        ("tdl_d_usrp_n78_step1", -6.0, 1),
        ("tdl_d_usrp_n78_step1", -4.0, 2),
        ("tdl_d_usrp_n78_step1", -2.0, 3),
        ("tdl_d_usrp_n78_step1", 0.0, 4),
        ("tdl_d_usrp_n78_step1", 5.0, 5),
        ("tdl_d_usrp_n78_step1", 10.0, 6),
        ("tdl_d_usrp_n78_step1", 20.0, 7),
    ]

    golden_recs: list[bytes] = []
    max_abs_err = 0.0
    sq_err = 0.0
    sq_ref = 0.0

    for idx_case, (sc, snr_db, sample_i) in enumerate(case_specs):
        H_te = ds_cache[sc]["H"][sample_i : sample_i + 1]
        pci_te = ds_cache[sc]["pci"][sample_i : sample_i + 1]
        rp, h_true, _ = generate_noisy_pilots_multi_pci(
            H_te, pci_te, snr_db, seed=99100 + idx_case, device=torch.device("cpu")
        )
        with torch.no_grad():
            h_pt = model(rp, pci_te)[0].numpy()

        rp_np = rp[0].numpy()
        pci_int = int(pci_te[0].item())
        h_c = run_c_delay_ce_mirror_from_bin(bin_path, rp_np, pci_int)
        diff = h_c - h_pt
        max_abs_err = max(max_abs_err, float(np.max(np.abs(np.concatenate([diff.real, diff.imag])))))
        sq_err += float(np.sum(diff.real**2 + diff.imag**2))
        sq_ref += float(np.sum(h_pt.real**2 + h_pt.imag**2))

        h_true_np = h_true[0].numpy()
        rec = struct.pack("<IIf", pci_int, idx_case % 8, float(snr_db))
        for arr in [rp_np.real, rp_np.imag, h_pt.real, h_pt.imag, h_true_np.real, h_true_np.imag]:
            rec += arr.astype("<f4").tobytes()
        golden_recs.append(rec)

    # Check 4096x scale equivariance and U(1) phase equivariance on C-mirror
    rp0 = generate_noisy_pilots_multi_pci(
        ds_cache["tdl_d_usrp_n78_step1"]["H"][:1],
        ds_cache["tdl_d_usrp_n78_step1"]["pci"][:1],
        0.0,
        seed=99199,
        device=torch.device("cpu"),
    )[0][0].numpy()
    pci0 = int(ds_cache["tdl_d_usrp_n78_step1"]["pci"][0].item())
    base_c = run_c_delay_ce_mirror_from_bin(bin_path, rp0, pci0)
    scaled_c = run_c_delay_ce_mirror_from_bin(bin_path, rp0 * np.float32(4096.0), pci0)
    scale_err = float(np.max(np.abs(scaled_c / np.float32(4096.0) - base_c)))
    rot = np.complex64(math.cos(1.2345) + 1j * math.sin(1.2345))
    u1_c = run_c_delay_ce_mirror_from_bin(bin_path, rp0 * rot, pci0)
    u1_err = float(np.max(np.abs(u1_c - base_c * rot)))

    gold_path = _REPO_ROOT / "c_port" / "tests" / "golden_delay_ce_vectors.bin"
    with open(gold_path, "wb") as f:
        f.write(struct.pack("<II", DCE_GOLDEN_MAGIC, len(golden_recs)))
        for rec in golden_recs:
            f.write(rec)

    rel_db = 10.0 * math.log10((sq_err + 1e-24) / (sq_ref + 1e-24))
    print(f"[Export] {gold_path} ({len(golden_recs)} cases, {gold_path.stat().st_size / 1024:.1f} KB)")
    print(f"[Verify] C-mirror vs PyTorch: max_abs_err={max_abs_err:.3e} | rel_diff={rel_db:.2f} dB")
    print(f"[Verify] C-mirror 4096x scale_err={scale_err:.3e} | U(1) u1_err={u1_err:.3e}")
    assert max_abs_err < 1e-4, f"Golden parity exceeded 1e-4: {max_abs_err}"
    assert rel_db < -75.0, f"Relative error exceeded -75 dB: {rel_db}"
    assert scale_err < 1e-4, f"Scale equivariance exceeded 1e-4: {scale_err}"
    assert u1_err < 1e-4, f"U(1) equivariance exceeded 1e-4: {u1_err}"
    print("[PASS] ALL C11 EXPORT & PURE-NUMPY C-MIRROR VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
