from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable

import torch

if TYPE_CHECKING:
    from src.standard.ssb import SSBGridSpec

Q14_SCALE: int = 16384

DEFAULT_OAI_FILT8_COEFFS: dict[str, list[float]] = {
    "filt8_l0": [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "filt8_m0": [0.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0],
    "filt8_r0": [0.0, 0.5, 1.0, 1.5, 0.0, 0.0, 0.0, 0.0],
    "filt8_mm0": [0.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0],
    "filt8_mr0": [0.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.0, -0.5],
}


def quantize_q14(w: torch.Tensor) -> torch.Tensor:
    """Quantize floating-point weights to Q14 fixed-point (1/16384 step)."""
    return torch.round(w * float(Q14_SCALE)) / float(Q14_SCALE)


def _solve_lmmse_filter(
    R_hhp: torch.Tensor,
    R_hphp: torch.Tensor,
    sigma2: float,
) -> torch.Tensor:
    """Solve W = R_hhp @ (R_hphp + sigma2 * I)^{-1} in complex128, returning complex64."""
    L = R_hphp.shape[0]
    reg = max(float(sigma2), 1e-12)
    A = R_hphp + reg * torch.eye(L, dtype=torch.complex128, device=R_hphp.device)
    # Solve A.T @ W.T = R_hhp.T -> W.T = solve(A.T, R_hhp.T)
    W_t = torch.linalg.solve(A.T, R_hhp.T)
    return W_t.T.to(torch.complex64)


class LSChannelEstimator:
    """Exact per-symbol 1D linear frequency interpolation from de-rotated DM-RS pilots."""

    def __init__(
        self,
        spec: SSBGridSpec,
        boundary_mode: str = "hold",
        use_q14: bool = False,
    ) -> None:
        if boundary_mode not in ("hold", "extrap"):
            raise ValueError(
                f"boundary_mode must be 'hold' or 'extrap', got {boundary_mode!r}"
            )
        self.spec = spec
        self.boundary_mode = boundary_mode
        self.use_q14 = bool(use_q14)
        N = spec.n_subcarriers
        M = spec.n_symbols
        L = spec.num_pilots

        W_ls = torch.zeros((N * M, L), dtype=torch.float32)

        col_offset = 0
        first_pilot_sym: int | None = None
        for m_rel, p_k_tensor in enumerate(spec.pilot_subcarriers_per_symbol):
            p_k = p_k_tensor.tolist()
            L_m = len(p_k)
            if L_m == 0:
                continue
            if first_pilot_sym is None:
                first_pilot_sym = m_rel

            p_cols = list(range(col_offset, col_offset + L_m))
            for k in range(N):
                row = k + N * m_rel
                if k < p_k[0]:
                    if boundary_mode == "extrap" and L_m >= 2:
                        k0, k1 = p_k[0], p_k[1]
                        alpha = float(k - k0) / float(k1 - k0)
                        W_ls[row, p_cols[0]] = 1.0 - alpha
                        W_ls[row, p_cols[1]] = alpha
                    else:
                        W_ls[row, p_cols[0]] = 1.0
                elif k == p_k[0]:
                    W_ls[row, p_cols[0]] = 1.0
                elif k > p_k[-1]:
                    if boundary_mode == "extrap" and L_m >= 2:
                        k0, k1 = p_k[-2], p_k[-1]
                        alpha = float(k - k0) / float(k1 - k0)
                        W_ls[row, p_cols[-2]] = 1.0 - alpha
                        W_ls[row, p_cols[-1]] = alpha
                    else:
                        W_ls[row, p_cols[-1]] = 1.0
                elif k == p_k[-1]:
                    W_ls[row, p_cols[-1]] = 1.0
                else:
                    # Find bracket p_k[i] <= k <= p_k[i+1]
                    for i in range(L_m - 1):
                        k0, k1 = p_k[i], p_k[i + 1]
                        if k0 <= k <= k1:
                            if k1 == k0:
                                W_ls[row, p_cols[i]] = 1.0
                            else:
                                alpha = float(k - k0) / float(k1 - k0)
                                W_ls[row, p_cols[i]] = 1.0 - alpha
                                W_ls[row, p_cols[i + 1]] = alpha
                            break
            col_offset += L_m

        if spec.grid_mode == "full_ssb" and first_pilot_sym is not None:
            # Copy SSB symbol 1 (m_rel=1) interpolation weights to pilotless SSB symbol 0 (m_rel=0)
            W_ls[0:N, :] = W_ls[N : 2 * N, :]

        if self.use_q14:
            W_ls = quantize_q14(W_ls)

        self.W_ls = W_ls.to(dtype=torch.complex64, device=spec.device)

    def get_filter(self) -> torch.Tensor:
        return self.W_ls

    def estimate(self, r_p: torch.Tensor) -> torch.Tensor:
        W = self.W_ls.to(r_p.device)
        return r_p.to(torch.complex64) @ W.T


class OAIFilt8FIREstimator:
    """Fixed-weight OAI-style 8-tap FIR channel estimator on de-rotated SSB DM-RS pilots."""

    def __init__(
        self,
        spec: SSBGridSpec,
        coeffs: dict[str, list[float]] | None = None,
        use_q14: bool = True,
    ) -> None:
        self.spec = spec
        self.use_q14 = bool(use_q14)
        table = DEFAULT_OAI_FILT8_COEFFS if coeffs is None else coeffs
        self.coeffs = {k: list(v) for k, v in table.items()}

        f_l0 = torch.tensor(self.coeffs["filt8_l0"], dtype=torch.float32)
        f_m0 = torch.tensor(self.coeffs["filt8_m0"], dtype=torch.float32)
        f_r0 = torch.tensor(self.coeffs["filt8_r0"], dtype=torch.float32)
        f_mm0 = torch.tensor(self.coeffs["filt8_mm0"], dtype=torch.float32)
        f_mr0 = torch.tensor(self.coeffs["filt8_mr0"], dtype=torch.float32)

        if self.use_q14:
            f_l0 = quantize_q14(f_l0)
            f_m0 = quantize_q14(f_m0)
            f_r0 = quantize_q14(f_r0)
            f_mm0 = quantize_q14(f_mm0)
            f_mr0 = quantize_q14(f_mr0)

        N = spec.n_subcarriers
        M = spec.n_symbols
        L = spec.num_pilots
        W = torch.zeros((N * M, L), dtype=torch.float32)

        def _split_contiguous_segments(p_k: list[int]) -> list[list[int]]:
            segs: list[list[int]] = []
            cur = [0]
            for idx in range(1, len(p_k)):
                if p_k[idx] - p_k[idx - 1] <= 4:
                    cur.append(idx)
                else:
                    segs.append(cur)
                    cur = [idx]
            segs.append(cur)
            return segs

        col_offset = 0
        first_pilot_sym: int | None = None
        for m_rel, p_k_tensor in enumerate(spec.pilot_subcarriers_per_symbol):
            p_k = p_k_tensor.tolist()
            L_m = len(p_k)
            if L_m == 0:
                continue
            if first_pilot_sym is None:
                first_pilot_sym = m_rel

            segs = _split_contiguous_segments(p_k)
            row_base = N * m_rel

            for seg in segs:
                seg_len = len(seg)
                k_first = p_k[seg[0]]
                k_last = p_k[seg[-1]]
                seg_lo = 0 if k_first < 4 else k_first - (k_first % 4)
                seg_hi = N - 1 if k_last >= N - 4 else k_last + (3 - (k_last % 4))

                W_seg = torch.zeros((N, L), dtype=torch.float32)
                for s_i, local_idx in enumerate(seg):
                    col = col_offset + local_idx
                    k_p = p_k[local_idx]
                    if s_i == 0:
                        kern = f_l0
                        anchor = 0
                    elif s_i == seg_len - 1:
                        kern = f_r0
                        anchor = 2
                    elif s_i == seg_len - 2:
                        kern = f_mr0
                        anchor = 4
                    elif s_i % 2 == 0:
                        kern = f_mm0
                        anchor = 4
                    else:
                        kern = f_m0
                        anchor = 2

                    for t_idx in range(len(kern)):
                        val = float(kern[t_idx].item())
                        if val == 0.0:
                            continue
                        k_target = k_p + (t_idx - anchor) * 2
                        if seg_lo <= k_target <= seg_hi:
                            W_seg[k_target, col] += val

                populated = [
                    k for k in range(seg_lo, seg_hi + 1) if W_seg[k].abs().sum().item() > 0.0
                ]
                for k in range(seg_lo, seg_hi + 1):
                    if W_seg[k].abs().sum().item() > 0.0:
                        continue
                    if k < populated[0]:
                        W_seg[k] = W_seg[populated[0]]
                    elif k > populated[-1]:
                        W_seg[k] = W_seg[populated[-1]]
                    else:
                        for j in range(len(populated) - 1):
                            a, b = populated[j], populated[j + 1]
                            if a < k < b:
                                alpha = float(k - a) / float(b - a)
                                W_seg[k] = (1.0 - alpha) * W_seg[a] + alpha * W_seg[b]
                                break

                W[row_base + seg_lo : row_base + seg_hi + 1] = W_seg[seg_lo : seg_hi + 1]

            # Fill SSS gap (k=48..191) on Symbol 2 linearly between adjacent pilot anchors
            if len(segs) == 2:
                k_l = p_k[segs[0][-1]]
                k_r = p_k[segs[1][0]]
                for k in range(48, 192):
                    alpha = float(k - k_l) / float(k_r - k_l)
                    W[row_base + k] = (1.0 - alpha) * W[row_base + k_l] + alpha * W[row_base + k_r]

            col_offset += L_m

        if spec.grid_mode == "full_ssb" and first_pilot_sym is not None:
            W[0:N, :] = W[N : 2 * N, :]

        if self.use_q14:
            W = quantize_q14(W)

        self.W_fir = W.to(dtype=torch.complex64, device=spec.device)

    def get_filter(self) -> torch.Tensor:
        return self.W_fir

    def estimate(self, r_p: torch.Tensor) -> torch.Tensor:
        W = self.W_fir.to(r_p.device)
        return r_p.to(torch.complex64) @ W.T


class PluginLMMSE2DEstimator:
    """2D-LMMSE estimator using uncentered sample second moments from training channels."""

    def __init__(self) -> None:
        self.R_hhp: torch.Tensor | None = None
        self.R_hphp: torch.Tensor | None = None

    def fit(
        self,
        H_train_vec: torch.Tensor,
        pilot_flat_indices: torch.Tensor,
    ) -> PluginLMMSE2DEstimator:
        K = H_train_vec.shape[0]
        p_idx = pilot_flat_indices.to(H_train_vec.device)
        H_128 = H_train_vec.to(torch.complex128)
        Hp_128 = H_128[:, p_idx]

        R_hhp = (H_128.T @ Hp_128.conj()) / float(K)
        R_hphp = (Hp_128.T @ Hp_128.conj()) / float(K)
        R_hphp = 0.5 * (R_hphp + R_hphp.conj().T)

        self.R_hhp = R_hhp
        self.R_hphp = R_hphp
        return self

    def get_filter(self, sigma2: float) -> torch.Tensor:
        if self.R_hhp is None or self.R_hphp is None:
            raise RuntimeError("PluginLMMSE2DEstimator must be fitted before calling get_filter().")
        return _solve_lmmse_filter(self.R_hhp, self.R_hphp, sigma2)

    def estimate(self, r_p: torch.Tensor, sigma2: float) -> torch.Tensor:
        W = self.get_filter(sigma2).to(r_p.device)
        return r_p.to(torch.complex64) @ W.T


class NominalMismatchedLMMSE2DEstimator:
    """2D-LMMSE estimator using analytic uniform-PDP x Jakes Kronecker prior."""

    def __init__(
        self,
        spec: SSBGridSpec,
        scs_hz: float = 30e3,
        tau_max: float = 2.34e-6,
        fd_nom: float = 50.0,
    ) -> None:
        self.spec = spec
        N = spec.n_subcarriers
        M = spec.n_symbols
        dev = spec.device

        T_sym = 1.0 / ((scs_hz / 15e3) * 14.0 / 1e-3)

        # Frequency correlation: R_f[k1, k2] = sinc(dk * df * tau_max) * exp(-j * pi * dk * df * tau_max)
        k_idx = torch.arange(N, dtype=torch.float64, device=dev)
        dk = k_idx[:, None] - k_idx[None, :]
        arg_f = dk * scs_hz * tau_max
        R_f = torch.sinc(arg_f).to(torch.complex128) * torch.exp(-1j * math.pi * arg_f)

        # Temporal correlation: R_t[m1, m2] = J0(2 * pi * fd_nom * dm * T_sym)
        m_idx = torch.arange(M, dtype=torch.float64, device=dev)
        dm = m_idx[:, None] - m_idx[None, :]
        R_t = torch.special.bessel_j0(2.0 * math.pi * fd_nom * dm * T_sym).to(torch.complex128)

        # Column-major vec(H) has time as outer index and frequency as inner index
        R_nom = torch.kron(R_t, R_f)

        p_idx = spec.pilot_flat_indices.to(dev)
        self.R_hhp = R_nom[:, p_idx]
        R_hphp = R_nom[p_idx[:, None], p_idx[None, :]]
        self.R_hphp = 0.5 * (R_hphp + R_hphp.conj().T)

    def get_filter(self, sigma2: float) -> torch.Tensor:
        return _solve_lmmse_filter(self.R_hhp, self.R_hphp, sigma2)

    def estimate(self, r_p: torch.Tensor, sigma2: float) -> torch.Tensor:
        W = self.get_filter(sigma2).to(r_p.device)
        return r_p.to(torch.complex64) @ W.T


class PluginLMMSE1DEstimator:
    """Per-symbol 1D-LMMSE estimator using sample frequency covariance R_f."""

    def __init__(self) -> None:
        self.R_f: torch.Tensor | None = None
        self.spec: SSBGridSpec | None = None

    def fit(self, H_train_grid: torch.Tensor, spec: SSBGridSpec) -> PluginLMMSE1DEstimator:
        K, N, M = H_train_grid.shape
        H_flat = H_train_grid.permute(0, 2, 1).reshape(K * M, N).to(torch.complex128)
        R_f = (H_flat.T @ H_flat.conj()) / float(K * M)
        self.R_f = 0.5 * (R_f + R_f.conj().T)
        self.spec = spec
        return self

    def get_filter(self, sigma2: float) -> torch.Tensor:
        if self.R_f is None or self.spec is None:
            raise RuntimeError("PluginLMMSE1DEstimator must be fitted before calling get_filter().")
        N = self.spec.n_subcarriers
        M = self.spec.n_symbols
        L = self.spec.num_pilots
        dev = self.R_f.device

        W = torch.zeros((N * M, L), dtype=torch.complex64, device=dev)
        col_offset = 0
        first_pilot_sym: int | None = None

        for m_rel, p_k_tensor in enumerate(self.spec.pilot_subcarriers_per_symbol):
            L_m = int(p_k_tensor.numel())
            if L_m == 0:
                continue
            if first_pilot_sym is None:
                first_pilot_sym = m_rel
            p_k = p_k_tensor.to(dev)
            R_hhp_m = self.R_f[:, p_k]
            R_hphp_m = self.R_f[p_k[:, None], p_k[None, :]]
            W_m = _solve_lmmse_filter(R_hhp_m, R_hphp_m, sigma2)
            W[m_rel * N : (m_rel + 1) * N, col_offset : col_offset + L_m] = W_m
            col_offset += L_m

        if self.spec.grid_mode == "full_ssb" and first_pilot_sym is not None:
            W[0:N, :] = W[N : 2 * N, :]

        return W

    def estimate(self, r_p: torch.Tensor, sigma2: float) -> torch.Tensor:
        W = self.get_filter(sigma2).to(r_p.device)
        return r_p.to(torch.complex64) @ W.T


class OracleLMMSEEstimator:
    """Lower-bound Reference ONLY (requires true test channels; not a practical estimator)."""

    is_oracle_reference: bool = True

    @staticmethod
    def estimate_test_population_oracle(
        H_test_vec: torch.Tensor,
        r_p_test: torch.Tensor,
        pilot_flat_indices: torch.Tensor,
        sigma2: float,
    ) -> torch.Tensor:
        est = PluginLMMSE2DEstimator().fit(H_test_vec, pilot_flat_indices)
        return est.estimate(r_p_test, sigma2)

    @staticmethod
    def estimate_per_frame_oracle(
        H_test_vec: torch.Tensor,
        r_p_test: torch.Tensor,
        pilot_flat_indices: torch.Tensor,
        sigma2: float,
    ) -> torch.Tensor:
        """Per-frame rank-1 Oracle LMMSE filter W*(t) = h(t) h_p(t)^H / (||h_p(t)||_2^2 + sigma2).

        Implements IEEE TWC 2026 Eq. (44) using the Sherman-Morrison rank-1 inverse identity.
        """
        p_idx = pilot_flat_indices.to(H_test_vec.device)
        H_128 = H_test_vec.to(torch.complex128)
        Hp_128 = H_128[:, p_idx]
        rp_128 = r_p_test.to(device=H_test_vec.device, dtype=torch.complex128)

        # (sum_l conj(h_p[t,l]) * r_p[t,l]) / (||h_p[t]||^2 + sigma2) * h(t)
        num = torch.sum(Hp_128.conj() * rp_128, dim=-1, keepdim=True)
        denom = torch.sum(Hp_128.real ** 2 + Hp_128.imag ** 2, dim=-1, keepdim=True) + max(float(sigma2), 1e-12)
        alpha = num / denom
        return (alpha * H_128).to(torch.complex64)

    @staticmethod
    def estimate_per_frame_oracle_multi_pci(
        H_test_vec: torch.Tensor,
        r_p_test: torch.Tensor,
        pci: torch.Tensor | int,
        sigma2: float,
        grid_mode: str = "pbch_symbols",
    ) -> torch.Tensor:
        """Per-frame rank-1 Oracle LMMSE supporting mixed PCI shifts v = PCI % 4."""
        from src.standard.ssb import SSBGridSpec

        dev = H_test_vec.device
        if isinstance(pci, int):
            spec = SSBGridSpec(pci=pci % 4, grid_mode=grid_mode, device=str(dev))
            return OracleLMMSEEstimator.estimate_per_frame_oracle(
                H_test_vec, r_p_test, spec.pilot_flat_indices, sigma2
            )

        pci_v = (pci.to(device=dev, dtype=torch.long).reshape(-1)) % 4
        B = int(H_test_vec.shape[0])
        if pci_v.shape[0] != B:
            raise ValueError(f"pci length ({pci_v.shape[0]}) must match batch size B={B}.")

        out = torch.empty_like(H_test_vec, dtype=torch.complex64, device=dev)
        for v in range(4):
            idx = torch.nonzero(pci_v == v, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            spec = SSBGridSpec(pci=v, grid_mode=grid_mode, device=str(dev))
            out[idx] = OracleLMMSEEstimator.estimate_per_frame_oracle(
                H_test_vec[idx], r_p_test[idx], spec.pilot_flat_indices, sigma2
            )
        return out

    @staticmethod
    def theoretical_per_frame_oracle_nmse_multi_pci(
        H_test_vec: torch.Tensor,
        pci: torch.Tensor | int,
        sigma2: float,
        grid_mode: str = "pbch_symbols",
    ) -> dict[str, float]:
        """Exact closed-form noise-averaged Per-Frame Rank-1 Oracle NMSE (IEEE TWC 2026 Eq. 45).

        For each frame t:
            J_t(W*(t)) = sigma2 * ||h(t)||_2^2 / (||h_p(t)||_2^2 + sigma2)
        Returns full-grid and PBCH-432 theoretical NMSE (linear and dB).
        """
        from src.standard.pbch import extract_pbch_re_multi_pci
        from src.standard.ssb import SSBGridSpec

        dev = H_test_vec.device
        H_128 = H_test_vec.to(torch.complex128)
        B = int(H_128.shape[0])
        reg = max(float(sigma2), 1e-12)

        if isinstance(pci, int):
            pci_t = torch.full((B,), int(pci), dtype=torch.long, device=dev)
        else:
            pci_t = pci.to(device=dev, dtype=torch.long).reshape(-1)
        pci_v = pci_t % 4

        hp_pow = torch.empty((B,), dtype=torch.float64, device=dev)
        for v in range(4):
            idx = torch.nonzero(pci_v == v, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            spec = SSBGridSpec(pci=v, grid_mode=grid_mode, device=str(dev))
            Hp_v = H_128[idx][:, spec.pilot_flat_indices.to(dev)]
            hp_pow[idx] = torch.sum(Hp_v.real ** 2 + Hp_v.imag ** 2, dim=-1)

        scale = reg / (hp_pow + reg)
        h_full_pow = torch.sum(H_128.real ** 2 + H_128.imag ** 2, dim=-1)
        nmse_full = float((torch.sum(scale * h_full_pow) / torch.sum(h_full_pow)).item())

        h_pbch = extract_pbch_re_multi_pci(H_test_vec.to(torch.complex64), pci=pci_t, grid_mode=grid_mode).to(torch.complex128)
        h_pbch_pow = torch.sum(h_pbch.real ** 2 + h_pbch.imag ** 2, dim=-1)
        nmse_pbch = float((torch.sum(scale * h_pbch_pow) / torch.sum(h_pbch_pow)).item())

        return {
            "nmse_full": nmse_full,
            "nmse_full_db": 10.0 * math.log10(max(nmse_full, 1e-30)),
            "nmse_pbch": nmse_pbch,
            "nmse_pbch_db": 10.0 * math.log10(max(nmse_pbch, 1e-30)),
        }


class Empirical2DLMMSELowerBound:
    """Empirical population 2D-LMMSE lower-bound reference supporting arbitrary v = PCI % 4.

    Computes the full ``(NM, NM)`` uncentered second-moment covariance ``R_hh`` over an
    ensemble of true effective channels and slices the exact 2D-LMMSE filter
    ``W_v(sigma2) = R_hh[:, P_v] (R_hh[P_v, P_v] + sigma2 * I)^{-1}`` for any DM-RS
    frequency shift ``v = PCI % 4 in {0, 1, 2, 3}``.
    """

    is_oracle_reference: bool = True

    def __init__(self, grid_mode: str = "pbch_symbols") -> None:
        self.grid_mode = grid_mode
        self.R_hh: torch.Tensor | None = None
        self._specs_by_v: dict[int, SSBGridSpec] = {}

    def _get_spec(self, v: int, device: torch.device) -> SSBGridSpec:
        if v not in self._specs_by_v:
            from src.standard.ssb import SSBGridSpec

            self._specs_by_v[v] = SSBGridSpec(pci=v, grid_mode=self.grid_mode, device=str(device))
        return self._specs_by_v[v]

    def fit(self, H_vec: torch.Tensor) -> Empirical2DLMMSELowerBound:
        """Estimate full ``(NM, NM)`` uncentered second-moment matrix in ``complex128``."""
        K = int(H_vec.shape[0])
        if K <= 0:
            raise ValueError("H_vec must contain at least one sample.")
        H_128 = H_vec.to(torch.complex128)
        R_hh = (H_128.T @ H_128.conj()) / float(K)
        self.R_hh = 0.5 * (R_hh + R_hh.conj().T)
        return self

    def get_filter(
        self,
        pilot_flat_indices: torch.Tensor,
        sigma2: float,
    ) -> torch.Tensor:
        if self.R_hh is None:
            raise RuntimeError("Empirical2DLMMSELowerBound must be fitted before calling get_filter().")
        p_idx = pilot_flat_indices.to(self.R_hh.device)
        R_hhp = self.R_hh[:, p_idx]
        R_hphp = self.R_hh[p_idx[:, None], p_idx[None, :]]
        R_hphp = 0.5 * (R_hphp + R_hphp.conj().T)
        return _solve_lmmse_filter(R_hhp, R_hphp, sigma2)

    def get_filter_for_shift(self, v: int, sigma2: float) -> torch.Tensor:
        if self.R_hh is None:
            raise RuntimeError("Empirical2DLMMSELowerBound must be fitted first.")
        spec = self._get_spec(int(v) % 4, self.R_hh.device)
        return self.get_filter(spec.pilot_flat_indices, sigma2)

    def estimate(
        self,
        r_p: torch.Tensor,
        sigma2: float,
        pilot_flat_indices: torch.Tensor | None = None,
        pci: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Estimate channel vectors for either a single fixed pilot pattern or mixed PCIs."""
        if self.R_hh is None:
            raise RuntimeError("Empirical2DLMMSELowerBound must be fitted before estimate().")

        if pilot_flat_indices is not None:
            W = self.get_filter(pilot_flat_indices, sigma2).to(r_p.device)
            return r_p.to(torch.complex64) @ W.T

        if pci is None:
            raise ValueError("Provide either pilot_flat_indices or pci to estimate().")

        if isinstance(pci, int):
            W = self.get_filter_for_shift(pci % 4, sigma2).to(r_p.device)
            return r_p.to(torch.complex64) @ W.T

        pci_v = (pci.to(device=r_p.device, dtype=torch.long).reshape(-1)) % 4
        B = int(r_p.shape[0])
        if pci_v.shape[0] != B:
            raise ValueError(f"pci length ({pci_v.shape[0]}) must match batch size B={B}.")

        nm = int(self.R_hh.shape[0])
        out = torch.empty((B, nm), dtype=torch.complex64, device=r_p.device)
        r_c64 = r_p.to(torch.complex64)
        for v in range(4):
            mask = pci_v == v
            if not bool(torch.any(mask)):
                continue
            W_v = self.get_filter_for_shift(v, sigma2).to(r_p.device)
            out[mask] = r_c64[mask] @ W_v.T
        return out


class MultiShiftEstimatorWrapper:
    """Wrap any per-SSBGridSpec estimator to transparently handle mixed-PCI batches (v = PCI % 4)."""

    def __init__(
        self,
        factory: Callable[[SSBGridSpec], Any],
        grid_mode: str = "pbch_symbols",
        device: str = "cpu",
        needs_sigma2: bool = False,
    ) -> None:
        from src.standard.ssb import SSBGridSpec

        self.grid_mode = grid_mode
        self.needs_sigma2 = bool(needs_sigma2)
        self.estimators_by_v: dict[int, Any] = {
            v: factory(SSBGridSpec(pci=v, grid_mode=grid_mode, device=device))
            for v in range(4)
        }

    def estimate(
        self,
        r_p: torch.Tensor,
        pci: torch.Tensor | int,
        sigma2: float | None = None,
    ) -> torch.Tensor:
        if isinstance(pci, int):
            est = self.estimators_by_v[int(pci) % 4]
            if self.needs_sigma2:
                if sigma2 is None:
                    raise ValueError("sigma2 is required for this estimator.")
                return est.estimate(r_p, sigma2)
            return est.estimate(r_p)

        pci_v = (pci.to(device=r_p.device, dtype=torch.long).reshape(-1)) % 4
        B = int(r_p.shape[0])
        if pci_v.shape[0] != B:
            raise ValueError(f"pci length ({pci_v.shape[0]}) must match batch size B={B}.")

        out: torch.Tensor | None = None
        for v in range(4):
            mask = pci_v == v
            if not bool(torch.any(mask)):
                continue
            est = self.estimators_by_v[v]
            if self.needs_sigma2:
                if sigma2 is None:
                    raise ValueError("sigma2 is required for this estimator.")
                pred_v = est.estimate(r_p[mask], sigma2)
            else:
                pred_v = est.estimate(r_p[mask])
            if out is None:
                out = torch.empty((B, pred_v.shape[-1]), dtype=pred_v.dtype, device=pred_v.device)
            out[mask] = pred_v

        if out is None:
            raise ValueError("Empty batch passed to MultiShiftEstimatorWrapper.estimate().")
        return out


class LS2DLinearEstimator:
    """Linear 2D LS interpolator: 1D comb-4 on PBCH/DMRS segments + temporal avg across SSS gap.

    For SSB symbol 1 and 3, performs standard 1D comb-4 linear interpolation.
    For SSB symbol 2, performs 1D linear interpolation independently on the left
    (``k=0..47``) and right (``k=192..239``) pilot segments, and fills the central
    SSS + guard gap (``k=48..191``) with the linear average of symbol 1 and symbol 3.
    """

    def __init__(
        self,
        spec: SSBGridSpec,
        boundary_mode: str = "hold",
        use_q14: bool = False,
    ) -> None:
        if boundary_mode not in ("hold", "extrap"):
            raise ValueError(
                f"boundary_mode must be 'hold' or 'extrap', got {boundary_mode!r}"
            )
        self.spec = spec
        self.boundary_mode = boundary_mode
        self.use_q14 = bool(use_q14)
        N = spec.n_subcarriers
        M = spec.n_symbols
        L = spec.num_pilots

        W_ls2d = torch.zeros((N * M, L), dtype=torch.float32)

        def _fill_1d_segment(
            row_offset: int,
            k_range: range,
            p_k: list[int],
            p_cols: list[int],
        ) -> None:
            L_seg = len(p_k)
            for k in k_range:
                row = row_offset + k
                if k <= p_k[0]:
                    if k < p_k[0] and boundary_mode == "extrap" and L_seg >= 2:
                        k0, k1 = p_k[0], p_k[1]
                        alpha = float(k - k0) / float(k1 - k0)
                        W_ls2d[row, p_cols[0]] = 1.0 - alpha
                        W_ls2d[row, p_cols[1]] = alpha
                    else:
                        W_ls2d[row, p_cols[0]] = 1.0
                elif k >= p_k[-1]:
                    if k > p_k[-1] and boundary_mode == "extrap" and L_seg >= 2:
                        k0, k1 = p_k[-2], p_k[-1]
                        alpha = float(k - k0) / float(k1 - k0)
                        W_ls2d[row, p_cols[-2]] = 1.0 - alpha
                        W_ls2d[row, p_cols[-1]] = alpha
                    else:
                        W_ls2d[row, p_cols[-1]] = 1.0
                else:
                    for i in range(L_seg - 1):
                        k0, k1 = p_k[i], p_k[i + 1]
                        if k0 <= k <= k1:
                            if k1 == k0:
                                W_ls2d[row, p_cols[i]] = 1.0
                            else:
                                alpha = float(k - k0) / float(k1 - k0)
                                W_ls2d[row, p_cols[i]] = 1.0 - alpha
                                W_ls2d[row, p_cols[i + 1]] = alpha
                            break

        col_offset = 0
        sym_to_mrel = {ssb_sym: m_rel for m_rel, ssb_sym in enumerate(spec.symbol_indices)}
        for m_rel, (ssb_sym, p_k_tensor) in enumerate(
            zip(spec.symbol_indices, spec.pilot_subcarriers_per_symbol)
        ):
            p_k = p_k_tensor.tolist()
            L_m = len(p_k)
            if L_m == 0:
                continue
            p_cols = list(range(col_offset, col_offset + L_m))
            row_offset = N * m_rel
            if ssb_sym == 2:
                left_idx = [i for i, k in enumerate(p_k) if k < 48]
                right_idx = [i for i, k in enumerate(p_k) if k >= 192]
                _fill_1d_segment(
                    row_offset,
                    range(0, 48),
                    [p_k[i] for i in left_idx],
                    [p_cols[i] for i in left_idx],
                )
                _fill_1d_segment(
                    row_offset,
                    range(192, N),
                    [p_k[i] for i in right_idx],
                    [p_cols[i] for i in right_idx],
                )
            else:
                _fill_1d_segment(row_offset, range(0, N), p_k, p_cols)
            col_offset += L_m

        # Fill SSB symbol 2 central SSS/guard gap (k=48..191) via temporal average of symbols 1 & 3
        if 2 in sym_to_mrel and 1 in sym_to_mrel and 3 in sym_to_mrel:
            m1 = sym_to_mrel[1]
            m2 = sym_to_mrel[2]
            m3 = sym_to_mrel[3]
            W_ls2d[N * m2 + 48 : N * m2 + 192, :] = 0.5 * (
                W_ls2d[N * m1 + 48 : N * m1 + 192, :]
                + W_ls2d[N * m3 + 48 : N * m3 + 192, :]
            )

        if spec.grid_mode == "full_ssb" and 0 in sym_to_mrel and 1 in sym_to_mrel:
            m0 = sym_to_mrel[0]
            m1 = sym_to_mrel[1]
            W_ls2d[N * m0 : N * (m0 + 1), :] = W_ls2d[N * m1 : N * (m1 + 1), :]

        if self.use_q14:
            W_ls2d = quantize_q14(W_ls2d)

        self.W_ls2d = W_ls2d.to(dtype=torch.complex64, device=spec.device)

    def get_filter(self) -> torch.Tensor:
        return self.W_ls2d

    def estimate(self, r_p: torch.Tensor) -> torch.Tensor:
        W = self.W_ls2d.to(r_p.device)
        return r_p.to(torch.complex64) @ W.T


class HInitPluginLMMSE2DEstimator:
    """Closed-form v-agnostic 2D-LMMSE linear filter W in C^{NM x NM} acting on interpolated H_init.

    Solves ``W = R_{h, h_init} (R_{h_init, h_init} + reg * I)^{-1}`` in ``complex128`` on training
    pairs ``(H_init_train, H_train)``, providing the exact analytical optimum for the
    ``W @ h_init`` linear filter class learned by ``global_token`` A-MMSE.
    """

    def __init__(self, reg: float = 1e-6) -> None:
        self.reg = float(reg)
        self.W: torch.Tensor | None = None

    def fit(self, h_init_train: torch.Tensor, h_train: torch.Tensor) -> HInitPluginLMMSE2DEstimator:
        if h_init_train.shape != h_train.shape:
            raise ValueError(
                f"Shape mismatch: h_init_train {tuple(h_init_train.shape)} vs h_train {tuple(h_train.shape)}"
            )
        K = int(h_train.shape[0])
        if K <= 0:
            raise ValueError("Training tensors must contain at least one sample.")
        X = h_init_train.to(torch.complex128)
        Y = h_train.to(torch.complex128)
        R_yx = (Y.T @ X.conj()) / float(K)
        R_xx = (X.T @ X.conj()) / float(K)
        R_xx = 0.5 * (R_xx + R_xx.conj().T)
        self.W = _solve_lmmse_filter(R_yx, R_xx, sigma2=self.reg)
        return self

    def get_filter(self) -> torch.Tensor:
        if self.W is None:
            raise RuntimeError("HInitPluginLMMSE2DEstimator must be fitted before get_filter().")
        return self.W

    def estimate(self, h_init: torch.Tensor) -> torch.Tensor:
        W = self.get_filter().to(h_init.device)
        return h_init.to(torch.complex64) @ W.T
