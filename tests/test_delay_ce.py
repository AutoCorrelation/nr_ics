"""Unit and exact symmetry tests for src/models/delay_ce.py.

Runnable via both unittest and pytest:
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_delay_ce.py -v
"""

from __future__ import annotations

import math
import unittest

import torch
from torch.utils.flop_counter import FlopCounterMode

from src.models.delay_ce import (
    DelayDomainCEModel,
    DelaySubspaceOperators,
    estimate_delay_model_flops,
)
from src.standard.ssb import SSBGridSpec


def _make_model(block_type: str, **overrides) -> DelayDomainCEModel:
    kwargs = dict(
        block_type=block_type,
        d_min=-8,
        d_max=32,
        num_layers=2 if block_type != "dual_domain_df_dc" else 2,
        d_latent=32,
        c_gate=32,
        c_hyper=64,
        c_freq=16,
        num_heads=4,
        use_coherent_align=True,
        use_dc=True,
    )
    kwargs.update(overrides)
    return DelayDomainCEModel(**kwargs)


class TestDelayCE(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_exact_v_invariance(self) -> None:
        ops = DelaySubspaceOperators(d_min=-8, d_max=32, n_sc=240, n_sym=3, n_fft=512)
        for v in range(4):
            spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device="cpu")
            p0 = spec.pilot_subcarriers_per_symbol[0]
            p1 = spec.pilot_subcarriers_per_symbol[1]
            p2 = spec.pilot_subcarriers_per_symbol[2]

            err0 = (ops.F_syn[v, p0, :] - ops.F0).abs().max().item()
            err1 = (ops.F_syn[v, p1, :] - ops.F1).abs().max().item()
            err2 = (ops.F_syn[v, p2, :] - ops.F0).abs().max().item()
            self.assertLess(max(err0, err1, err2), 1e-5, f"Pilot invariance failed for v={v}")

            # Verify Gram matrices directly against SSBGridSpec-sliced synthesis matrix
            F0_v = ops.F_syn[v, p0, :]
            F1_v = ops.F_syn[v, p1, :]
            g0_v = (F0_v.conj().T @ F0_v) / 60.0
            g1_v = (F1_v.conj().T @ F1_v) / 24.0
            self.assertLess((g0_v - ops.G0).abs().max().item(), 1e-5)
            self.assertLess((g1_v - ops.G1).abs().max().item(), 1e-5)

            # Verify Hermitian eigendecomposition reconstruction
            rec0 = ops.Q0 @ torch.diag(ops.lam0.to(torch.complex64)) @ ops.Q0_h
            rec1 = ops.Q1 @ torch.diag(ops.lam1.to(torch.complex64)) @ ops.Q1_h
            self.assertLess((rec0 - ops.G0).abs().max().item(), 1e-5)
            self.assertLess((rec1 - ops.G1).abs().max().item(), 1e-5)

        # Check Hann window unit L2 norm
        self.assertAlmostEqual(float(ops.hann_win.square().sum().item()), 1.0, places=6)

        # Check search_idx mapping: idx 0 -> -8.5, idx 17 -> 0.0, idx 41 -> +12.0
        self.assertEqual(int(ops.search_idx[0].item()), 239)
        self.assertEqual(int(ops.search_idx[17].item()), 0)
        self.assertEqual(int(ops.search_idx[41].item()), 24)

    def test_forward_backward_cpu_and_cuda(self) -> None:
        configs = [
            ("u1_wiener_dc", {}),
            ("delay_attn_dc", {}),
            ("dyn_wiener_3x3_dc", {}),
            ("dual_domain_df_dc", {}),
            ("u1_wiener_dc", {"d_min": -10, "d_max": 38, "use_coherent_align": False}),
            ("u1_wiener_dc", {"use_dc": False}),
        ]
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])

        for dev_str in devices:
            dev = torch.device(dev_str)
            for block_type, ov in configs:
                torch.manual_seed(123)
                model = _make_model(block_type, **ov).to(dev)
                for B in (4, 1):
                    rp = torch.complex(
                        torch.randn(B, 144, device=dev),
                        torch.randn(B, 144, device=dev),
                    )
                    pci = torch.arange(B, device=dev) % 4
                    out = model(rp, pci)
                    self.assertEqual(tuple(out.shape), (B, 720))
                    self.assertEqual(out.dtype, torch.complex64)
                    self.assertTrue(torch.isfinite(out.real).all().item())
                    self.assertTrue(torch.isfinite(out.imag).all().item())

                    if B == 4:
                        loss = out.abs().square().mean()
                        model.zero_grad(set_to_none=True)
                        loss.backward()
                        has_grad = False
                        for name, p in model.named_parameters():
                            if p.grad is not None:
                                has_grad = True
                                self.assertTrue(
                                    torch.isfinite(p.grad).all().item(),
                                    f"Non-finite grad in {block_type} ({ov}) param {name} on {dev_str}",
                                )
                        self.assertTrue(has_grad)

    def test_exact_rms_scale_equivariance(self) -> None:
        gain = 4096.0
        for block_type in ["u1_wiener_dc", "delay_attn_dc", "dyn_wiener_3x3_dc", "dual_domain_df_dc"]:
            torch.manual_seed(7)
            model = _make_model(block_type).eval()
            # Perturb zero-initialized output heads so equivariance tests nontrivial nonlinear paths
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.05 * torch.randn_like(p))
            rp = torch.complex(torch.randn(4, 144), torch.randn(4, 144))
            pci = torch.tensor([0, 1, 2, 3], dtype=torch.long)
            with torch.no_grad():
                y_base = model(rp, pci)
                y_scaled = model(rp * gain, pci)
            err = (y_scaled / gain - y_base).abs().max().item()
            self.assertLess(err, 1e-4, f"RMS scale equivariance failed for {block_type}: err={err:.3e}")

    def test_exact_u1_phase_equivariance(self) -> None:
        phi = 1.2345
        rot = torch.polar(torch.tensor(1.0), torch.tensor(phi)).to(torch.complex64)
        for block_type in ["u1_wiener_dc", "delay_attn_dc", "dyn_wiener_3x3_dc", "dual_domain_df_dc"]:
            torch.manual_seed(11)
            model = _make_model(block_type).eval()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.05 * torch.randn_like(p))
            # Create realistic coherent pilots so peak bin is unambiguous and non-degenerate
            k = torch.arange(60, dtype=torch.float32) * 4.0
            tone = torch.exp(-1j * 2.0 * math.pi * k * 2.3 / 512.0).unsqueeze(0)
            s0 = tone.expand(4, -1) + 0.1 * torch.complex(torch.randn(4, 60), torch.randn(4, 60))
            s1 = torch.cat([s0[:, :12], s0[:, 48:]], dim=1)
            s2 = s0 * torch.exp(1j * torch.tensor(0.12))
            rp = torch.cat([s0, s1, s2], dim=1).to(torch.complex64)
            pci = torch.tensor([0, 1, 2, 3], dtype=torch.long)
            with torch.no_grad():
                y_base = model(rp, pci)
                y_rot = model(rp * rot, pci)
                rms1 = torch.sqrt(rp.abs().square().mean(dim=1) + 1e-12)
                rms2 = torch.sqrt((rp * rot).abs().square().mean(dim=1) + 1e-12)
                c1, n1, t1, w1 = model.ops.extract_blind_delay_context(rp / rms1[:, None])
                c2, n2, t2, w2 = model.ops.extract_blind_delay_context((rp * rot) / rms2[:, None])
            self.assertLess((c1 - c2).abs().max().item(), 1e-5)
            self.assertLess((n1 - n2).abs().max().item(), 1e-5)
            self.assertLess((t1 - t2).abs().max().item(), 1e-5)
            self.assertLess((w1 - w2).abs().max().item(), 1e-5)
            abs_err = (y_rot - y_base * rot).abs().max().item()
            rel_err = abs_err / max(y_base.abs().max().item(), 1.0)
            self.assertLess(
                rel_err,
                1e-4,
                f"U(1) phase equivariance failed for {block_type}: rel={rel_err:.3e}, abs={abs_err:.3e}",
            )

    def test_flop_counter_and_crosscheck(self) -> None:
        specs = [
            ("u1_wiener_dc", {"num_layers": 4, "d_latent": 32, "c_gate": 32}),
            ("delay_attn_dc", {"num_layers": 4, "d_latent": 32, "c_gate": 32}),
            ("dyn_wiener_3x3_dc", {"num_layers": 4, "c_hyper": 64}),
            ("dual_domain_df_dc", {"num_layers": 3, "d_latent": 32, "c_gate": 32, "c_freq": 16}),
        ]
        rp = torch.complex(torch.randn(1, 144), torch.randn(1, 144))
        pci = torch.tensor([0], dtype=torch.long)

        for block_type, ov in specs:
            model = _make_model(block_type, **ov).eval()
            info = estimate_delay_model_flops(model)
            self.assertGreater(info["frontend_flops"], 0)
            self.assertGreater(info["backbone_flops"], 0)
            self.assertGreater(info["synthesis_flops"], 0)
            self.assertEqual(
                info["total_flops"],
                info["frontend_flops"] + info["backbone_flops"] + info["synthesis_flops"],
            )
            self.assertGreater(info["n_params"], 0)

            with FlopCounterMode(display=False) as fc:
                with torch.no_grad():
                    _ = model(rp, pci)
            torch_flops = int(fc.get_total_flops())
            # Analytical counter includes FFTs, complex matmuls, norms, activations, phase ops;
            # FlopCounterMode only tracks real mm/conv/bmm ops, so analytical >= 0.9 * torch_flops
            self.assertGreaterEqual(
                info["total_flops"],
                int(0.9 * torch_flops),
                f"{block_type}: analytical={info['total_flops']} < torch={torch_flops}",
            )
            print(
                f"[FLOPs] {block_type:18s} | params={info['n_params']:7,d} | "
                f"anal={info['total_flops']/1e6:.3f}M (fe={info['frontend_flops']/1e6:.3f}M, "
                f"bb={info['backbone_flops']/1e6:.3f}M, syn={info['synthesis_flops']/1e6:.3f}M) | "
                f"torch_fc={torch_flops/1e6:.3f}M"
            )

    def test_fast_eigen_hqs_exact_equivalence(self) -> None:
        for (d_min, d_max) in [(-8, 28), (-8, 32)]:
            ops = DelaySubspaceOperators(d_min=d_min, d_max=d_max, n_sc=240, n_sym=3, n_fft=512, eig_tol=1e-8)
            B = 8
            D = ops.num_delays
            rp = torch.complex(torch.randn(B, 144), torch.randn(B, 144))
            g_cur = torch.complex(torch.randn(B, D, 3), torch.randn(B, D, 3))
            mu0 = torch.tensor([1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0]).unsqueeze(-1)
            mu1 = torch.tensor([1e-3, 2e-2, 0.1, 0.3, 0.7, 1.2, 2.5, 6.0]).unsqueeze(-1)
            blend = torch.linspace(0.05, 0.95, B).unsqueeze(-1)

            # Fast path
            g_mf, g_mf_eigs = ops.project_pilots_mf_and_eig(rp)
            g_init_fast = ops.fast_init_hqs(g_mf_eigs, mu0, mu1)
            g_dc_fast, u_fast = ops.fast_hqs_and_residual(g_cur, g_mf_eigs, mu0, mu1, blend)

            # Full reference path
            g0_i = ops.hqs_solve(g_mf[:, :, 0], None, mu0, mode=0)
            g2_i = ops.hqs_solve(g_mf[:, :, 2], None, mu0, mode=0)
            g1_i = ops.hqs_solve(g_mf[:, :, 1], 0.5 * (g0_i + g2_i), mu1, mode=1)
            g_init_ref = torch.stack([g0_i, g1_i, g2_i], dim=-1)

            u_ref = g_mf - ops.apply_gram(g_cur)
            g0_dc = ops.hqs_solve(g_mf[:, :, 0], g_cur[:, :, 0], mu0, mode=0)
            g2_dc = ops.hqs_solve(g_mf[:, :, 2], g_cur[:, :, 2], mu0, mode=0)
            s2_prior = (1.0 - blend) * g_cur[:, :, 1] + blend * (0.5 * (g0_dc + g2_dc))
            g1_dc = ops.hqs_solve(g_mf[:, :, 1], s2_prior, mu1, mode=1)
            g_dc_ref = torch.stack([g0_dc, g1_dc, g2_dc], dim=-1)

            err_init = (g_init_fast - g_init_ref).abs().max().item()
            err_dc = (g_dc_fast - g_dc_ref).abs().max().item()
            err_u = (u_fast - u_ref).abs().max().item()
            # On mu >= 1e-2 (indices 1..7), dropped eigenvalues (<= 1e-8) contribute < 1e-4
            rel_init_hi = (g_init_fast[1:] - g_init_ref[1:]).abs().max().item() / max(g_init_ref[1:].abs().max().item(), 1.0)
            rel_dc_hi = (g_dc_fast[1:] - g_dc_ref[1:]).abs().max().item() / max(g_dc_ref[1:].abs().max().item(), 1.0)
            # Also check mu=1e-3 on real-valued delay-subspace signal (e.g. 20 dB SNR)
            g_true_d = torch.complex(torch.randn(B, D, 3), torch.randn(B, D, 3)) * 0.1
            s0 = g_true_d[:, :, 0] @ ops.F0.T
            s1 = g_true_d[:, :, 1] @ ops.F1.T
            s2 = g_true_d[:, :, 2] @ ops.F0.T
            rp_sig = torch.cat([s0, s1, s2], dim=1)
            g_mf_s, eigs_s = ops.project_pilots_mf_and_eig(rp_sig)
            mu_s = torch.full((B, 1), 1e-3)
            gi_fs = ops.fast_init_hqs(eigs_s, mu_s, mu_s)
            g0_s = ops.hqs_solve(g_mf_s[:, :, 0], None, mu_s, mode=0)
            g2_s = ops.hqs_solve(g_mf_s[:, :, 2], None, mu_s, mode=0)
            g1_s = ops.hqs_solve(g_mf_s[:, :, 1], 0.5 * (g0_s + g2_s), mu_s, mode=1)
            gi_rs = torch.stack([g0_s, g1_s, g2_s], dim=-1)
            err_sig = (gi_fs - gi_rs).abs().max().item()
            print(
                f"[FastHQS] D={D} (r0={ops.r0}, r1={ops.r1}) | "
                f"init_err={err_init:.3e} (hi_rel={rel_init_hi:.3e}) | "
                f"dc_err={err_dc:.3e} (hi_rel={rel_dc_hi:.3e}) | u_err={err_u:.3e} | sig_1e-3={err_sig:.3e}"
            )
            # Truncation at eig_tol=1e-8 drops only <= -80 dB modes:
            # exact pilot residual u < 1e-4, signal init @ mu=1e-3 < 5e-4, white-noise hi_rel < 1e-3
            self.assertLess(rel_init_hi, 1e-3)
            self.assertLess(rel_dc_hi, 1e-3)
            self.assertLess(err_u, 1e-4)
            self.assertLess(err_sig, 5e-4)

    def test_stage2_models_symmetries_and_flops(self) -> None:
        stage2_specs = [
            ("U1WienerDC_OAI_Lite_C16", dict(d_min=-8, d_max=28, num_layers=2, d_latent=16, c_gate=16)),
            ("U1WienerDC_OAI_Lite_C20", dict(d_min=-8, d_max=28, num_layers=2, d_latent=20, c_gate=20)),
            ("U1WienerDC_Pareto_M", dict(d_min=-8, d_max=32, num_layers=4, d_latent=24, c_gate=24)),
            ("U1WienerDC_Pareto_L", dict(d_min=-8, d_max=32, num_layers=4, d_latent=32, c_gate=32)),
        ]
        gain = 4096.0
        phi = 1.2345
        rot = torch.polar(torch.tensor(1.0), torch.tensor(phi)).to(torch.complex64)

        k = torch.arange(60, dtype=torch.float32) * 4.0
        tone = torch.exp(-1j * 2.0 * math.pi * k * 2.3 / 512.0).unsqueeze(0)
        torch.manual_seed(29)
        s0 = tone.expand(4, -1) + 0.1 * torch.complex(torch.randn(4, 60), torch.randn(4, 60))
        s1 = torch.cat([s0[:, :12], s0[:, 48:]], dim=1)
        s2 = s0 * torch.exp(1j * torch.tensor(0.12))
        rp = torch.cat([s0, s1, s2], dim=1).to(torch.complex64)
        pci = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        for name, cfg in stage2_specs:
            torch.manual_seed(42)
            model = DelayDomainCEModel(
                block_type="u1_wiener_dc",
                use_coherent_align=True,
                use_dc=True,
                use_fast_eigen_hqs=True,
                use_3sym_periodogram=True,
                **cfg,
            ).eval()
            info = estimate_delay_model_flops(model)
            print(
                f"[Stage2 FLOPs] {name:24s} | params={info['n_params']:6,d} | "
                f"total={info['total_flops']/1e6:.3f}M (fe={info['frontend_flops']/1e6:.3f}M, "
                f"bb={info['backbone_flops']/1e6:.3f}M, syn={info['synthesis_flops']/1e6:.3f}M) | "
                f"r0={model.ops.r0}, r1={model.ops.r1}"
            )
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.03 * torch.randn_like(p))
                y_base = model(rp, pci)
                y_scaled = model(rp * gain, pci)
                y_rot = model(rp * rot, pci)

            scale_err = (y_scaled / gain - y_base).abs().max().item()
            phase_rel_err = (y_rot - y_base * rot).abs().max().item() / max(y_base.abs().max().item(), 1.0)
            self.assertLess(scale_err, 1e-4, f"{name} scale_err={scale_err:.3e}")
            self.assertLess(phase_rel_err, 1e-4, f"{name} phase_rel_err={phase_rel_err:.3e}")

            # Verify Stage-1 backward-compatible load check (different flags)
            m_s1 = DelayDomainCEModel(block_type="u1_wiener_dc", d_min=-8, d_max=32, num_layers=2).eval()
            self.assertFalse(m_s1.use_fast_eigen_hqs)
            self.assertFalse(m_s1.use_3sym_periodogram)

    def test_checkpoint_estimator_and_c_mirror_parity(self) -> None:
        from pathlib import Path

        import numpy as np

        from scripts.export_oai_c_delay_ce import run_c_delay_ce_mirror_from_bin
        from src.eval.low_snr_sim import DelayCECheckpointEstimator

        ckpt_path = Path("models/u1_wiener_dc_oai_lite.pt")
        bin_path = Path("c_port/weights/u1_wiener_dc_oai_lite.bin")
        if not ckpt_path.exists() or not bin_path.exists():
            self.skipTest("Production OAI-Lite checkpoint or .bin not yet exported")

        est = DelayCECheckpointEstimator(name="U1WienerDC-OAI-Lite", checkpoint_path=ckpt_path, device="cpu")
        self.assertGreater(est.total_flops, 1_000_000)
        self.assertLess(est.total_flops, 2_000_000)

        torch.manual_seed(77)
        k = torch.arange(60, dtype=torch.float32) * 4.0
        tone = torch.exp(-1j * 2.0 * math.pi * k * 1.7 / 512.0).unsqueeze(0)
        s0 = tone.expand(4, -1) + 0.25 * torch.complex(torch.randn(4, 60), torch.randn(4, 60))
        s1 = torch.cat([s0[:, :12], s0[:, 48:]], dim=1)
        s2 = s0 * torch.exp(1j * torch.tensor(0.08))
        rp = torch.cat([s0, s1, s2], dim=1).to(torch.complex64)
        pci = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        with torch.no_grad():
            y_est = est.estimate(rp, pci, sigma2=0.1)
            y_dir = est.model_cpu(rp, pci)
        self.assertLess((y_est - y_dir).abs().max().item(), 1e-6)

        # Verify pure-NumPy C11 mirror parity against PyTorch for all v in {0, 1, 2, 3}
        max_abs_err = 0.0
        max_rel_err = 0.0
        for i in range(4):
            rp_np = rp[i].numpy().astype(np.complex64)
            y_c = run_c_delay_ce_mirror_from_bin(bin_path, rp_np, int(pci[i].item()))
            y_pt = y_dir[i].numpy().astype(np.complex64)
            err = float(np.max(np.abs(y_c - y_pt)))
            ref = float(np.linalg.norm(y_pt)) + 1e-12
            rel = float(np.linalg.norm(y_c - y_pt)) / ref
            max_abs_err = max(max_abs_err, err)
            max_rel_err = max(max_rel_err, rel)
        rel_db = 20.0 * math.log10(max(max_rel_err, 1e-12))
        self.assertLess(max_abs_err, 1e-4)
        self.assertLess(rel_db, -75.0)


if __name__ == "__main__":
    unittest.main()
