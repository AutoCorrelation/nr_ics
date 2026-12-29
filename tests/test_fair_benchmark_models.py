"""Unit tests for CE-ViT/ViT-Blind and Canonical 243x3 A-MMSE wrappers."""

from __future__ import annotations

import unittest

import torch

from src.eval.step1_runner import build_ls2d_preinterpolator
from src.models.ammse import (
    AMMSEModel,
    Canonical243AMMSEWrapper,
    PatchMixerAMMSE,
    build_canonical_243_ls2d_matrix,
    estimate_ammse_flops,
    slice_canonical_243,
)
from src.models.ce_vit import (
    CEViTModel,
    estimate_blind_channel_proxies,
    estimate_ce_vit_flops,
)
from src.standard.ssb import SSBGridSpec, unvec_grid, vec_grid


class TestCEViTAndCanonicalAMMSE(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_blind_proxies_scale_invariance(self) -> None:
        r_p = torch.randn(8, 144, dtype=torch.complex64)
        p1 = estimate_blind_channel_proxies(r_p)
        p2 = estimate_blind_channel_proxies(r_p * 4096.0)
        for a, b in zip(p1, p2):
            self.assertEqual(a.shape, (8, 1))
            self.assertEqual(a.dtype, torch.float32)
            diff = (a - b).abs().max().item()
            self.assertLess(diff, 1e-5)

    def test_ce_vit_and_vit_blind_fwd_bwd_and_rms_equivariance(self) -> None:
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda:0")

        for use_tok in (False, True):
            model = CEViTModel(
                n_sc=240,
                n_sym=3,
                patch_f=12,
                patch_t=3,
                d_model=128,
                num_heads=4,
                num_layers=1,
                use_token_module=use_tok,
                rms_scale_equivariant=True,
            )
            stats = estimate_ce_vit_flops(model, include_ls2d=True)
            self.assertGreater(stats["total_flops"], 5_000_000)
            self.assertLess(stats["total_flops"], 20_000_000)
            self.assertGreater(stats["params"], 100_000)

            for dev in devices:
                m = model.to(dev).train()
                r_p = torch.randn(4, 144, dtype=torch.complex64, device=dev)
                h_init = torch.randn(4, 720, dtype=torch.complex64, device=dev)
                out = m(h_init, r_p)
                self.assertEqual(out.shape, (4, 720))
                self.assertEqual(out.dtype, torch.complex64)
                loss = out.abs().square().mean()
                loss.backward()
                m.zero_grad(set_to_none=True)

                m.eval()
                with torch.no_grad():
                    y1 = m(h_init, r_p)
                    y2 = m(h_init * 4096.0, r_p * 4096.0)
                    rel_err = ((y2 / 4096.0) - y1).abs().max().item() / (y1.abs().max().item() + 1e-8)
                    self.assertLess(rel_err, 1e-5)

    def test_canonical_243_shift_and_ls2d_exactness(self) -> None:
        M = build_canonical_243_ls2d_matrix(243, 3, device="cpu")
        self.assertEqual(M.shape, (729, 144))

        # Verify exact pilot preservation at all 144 canonical pilot positions u = 4*n + 3
        r_p = torch.randn(8, 144, dtype=torch.complex64)
        h_canon = r_p @ M.to(torch.complex64).T
        H_canon = unvec_grid(h_canon, 243, 3)

        p_full = [4 * n + 3 for n in range(60)]
        p_mid = [4 * n + 3 for n in range(12)] + [4 * n + 3 for n in range(48, 60)]
        self.assertLess((H_canon[:, p_full, 0] - r_p[:, :60]).abs().max().item(), 1e-6)
        self.assertLess((H_canon[:, p_mid, 1] - r_p[:, 60:84]).abs().max().item(), 1e-6)
        self.assertLess((H_canon[:, p_full, 2] - r_p[:, 84:144]).abs().max().item(), 1e-6)

        # Verify slice_canonical_243 maps every v in {0,1,2,3} back to exact original pilot REs
        pci = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
        h_sliced = slice_canonical_243(h_canon, pci, 240, 243, 3)
        self.assertEqual(h_sliced.shape, (8, 720))
        for b in range(8):
            spec = SSBGridSpec(pci=int(pci[b].item()), grid_mode="pbch_symbols", device="cpu")
            p_vals = h_sliced[b, spec.pilot_flat_indices]
            self.assertLess((p_vals - r_p[b]).abs().max().item(), 1e-6)

    def test_canonical_ammse_wrappers_export_and_parity(self) -> None:
        pci = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        r_p = torch.randn(4, 144, dtype=torch.complex64)

        # 1. AMMSEModel global_token
        w_tr = Canonical243AMMSEWrapper(
            AMMSEModel(
                num_pilots=144,
                n_subcarriers=243,
                n_symbols=3,
                num_heads_1=27,
                num_heads_2=3,
                d_ffn_mult=4,
                num_layers_1=1,
                num_layers_2=1,
                filter_mode="global_token",
                encoder_type="transformer",
            )
        )
        w_tr.train()
        out = w_tr(r_p, pci)
        self.assertEqual(out.shape, (4, 720))
        out.abs().square().mean().backward()
        w_tr.eval()
        with torch.no_grad():
            W_eff = w_tr.export_effective_filter()
            self.assertEqual(W_eff.shape, (729, 144))
            y_model = w_tr(r_p, pci)
            y_lin = w_tr.apply_effective_filter(W_eff, r_p, pci)
            self.assertLess((y_model - y_lin).abs().max().item(), 1e-5)
        st = estimate_ammse_flops(w_tr)
        self.assertEqual(st["total_flops"], 8 * 720 * 144)

        # 2. PatchMixerAMMSE global_token
        w_pm = Canonical243AMMSEWrapper(
            PatchMixerAMMSE(
                n_subcarriers=243,
                n_symbols=3,
                patch_size=(9, 3),
                d_model=128,
                d_token_mix=64,
                d_channel_mix=256,
                num_layers=2,
                filter_mode="global_token",
            )
        )
        w_pm.train()
        out_pm = w_pm(r_p, pci)
        self.assertEqual(out_pm.shape, (4, 720))
        out_pm.abs().square().mean().backward()
        w_pm.eval()
        with torch.no_grad():
            W_pm = w_pm.export_effective_filter()
            self.assertEqual(W_pm.shape, (729, 144))
            y_model_pm = w_pm(r_p, pci)
            y_lin_pm = w_pm.apply_effective_filter(W_pm, r_p, pci)
            self.assertLess((y_model_pm - y_lin_pm).abs().max().item(), 1e-5)

        # 3. AMMSEModel per_sample with RMS scale equivariance
        w_ps = Canonical243AMMSEWrapper(
            AMMSEModel(
                num_pilots=144,
                n_subcarriers=243,
                n_symbols=3,
                num_heads_1=27,
                num_heads_2=3,
                d_ffn_mult=2,
                num_layers_1=1,
                num_layers_2=1,
                dropout=0.0,
                filter_mode="per_sample",
                encoder_type="transformer",
            ),
            rms_scale_equivariant=True,
        )
        w_ps.eval()
        with torch.no_grad():
            y1 = w_ps(r_p, pci)
            y2 = w_ps(r_p * 4096.0, pci)
            rel_err = ((y2 / 4096.0) - y1).abs().max().item() / (y1.abs().max().item() + 1e-8)
            self.assertLess(rel_err, 1e-5)
        st_ps = estimate_ammse_flops(w_ps)
        self.assertGreater(st_ps["total_flops"], 100_000_000)

        # Check CUDA forward if available
        if torch.cuda.is_available():
            r_p_g = r_p.cuda()
            pci_g = pci.cuda()
            w_tr_g = w_tr.cuda()
            self.assertEqual(w_tr_g(r_p_g, pci_g).shape, (4, 720))


if __name__ == "__main__":
    unittest.main()
