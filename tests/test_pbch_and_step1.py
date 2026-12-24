"""Unit & integration tests for 3GPP PBCH Polar chain, LS-2D, PBCH-432 NMSE loss, and Step 1 runner."""

from __future__ import annotations

import math

import pytest
import torch

from src.baselines.estimators import (
    HInitPluginLMMSE2DEstimator,
    LS2DLinearEstimator,
    MultiShiftEstimatorWrapper,
)
from src.eval.step1_runner import (
    evaluate_step1_nmse_and_bler,
    train_ammse_ls2d_step1,
)
from src.models.ammse import AMMSEModel, PatchMixerAMMSE
from src.models.losses import pbch_masked_nmse_loss
from src.standard.pbch import (
    BCH_MIB_BITS,
    NUM_PBCH_DATA_RES,
    bch_payload_generate,
    equalize_pbch_siso,
    extract_pbch_re_multi_pci,
    normalize_nrdump_scalar,
    pbch_decode_multi_pci,
    pbch_encode_multi_pci,
)
from src.standard.ssb import SSBGridSpec, vec_grid


def test_pbch_polar_roundtrip_multi_pci() -> None:
    """Verify 3GPP TS 38.212 PBCH encode -> SISO equalize -> Polar SCL-8 decode has 0 bit errors."""
    torch.manual_seed(42)
    B = 16
    pci = torch.tensor([0, 1, 2, 3, 100, 253, 504, 1007, 4, 5, 6, 7, 33, 66, 99, 777], dtype=torch.long)
    ssb_idx = torch.arange(B, dtype=torch.long) % 8
    mib = torch.randint(0, 2, (B, BCH_MIB_BITS), dtype=torch.int64)
    payload = bch_payload_generate(mib, sfn=torch.arange(B) % 16, n_hf=torch.arange(B) % 2, ssb_index=ssb_idx)

    x_pbch = pbch_encode_multi_pci(payload, pci=pci, ssb_index=ssb_idx, l_max=8, device="cpu")
    assert x_pbch.shape == (B, NUM_PBCH_DATA_RES)
    assert torch.allclose(x_pbch.abs(), torch.ones_like(x_pbch.abs()), atol=1e-4)

    # Complex Rayleigh channel + low noise (20 dB)
    h_d = torch.complex(torch.randn(B, NUM_PBCH_DATA_RES), torch.randn(B, NUM_PBCH_DATA_RES)) / math.sqrt(2.0)
    sigma2 = 0.01
    std = math.sqrt(sigma2 / 2.0)
    z_d = torch.complex(torch.randn(B, NUM_PBCH_DATA_RES) * std, torch.randn(B, NUM_PBCH_DATA_RES) * std)
    y_d = h_d * x_pbch + z_d

    eq_syms, no_eff = equalize_pbch_siso(y_d, h_d, sigma2=sigma2)
    dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci, ssb_index=ssb_idx, l_max=8, list_size=8)

    assert bool(torch.all(dec["crc_ok"]))
    assert bool(torch.equal(dec["payload_bits"], payload))
    assert bool(torch.equal(dec["mib"], mib))


def test_nrdump_scalar_normalization_invariance() -> None:
    """Verify AGENTS.md single-scalar normalization preserves equalization, LLR scale, and MIB CRC."""
    torch.manual_seed(42)
    B = 8
    pci = torch.tensor([0, 1, 2, 3, 12, 13, 14, 15], dtype=torch.long)
    mib = torch.randint(0, 2, (B, BCH_MIB_BITS), dtype=torch.int64)
    payload = bch_payload_generate(mib)
    x_pbch = pbch_encode_multi_pci(payload, pci=pci, ssb_index=0, l_max=8, device="cpu")

    # Arbitrary hardware gain per capture (e.g., 1e-3 to 1e3)
    gain = torch.tensor([1e-3, 0.05, 0.5, 2.0, 10.0, 50.0, 200.0, 1000.0], dtype=torch.float32)
    h_p = torch.complex(torch.randn(B, 144), torch.randn(B, 144)) * gain[:, None]
    h_d = torch.complex(torch.randn(B, 432), torch.randn(B, 432)) * gain[:, None]

    sigma2_raw = (0.01 * (gain ** 2))  # 20 dB SNR relative to hardware gain
    std = torch.sqrt(sigma2_raw / 2.0)[:, None]
    r_p = h_p + torch.complex(torch.randn(B, 144) * std, torch.randn(B, 144) * std)
    y_d = h_d * x_pbch + torch.complex(torch.randn(B, 432) * std, torch.randn(B, 432) * std)

    normed = normalize_nrdump_scalar(r_p, y_d, sigma2=sigma2_raw)
    assert torch.allclose(
        (normed["r_p"].real.square() + normed["r_p"].imag.square()).mean(dim=-1),
        torch.ones(B),
        atol=1e-5,
    )

    # For any linear estimator, scaling h_d by the same 1/sqrt(P_est) leaves eq_syms and no_eff invariant
    scale = torch.sqrt(normed["p_est"])[:, None]
    eq_raw, no_raw = equalize_pbch_siso(y_d, h_d, sigma2=sigma2_raw)
    eq_norm, no_norm = equalize_pbch_siso(normed["y_d"], h_d / scale, sigma2=normed["sigma2"])

    assert torch.allclose(eq_raw, eq_norm, atol=1e-5, rtol=1e-5)
    assert torch.allclose(no_raw, no_norm, atol=1e-5, rtol=1e-5)


def test_ls2d_linear_estimator_properties() -> None:
    """Verify LS2DLinearEstimator preserves pilots, averages symbol 1&3 over SSS gap, and is linear."""
    for v in range(4):
        spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device="cpu")
        est = LS2DLinearEstimator(spec, boundary_mode="hold")
        W = est.get_filter()
        assert W.shape == (720, 144)

        # Pilot locations must be exact identity
        W_pilots = W[spec.pilot_flat_indices, :]
        assert torch.allclose(W_pilots.real, torch.eye(144), atol=1e-6)
        assert torch.allclose(W_pilots.imag, torch.zeros(144, 144), atol=1e-6)

        # Symbol 2 central SSS gap (k=48..191) must equal 0.5*(sym1 + sym3)
        W_sym1_gap = W[48:192, :]
        W_sym2_gap = W[240 + 48 : 240 + 192, :]
        W_sym3_gap = W[480 + 48 : 480 + 192, :]
        assert torch.allclose(W_sym2_gap, 0.5 * (W_sym1_gap + W_sym3_gap), atol=1e-6)


def test_pbch_masked_nmse_loss_zero_grad_on_sss_gap() -> None:
    """Verify pbch_masked_nmse_loss produces zero gradient on symbol-2 SSS/guard REs (k=48..191)."""
    torch.manual_seed(42)
    B = 8
    pci = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    h_true = torch.complex(torch.randn(B, 720), torch.randn(B, 720))
    h_pred = torch.complex(torch.randn(B, 720), torch.randn(B, 720)).detach().requires_grad_(True)

    loss = pbch_masked_nmse_loss(h_pred, h_true, pci=pci, grid_mode="pbch_symbols")
    loss.backward()
    assert h_pred.grad is not None

    # Symbol 2 k=48..191 corresponds to flat indices 240+48 .. 240+191
    sss_grad = h_pred.grad[:, 240 + 48 : 240 + 192]
    assert torch.all(sss_grad == 0)

    # Actual PBCH REs must have non-zero gradients
    pbch_grad = extract_pbch_re_multi_pci(h_pred.grad, pci=pci, grid_mode="pbch_symbols")
    assert float(pbch_grad.abs().sum().item()) > 0.0


def test_hinit_plugin_lmmse_and_step1_smoke() -> None:
    """Smoke test HInitPluginLMMSE2DEstimator, A-MMSE (720x720 global_token), and Step 1 eval."""
    torch.manual_seed(42)
    B_tr, B_va, B_te = 32, 8, 8
    # Smooth frequency-correlated synthetic channels
    k = torch.arange(240, dtype=torch.float32)
    def _make_smooth(n: int) -> torch.Tensor:
        c0 = torch.complex(torch.randn(n, 1, 1), torch.randn(n, 1, 1)) / math.sqrt(2.0)
        c1 = torch.complex(torch.randn(n, 1, 1), torch.randn(n, 1, 1)) * 0.2
        phase = torch.exp(-1j * 2.0 * math.pi * k[None, :, None] / 240.0)
        return (c0 + c1 * phase).expand(n, 240, 3).contiguous().to(torch.complex64)

    H_tr = _make_smooth(B_tr)
    H_va = _make_smooth(B_va)
    H_te = _make_smooth(B_te)
    pci_tr = torch.arange(B_tr, dtype=torch.long) % 4
    pci_va = torch.arange(B_va, dtype=torch.long) % 4
    pci_te = torch.arange(B_te, dtype=torch.long) % 4

    # Train 2-epoch smoke A-MMSE on CPU
    res = train_ammse_ls2d_step1(
        H_train=H_tr,
        pci_train=pci_tr,
        H_val=H_va,
        pci_val=pci_va,
        snr_db=10.0,
        model_cfg={"num_heads_1": 24, "d_ffn_mult": 1, "batch_size": 16, "lr": 1e-3},
        device="cpu",
        seed=42,
        epochs_override=2,
    )
    W = res["W_ammse"]
    assert W.shape == (720, 720)
    assert W.dtype == torch.complex64

    # Verify exported linear filter matches model forward
    ls2d = MultiShiftEstimatorWrapper(lambda s: LS2DLinearEstimator(s), device="cpu")
    r_p_dummy = torch.complex(torch.randn(4, 144), torch.randn(4, 144))
    h_init_dummy = ls2d.estimate(r_p_dummy, pci=torch.tensor([0, 1, 2, 3]))
    with torch.no_grad():
        y_model = res["model"](h_init_dummy)
        y_mat = AMMSEModel.apply_linear_filter(W, h_init_dummy)
    assert torch.allclose(y_model, y_mat, atol=1e-5)

    # Verify HInitPluginLMMSE2DEstimator
    est_h = HInitPluginLMMSE2DEstimator(reg=1e-4).fit(vec_grid(H_tr), vec_grid(H_tr))
    assert est_h.get_filter().shape == (720, 720)

    # Smoke evaluate NMSE & PBCH BLER
    rows = evaluate_step1_nmse_and_bler(
        H_train=H_tr,
        pci_train=pci_tr,
        H_test=H_te,
        pci_test=pci_te,
        snr_list=[10.0],
        ammse_filters={10.0: W},
        list_size=8,
        decode_batch_size=8,
        device="cpu",
        seed=42,
    )
    methods = {r["method"] for r in rows}
    assert "A-MMSE (LS-2D + global_token)" in methods
    assert "Sample 2D-LMMSE (on H_init)" in methods
    assert "Perfect CSI [Ref]" in methods
    perf_row = [r for r in rows if r["method"] == "Perfect CSI [Ref]"][0]
    assert perf_row["bler"] == 0.0


def test_ammse_mlp_mixer_encoder_equivalence_and_grad() -> None:
    """Verify AMMSEModel(encoder_type='mlp_mixer') matches linear matmul and backpropagates cleanly."""
    torch.manual_seed(42)
    model = AMMSEModel(
        num_pilots=144,
        n_subcarriers=240,
        n_symbols=3,
        d_ffn_mult=2,
        filter_mode="global_token",
        encoder_type="mlp_mixer",
        d_token_mix=64,
    )
    r_p = torch.complex(torch.randn(4, 144), torch.randn(4, 144))
    h_true = torch.complex(torch.randn(4, 720), torch.randn(4, 720))

    h_pred = model(r_p)
    assert h_pred.shape == (4, 720)
    loss = (h_pred - h_true).abs().square().mean()
    loss.backward()

    # Ensure Mixer parameters received gradients
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.freq_encoder.parameters())
    assert has_grad

    # Exported linear filter must exactly match model forward
    W = model.export_linear_filter()
    assert W.shape == (720, 144)
    with torch.no_grad():
        assert torch.allclose(model(r_p), AMMSEModel.apply_linear_filter(W, r_p), atol=1e-5)


@pytest.mark.parametrize("patch_size,expected_tokens", [((12, 3), 20), ((12, 1), 60)])
def test_patch_mixer_ammse_shapes_and_linear_equivalence(
    patch_size: tuple[int, int], expected_tokens: int
) -> None:
    """Verify PatchMixerAMMSE (no pos_emb) for 12x3 and 12x1 patches."""
    torch.manual_seed(42)
    model = PatchMixerAMMSE(
        n_subcarriers=240,
        n_symbols=3,
        patch_size=patch_size,
        d_model=64,
        d_token_mix=32,
        d_channel_mix=128,
        num_layers=2,
        filter_mode="global_token",
    )
    assert model.num_tokens == expected_tokens
    h_init = torch.complex(torch.randn(4, 720), torch.randn(4, 720))
    h_true = torch.complex(torch.randn(4, 720), torch.randn(4, 720))

    h_pred = model(h_init)
    assert h_pred.shape == (4, 720)
    loss = (h_pred - h_true).abs().square().mean()
    loss.backward()
    assert model.global_token.grad is not None

    W = model.export_linear_filter()
    assert W.shape == (720, 720)
    with torch.no_grad():
        assert torch.allclose(model(h_init), PatchMixerAMMSE.apply_linear_filter(W, h_init), atol=1e-5)
