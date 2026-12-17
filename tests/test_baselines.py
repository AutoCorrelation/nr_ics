"""Unit tests for GPU pilot feature adapters, Sionna 2.2.1 baselines, and model base."""

from __future__ import annotations

import pytest
import torch

from src.baselines import (
    SionnaSSBEstimatorSuite,
    build_tr38901_covariance,
    estimate_noise_variance_blind,
)
from src.data.channel import ChannelConfig, generate_channel_batch
from src.features import (
    VALID_INPUT_REPRS,
    VALID_PILOT_MODES,
    build_model_inputs,
    extract_pilot_ls_grid,
    get_pilot_indices,
    get_pilot_indices_and_symbols,
)
from src.models import (
    MODEL_REGISTRY,
    BaseSSBChannelEstimator,
    build_model,
    count_parameters,
    register_model,
)
from src.standard.bch import generate_ssb_tx_grid_batch, pbch_decode_batch


def _nmse(h_hat: torch.Tensor, h_true: torch.Tensor) -> float:
    err = h_hat - h_true
    num = (err.real.square() + err.imag.square()).sum()
    den = (h_true.real.square() + h_true.imag.square()).sum().clamp(min=1e-12)
    return float((num / den).item())


def _ssb_tx_grid_fn(
    batch_size: int,
    num_bursts: int,
    pci: torch.Tensor,
    ssb_index: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    grids = []
    for i in range(batch_size):
        payload = torch.randint(0, 2, (1, 32), device=device, dtype=torch.int64)
        g = generate_ssb_tx_grid_batch(
            payload,
            pci=int(pci[i].item()),
            ssb_index=int(ssb_index[i].item()),
            device=device,
        )[0]
        grids.append(g.unsqueeze(0).expand(num_bursts, -1, -1))
    return torch.stack(grids, dim=0)


def _make_batch(
    *,
    channel_model: str,
    num_rx_ant: int,
    batch_size: int = 8,
    snr_db: float = 10.0,
    delay_spread_ns: float = 100.0,
    ue_speed_kmh: float = 30.0,
    num_bursts: int = 1,
    pci_range: tuple[int, int] = (0, 1007),
    device: str = "cuda:0",
):
    cfg = ChannelConfig(
        channel_models=(channel_model,),
        num_rx_ant=num_rx_ant,
        num_bursts=num_bursts,
        snr_db_range=(snr_db, snr_db),
        delay_spread_ns_range=(delay_spread_ns, delay_spread_ns),
        ue_speed_kmh_range=(ue_speed_kmh, ue_speed_kmh),
        pci_range=pci_range,
        device=device,
        seed=42,
    )
    return generate_channel_batch(cfg, batch_size=batch_size, tx_grid_fn=_ssb_tx_grid_fn)


def test_pilot_indices_and_symbols_counts(compute_device: str) -> None:
    expected_counts = {"dmrs_only": 144, "dmrs_sss": 271, "dmrs_pss_sss": 398}
    for mode, count in expected_counts.items():
        k_idx, l_idx = get_pilot_indices(pci=17, pilot_mode=mode, device=compute_device)
        assert k_idx.shape == (count,)
        assert l_idx.shape == (count,)
        assert str(k_idx.device) == compute_device

        k2, l2, syms = get_pilot_indices_and_symbols(
            pci=17, ssb_index=3, pilot_mode=mode, device=compute_device
        )
        assert torch.equal(k_idx, k2)
        assert torch.equal(l_idx, l2)
        assert syms.shape == (count,)
        assert syms.dtype == torch.complex64
        assert torch.allclose(syms.abs(), torch.ones(count, device=compute_device), atol=1e-5)


@pytest.mark.parametrize("input_repr", VALID_INPUT_REPRS)
@pytest.mark.parametrize("pilot_mode", VALID_PILOT_MODES)
def test_build_model_inputs_single_and_multiburst_gpu(
    input_repr: str, pilot_mode: str, compute_device: str
) -> None:
    expected_c = 3 if input_repr == "interp_mask_3ch" else 2
    expected_pilots = {"dmrs_only": 144, "dmrs_sss": 271, "dmrs_pss_sss": 398}[pilot_mode]

    # Single-burst [B, RxAnt, 240, 4]
    rx_single = torch.randn((4, 4, 240, 4), device=compute_device, dtype=torch.complex64)
    pci = torch.tensor([12, 13, 14, 15], device=compute_device, dtype=torch.int64)
    ssb_idx = torch.tensor([0, 1, 2, 3], device=compute_device, dtype=torch.int64)

    h_ls, mask = extract_pilot_ls_grid(rx_single, pci=pci, ssb_index=ssb_idx, pilot_mode=pilot_mode)
    assert h_ls.shape == (4, 4, 240, 4)
    assert mask.shape == (4, 4, 240, 4)
    assert str(h_ls.device) == compute_device
    assert int(mask[0, 0].sum().item()) == expected_pilots

    feat, scale = build_model_inputs(
        rx_single, pci=pci, ssb_index=ssb_idx, pilot_mode=pilot_mode, input_repr=input_repr
    )
    assert feat.shape == (4, 4, expected_c, 240, 4)
    assert feat.dtype == torch.float32
    assert str(feat.device) == compute_device
    assert torch.isfinite(feat).all()
    assert scale.shape == (4, 1, 1, 1)

    # Multi-burst [B, K, RxAnt, 240, 4]
    rx_multi = torch.randn((3, 2, 4, 240, 4), device=compute_device, dtype=torch.complex64)
    feat_m, scale_m = build_model_inputs(
        rx_multi, pci=[12, 13, 14], ssb_index=[0, 1, 2], pilot_mode=pilot_mode, input_repr=input_repr
    )
    assert feat_m.shape == (3, 2, 4, expected_c, 240, 4)
    assert scale_m.shape == (3, 1, 1, 1, 1)
    assert torch.isfinite(feat_m).all()


@pytest.mark.parametrize("num_rx_ant", [1, 4])
@pytest.mark.parametrize("pilot_mode", ["dmrs_only", "dmrs_pss_sss"])
@pytest.mark.parametrize("interpolation_type", ["nn", "lin_time_avg"])
def test_sionna_ls_estimator_modes(
    num_rx_ant: int, pilot_mode: str, interpolation_type: str, compute_device: str
) -> None:
    batch = _make_batch(
        channel_model="TDL-C",
        num_rx_ant=num_rx_ant,
        batch_size=4,
        snr_db=15.0,
        device=compute_device,
    )
    rx_ssb = batch.rx[:, 0]  # [B, RxAnt, 240, 4]
    h_true = batch.h_true[:, 0]

    suite = SionnaSSBEstimatorSuite(device=compute_device)
    h_est, err_var = suite.estimate_ls(
        rx_ssb,
        pci=batch.pci,
        ssb_index=batch.ssb_index,
        pilot_mode=pilot_mode,
        interpolation_type=interpolation_type,
    )
    assert h_est.shape == h_true.shape
    assert err_var.shape == h_true.shape
    assert str(h_est.device) == compute_device
    assert torch.isfinite(h_est).all()
    assert torch.isfinite(err_var).all()
    if not (interpolation_type == "lin_time_avg" and pilot_mode == "dmrs_pss_sss"):
        assert _nmse(h_est, h_true) < 0.25


@pytest.mark.parametrize("channel_model", ["TDL-C", "CDL-C"])
@pytest.mark.parametrize("num_rx_ant", [1, 4])
def test_lmmse_ordering_oracle_le_practical_le_ls(
    channel_model: str, num_rx_ant: int, compute_device: str
) -> None:
    ds_ns = 150.0 if channel_model == "TDL-C" else 500.0
    spd_kmh = 30.0 if channel_model == "TDL-C" else 100.0
    batch = _make_batch(
        channel_model=channel_model,
        num_rx_ant=num_rx_ant,
        batch_size=12,
        snr_db=10.0,
        delay_spread_ns=ds_ns,
        ue_speed_kmh=spd_kmh,
        device=compute_device,
    )
    rx_ssb = batch.rx[:, 0]
    h_true = batch.h_true[:, 0]

    suite = SionnaSSBEstimatorSuite(device=compute_device)
    h_ls, _ = suite.estimate_ls(
        rx_ssb, batch.pci, batch.ssb_index, pilot_mode="dmrs_only", interpolation_type="nn"
    )
    h_prac, _ = suite.estimate_lmmse_practical(
        rx_ssb, batch.pci, batch.ssb_index, pilot_mode="dmrs_only"
    )
    h_orac, _ = suite.estimate_lmmse_oracle(
        rx_ssb,
        batch.pci,
        batch.ssb_index,
        nv_true=batch.nv_true,
        channel_model=batch.channel_model,
        delay_spread_ns=batch.delay_spread_ns,
        speed_mps=batch.ue_speed_mps,
        pilot_mode="dmrs_only",
    )

    nmse_ls = _nmse(h_ls, h_true)
    nmse_prac = _nmse(h_prac, h_true)
    nmse_orac = _nmse(h_orac, h_true)

    assert nmse_orac <= nmse_prac + 1e-4
    assert nmse_prac <= nmse_ls + 1e-4


def test_mixed_pci_batching_matches_single_sample(compute_device: str) -> None:
    batch = _make_batch(
        channel_model="TDL-C",
        num_rx_ant=4,
        batch_size=4,
        snr_db=12.0,
        device=compute_device,
    )
    mixed_pci = torch.tensor([12, 13, 14, 15], device=compute_device, dtype=torch.int64)
    # Re-synthesize noiseless+noisy rx using mixed_pci so pilots match mixed_pci
    payload = torch.randint(0, 2, (4, 32), device=compute_device, dtype=torch.int64)
    tx_grids = torch.stack(
        [
            generate_ssb_tx_grid_batch(
                payload[i : i + 1], pci=int(mixed_pci[i].item()), ssb_index=int(batch.ssb_index[i].item()), device=compute_device
            )[0]
            for i in range(4)
        ],
        dim=0,
    )
    h_true = batch.h_true[:, 0]
    rx_ssb = h_true * tx_grids.unsqueeze(1) + 0.05 * (
        torch.randn_like(h_true.real) + 1j * torch.randn_like(h_true.real)
    ).to(torch.complex64)

    suite = SionnaSSBEstimatorSuite(device=compute_device)
    h_batched, e_batched = suite.estimate_lmmse_practical(
        rx_ssb, pci=mixed_pci, ssb_index=batch.ssb_index, noise_var=0.005
    )

    for i in range(4):
        h_single, e_single = suite.estimate_lmmse_practical(
            rx_ssb[i : i + 1],
            pci=mixed_pci[i : i + 1],
            ssb_index=batch.ssb_index[i : i + 1],
            noise_var=0.005,
        )
        assert torch.allclose(h_batched[i : i + 1], h_single, atol=1e-5)
        assert torch.allclose(e_batched[i : i + 1], e_single, atol=1e-5)


def test_equalize_pbch_1t1r_vs_1t4r_simo_gain_and_decode(compute_device: str) -> None:
    # Verify 4Rx SIMO combining improves effective noise variance (lower no_eff) vs 1Rx
    b1 = _make_batch(channel_model="TDL-C", num_rx_ant=1, batch_size=4, snr_db=10.0, device=compute_device)
    b4 = _make_batch(channel_model="TDL-C", num_rx_ant=4, batch_size=4, snr_db=10.0, device=compute_device)

    suite = SionnaSSBEstimatorSuite(device=compute_device)

    h1, e1 = suite.estimate_lmmse_practical(b1.rx[:, 0], b1.pci, b1.ssb_index)
    eq1, no1 = suite.equalize_pbch(b1.rx[:, 0], h1, e1, b1.pci, b1.nv_true)

    h4, e4 = suite.estimate_lmmse_practical(b4.rx[:, 0], b4.pci, b4.ssb_index)
    eq4, no4 = suite.equalize_pbch(b4.rx[:, 0], h4, e4, b4.pci, b4.nv_true)

    assert eq1.shape == (4, 432)
    assert no1.shape == (4, 432)
    assert eq4.shape == (4, 432)
    assert no4.shape == (4, 432)
    assert float(no4.mean().item()) < float(no1.mean().item())

    # Verify PBCH decode works with equalized output at clean SNR
    b4_clean = _make_batch(channel_model="TDL-C", num_rx_ant=4, batch_size=2, snr_db=20.0, device=compute_device)
    payload = torch.randint(0, 2, (2, 32), device=compute_device, dtype=torch.int64)
    pci_val = 42
    ssb_val = 1
    tx_grid = generate_ssb_tx_grid_batch(payload, pci=pci_val, ssb_index=ssb_val, device=compute_device)
    rx_clean = b4_clean.h_true[:, 0] * tx_grid.unsqueeze(1)
    h_c, e_c = suite.estimate_lmmse_practical(rx_clean, pci=pci_val, ssb_index=ssb_val, noise_var=1e-4)
    eq_c, no_c = suite.equalize_pbch(rx_clean, h_c, e_c, pci=pci_val, noise_var=1e-4)
    decoded, crc_ok = pbch_decode_batch(
        eq_c, pci=pci_val, ssb_index=ssb_val, noise_var=no_c, device=compute_device
    )
    assert torch.all(crc_ok)
    assert torch.equal(decoded, payload)


def test_blind_noise_variance_scale_covariance_and_multiburst(compute_device: str) -> None:
    batch = _make_batch(
        channel_model="TDL-C", num_rx_ant=4, batch_size=4, snr_db=10.0, num_bursts=2, device=compute_device
    )
    rx_single = batch.rx[:, 0]
    nv1 = estimate_noise_variance_blind(rx_single, batch.pci, batch.ssb_index)
    nv2 = estimate_noise_variance_blind(rx_single * 3.0, batch.pci, batch.ssb_index)
    assert nv1.shape == (4, 4)
    assert torch.allclose(nv2, nv1 * 9.0, rtol=1e-4, atol=1e-6)

    suite = SionnaSSBEstimatorSuite(device=compute_device)
    h_mb, e_mb = suite.estimate_multiburst(
        batch.rx, batch.pci, batch.ssb_index, method="lmmse_practical"
    )
    assert h_mb.shape == batch.h_true.shape
    assert e_mb.shape == batch.h_true.shape
    assert torch.isfinite(h_mb).all()

    for model_name in ("TDL-A", "CDL-C", "UMi", "UMa", "RMa"):
        cf, ct = build_tr38901_covariance(model_name, 100.0, 10.0, device=compute_device)
        assert cf.shape == (240, 240)
        assert ct.shape == (4, 4)
        assert torch.isfinite(cf).all()
        assert torch.isfinite(ct).all()


def test_model_base_and_registry(compute_device: str) -> None:
    @register_model("_test_dummy_identity_estimator", override=True)
    class _DummyEstimator(BaseSSBChannelEstimator):
        def __init__(self, in_channels: int = 2) -> None:
            super().__init__(in_channels=in_channels, out_channels=2)
            self.conv = torch.nn.Conv2d(in_channels, 2, kernel_size=1)

        def forward(self, x: torch.Tensor, **meta) -> torch.Tensor:
            return self.conv(x)

    assert "_test_dummy_identity_estimator" in MODEL_REGISTRY
    model = build_model("_test_dummy_identity_estimator", in_channels=3).to(compute_device)
    assert count_parameters(model) == 3 * 2 + 2

    x = torch.randn((2, 3, 240, 4), device=compute_device, dtype=torch.float32)
    scale = torch.full((2, 1, 1), 2.0, device=compute_device, dtype=torch.float32)
    y = model(x)
    assert y.shape == (2, 2, 240, 4)
    y_c = model.predict_complex(x, scale=scale)
    assert y_c.shape == (2, 240, 4)
    assert y_c.dtype == torch.complex64
