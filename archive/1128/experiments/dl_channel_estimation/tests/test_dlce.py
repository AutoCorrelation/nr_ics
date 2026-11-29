import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from dlce import complexity, dataset as ds, models as M, preprocessing as pre, ssb_geometry as geo  # noqa: E402

RUN = ROOT.parents[1] / "results" / "dl_channel_estimation" / "run_01"


def test_geometry_matches_matlab():
    fx = ROOT / "tests" / "geometry_fixture.h5"
    if not fx.exists():
        pytest.skip("run export_geometry_fixture.m first")
    with h5py.File(fx, "r") as f:
        ref = (f["ref_real"][()] + 1j * f["ref_imag"][()])  # (n, 144)
        idx, pb = f["idx"][()], f["pbch_idx"][()]
        pci, ibar = f["pci"][()].ravel().astype(int), f["ibar"][()].ravel().astype(int)
    for k in range(len(pci)):
        assert np.abs(geo.dmrs_reference(pci[k], ibar[k]) - ref[k]).max() < 1e-6
        assert np.array_equal(geo.pilot_linear_indices(pci[k]) + 1, idx[k].astype(int))
        mask = geo.pbch_data_mask(pci[k]).reshape(-1, order="F")
        assert np.array_equal(np.flatnonzero(mask) + 1, np.sort(pb[k].astype(int)))
        assert mask.sum() == 432


def _smooth_channel(b, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(240)[None, :, None]
    d = rng.uniform(-3, 3, (b, 1, 1))
    h = (0.8 + 0.2 * np.exp(-2j * np.pi * k * (3 + d) / 240)) * np.ones((1, 1, 4))
    return torch.as_tensor(h, dtype=torch.complex64)


@pytest.mark.parametrize("dphi", [-np.pi + 0.05, -2.9, -0.75, 0.0, 2.35, np.pi - 0.05])
def test_alignment_recovers_injected_phase_and_scale(dphi):
    b = 8
    h = _smooth_channel(b)
    v = torch.arange(b) % 4
    g, tau = 37.0, 3.0
    k = torch.arange(240).float()[None, :, None]
    l = (torch.arange(4).float() - 1)[None, None, :]
    rot = torch.exp(1j * (0.4 + dphi * l - 2 * np.pi * tau * k / 1024))
    lat = pre.lattice_from_full(g * h * rot, v)
    state = pre.estimate_state(lat, True)
    err = torch.remainder(state["dphi"] - dphi + np.pi, 2 * np.pi) - np.pi
    assert err.abs().max() < 0.05
    assert abs(float(state["s"].mean()) / g - 1.0) < 0.3
    full = g * h * rot
    back = pre.restore_channel(pre.align_full(full, state), state)
    assert (back - full).abs().max() < 1e-3 * g


def test_linear_interp_exact_on_linear_field():
    b = 4
    v = torch.arange(b)
    m = torch.arange(60).float()[None, :, None]
    t = torch.arange(3).float()[None, None, :]
    lat = torch.complex(0.3 * m + 0.2 * t + 1.0, 0.1 * m - 0.4 * t)
    lat = lat.expand(b, -1, -1).clone() * torch.as_tensor(geo.lattice_mask())[None]
    out = geo.ls_linear_interp_2d(lat, v)
    k = torch.arange(240).float()
    for i in range(b):
        mm = (k - i) / 4.0  # pilot index at subcarrier k (frequency edges hold)
        mm = mm.clamp(0, 59)
        exp_re = 0.3 * mm[:, None] + 0.2 * (torch.arange(4).float()[None, :] - 1) + 1.0
        # inside the spans where lattice is valid for all 3 symbols (outside the SSS gap)
        sel = (k >= 4 + i) & (k <= 40)
        assert torch.allclose(out[i, sel, :].real, exp_re[sel], atol=1e-4)


@pytest.mark.parametrize("key,params", [("reesnet", 55850), ("dnn", 535094), ("lightdncnn", 38434)])
def test_models_forward_backward_all_shifts(key, params):
    model = M.build(key)
    assert sum(p.numel() for p in model.parameters()) == params
    b = 8
    lat = torch.complex(torch.randn(b, 60, 3), torch.randn(b, 60, 3))
    v = torch.arange(b) % 4
    out = model(lat, v)
    assert out.shape == (b, 240, 4) and torch.isfinite(out).all()
    out.abs().pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_reesnet_shift_equivariance():
    torch.manual_seed(0)
    model = M.build("reesnet").eval()
    lat = torch.complex(torch.randn(1, 60, 3), torch.randn(1, 60, 3))
    with torch.no_grad():
        o0 = model(lat, torch.tensor([0]))
        o2 = model(lat, torch.tensor([2]))
    assert torch.allclose(o0[:, :-2], o2[:, 2:], atol=1e-5)


def test_complexity_counts():
    p, macs, fl = complexity.profile_model(M.build("reesnet"))
    assert p == 55850 and macs > 1e6 and fl > 2 * macs
    p, macs, _ = complexity.profile_model(M.build("dnn"))
    assert macs == 288 * 500 + 500 * 250 + 250 * 120 + 120 * 1944


def test_hdf5_axis_contract_roundtrip(tmp_path):
    h = (np.random.randn(5, 240, 4) + 1j * np.random.randn(5, 240, 4)).astype(np.complex64)
    with h5py.File(tmp_path / "x.h5", "w") as f:
        ds.write_complex(f, "/h", h)
        assert f["/h_real"].shape == (5, 4, 240)  # MATLAB sees [240 4 5]
    with h5py.File(tmp_path / "x.h5", "r") as f:
        assert np.array_equal(ds.read_complex(f, "/h"), h)


def test_matlab_offline_dataset_axes():
    fx = RUN / "offline_test_dataset.h5"
    if not fx.exists():
        pytest.skip("offline dataset not built")
    with h5py.File(fx, "r") as f:
        rx = ds.read_complex(f, "/rx")
        h = ds.read_complex(f, "/h_true")
        pci, ibar = ds.read_vec(f, "/pci").astype(int), ds.read_vec(f, "/ibar").astype(int)
        snr, ch = ds.read_vec(f, "/snr_db"), ds.read_vec(f, "/channel_id")
    sel = np.flatnonzero((snr == 15) & (ch == 1))[:20]  # AWGN, 15 dB: H = 1
    lat, _, _ = pre.prepare(torch.as_tensor(rx[sel]), pci[sel], ibar[sel], False)
    assert np.abs(h[sel] - 1).max() < 1e-5
    mask = torch.as_tensor(geo.lattice_mask())
    ls = (lat * mask).sum((1, 2)) / mask.sum()
    assert (ls.abs() > 0.5).all()  # normalised pilots coherent: axes and DM-RS reference are right
    raw = rx[sel][:, geo.pilot_subcarriers(0)[:0]]  # shape check only
    assert rx.shape[1:] == (240, 4)
