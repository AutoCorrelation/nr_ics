"""GPU-native Hybrid Offline Clean Time-Domain Channel Bank + Online GPU Augmentation.

Generates a split-isolated clean, noiseless, pre-CFO, pre-STO time-domain
training bank once, and applies exact GPU-native CFO, AWGN, integer+fractional
STO, random carrier phase, and RX gain augmentations on the fly per epoch.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, Union

from sionna.phy import channel as sc
import torch

from src.data.channel import (
    ChannelConfig,
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    SionnaSSBChannelGenerator,
)
from src.data.dataset import (
    SPLIT_OFFSETS,
    SPLIT_SEED_OFFSETS,
    SionnaStreamingDataset,
)
from src.features.pilots import (
    _get_pss_cached,
    _pbch_dmrs_sequence_batch_gpu,
    _sss_sequence_batch_gpu,
)
from src.standard.bch import (
    BCH_E,
    _G_TABLE,
    _get_device_tables,
    _get_tx_blocks,
    bch_payload_generate,
    bch_payload_interleave,
)
from src.standard.sequences import gold_sequence_batch, ssb_re_indices
from src.utils.device import resolve_device
from src.utils.logging import get_logger
from src.utils.seed import DEFAULT_SEED, set_global_seed


def _load_channel_config(
    config_or_path: Union[str, Path, Mapping[str, Any], ChannelConfig],
    *,
    device: Optional[str] = None,
    seed: Optional[int] = None,
    domain: Optional[str] = None,
    num_bursts: Optional[int] = None,
) -> ChannelConfig:
    if isinstance(config_or_path, ChannelConfig):
        cfg_dict = config_or_path.to_dict()
    elif isinstance(config_or_path, (str, Path)):
        cfg_dict = ChannelConfig.from_json(config_or_path).to_dict()
    elif isinstance(config_or_path, Mapping):
        cfg_dict = ChannelConfig.from_dict(config_or_path).to_dict()
    else:
        raise TypeError(f"Unsupported config_or_path type: {type(config_or_path).__name__}")

    if domain is not None:
        cfg_dict["domain"] = str(domain)
    if num_bursts is not None:
        cfg_dict["num_bursts"] = int(num_bursts)
    if device is not None:
        cfg_dict["device"] = resolve_device(device)
    if seed is not None:
        cfg_dict["seed"] = int(seed)
    return ChannelConfig.from_dict(cfg_dict)


def _generate_3gpp_ssb_tx_grids_vectorized(
    payload_bits: torch.Tensor,
    pci: torch.Tensor,
    ssb_index: torch.Tensor,
    *,
    l_max: int = 8,
    n_hf: int = 0,
    device: torch.device,
) -> torch.Tensor:
    """Fully batched GPU 3GPP TS 38.211/38.212 SSB TX grid generator across mixed PCIs."""
    dev_str = resolve_device(device)
    batch_size = int(payload_bits.shape[0])
    pci_t = pci.to(device=device, dtype=torch.int64).reshape(-1)
    ssb_t = ssb_index.to(device=device, dtype=torch.int64).reshape(-1)

    tables = _get_device_tables(dev_str)
    crc_enc, polar_enc, mapper = _get_tx_blocks(dev_str)

    # 1. BCH payload interleave + TS 38.212 Sec. 7.1.2 scrambling (single batched Gold call)
    a_bar = bch_payload_interleave(payload_bits.to(device=device, dtype=torch.int64), l_max=l_max)
    pos_t = tables["scr_pos_64"] if l_max == 64 else tables["scr_pos_4_8"]
    m_len = int(pos_t.numel())
    num_hyp = 4 if l_max == 4 else 8
    gold_len = max(4 * m_len, num_hyp * BCH_E)

    # Same c_init=pci is used by both BCH payload scrambling and PBCH bit scrambling!
    c_pci = gold_sequence_batch(gold_len, c_init=pci_t, device=device, dtype=torch.int64)

    nu_bch = (2 * a_bar[:, _G_TABLE[7]] + a_bar[:, _G_TABLE[8]]).to(torch.int64)
    bch_offsets = nu_bch.unsqueeze(1) * m_len + torch.arange(m_len, device=device, dtype=torch.int64).unsqueeze(0)
    s_bch = torch.gather(c_pci, 1, bch_offsets)
    a_scr = a_bar.clone()
    a_scr[:, pos_t] = a_scr[:, pos_t] ^ s_bch

    # 2. Batched CRC24C + Polar encoding + sub-block interleaving + circular buffer rate matching
    u_crc = crc_enc(a_scr.to(dtype=torch.float32))
    u_il = u_crc[:, tables["ind_iil"]]
    d = polar_enc(u_il)
    e_bits = d[:, tables["ind_sb"]][:, tables["rep_idx"]].to(dtype=torch.int64)

    # 3. Batched TS 38.211 Sec. 7.3.3.1 PBCH bit scrambling + QPSK mapping
    nu_ssb = ssb_t % num_hyp
    pbch_offsets = nu_ssb.unsqueeze(1) * BCH_E + torch.arange(BCH_E, device=device, dtype=torch.int64).unsqueeze(0)
    scr_pbch = torch.gather(c_pci, 1, pbch_offsets)
    pbch_syms = mapper((e_bits ^ scr_pbch).to(dtype=torch.float32)).to(dtype=torch.complex64)

    # 4. Batched DM-RS, SSS, and PSS mapping onto [B, 240, 4]
    dmrs_syms = _pbch_dmrs_sequence_batch_gpu(pci_t, ssb_t, l_max=l_max, n_hf=n_hf)
    sss_syms = _sss_sequence_batch_gpu(pci_t)

    grids = torch.zeros((batch_size, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), device=device, dtype=torch.complex64)
    idx0 = ssb_re_indices(pci=0, device=device)
    k_pss, l_pss = idx0["pss"]
    k_sss, l_sss = idx0["sss"]
    grids[:, k_sss, l_sss] = sss_syms

    nid2_all = pci_t % 3
    for nid2 in (0, 1, 2):
        sel = torch.nonzero(nid2_all == nid2, as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        pss_seq = _get_pss_cached(nid2, dev_str)
        grids[sel.unsqueeze(1), k_pss.unsqueeze(0), l_pss.unsqueeze(0)] = pss_seq.unsqueeze(0)

    v_all = pci_t % 4
    for v in (0, 1, 2, 3):
        sel = torch.nonzero(v_all == v, as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        idx_v = ssb_re_indices(pci=v, device=device)
        k_pbch, l_pbch = idx_v["pbch"]
        k_dmrs, l_dmrs = idx_v["dmrs"]
        grids[sel.unsqueeze(1), k_pbch.unsqueeze(0), l_pbch.unsqueeze(0)] = pbch_syms[sel]
        grids[sel.unsqueeze(1), k_dmrs.unsqueeze(0), l_dmrs.unsqueeze(0)] = dmrs_syms[sel]

    return grids


def _make_3gpp_ssb_tx_grid_fn(
    l_max: int = 8,
    n_hf: int = 0,
    seed: int = DEFAULT_SEED,
):
    """Create a vectorized GPU ``tx_grid_fn`` generating real 3GPP BCH/PBCH + PSS/SSS/DM-RS SSB grids."""
    state = {"step": 0}

    def _tx_grid_fn(
        batch_size: int,
        num_bursts: int,
        pci: torch.Tensor,
        ssb_index: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) + state["step"] * 7919)
        state["step"] += 1

        mib = torch.randint(0, 2, (batch_size, 24), device=device, dtype=torch.int64, generator=gen)
        sfn = torch.randint(0, 1024, (batch_size,), device=device, dtype=torch.int64, generator=gen)
        payload = bch_payload_generate(
            mib_bits=mib,
            sfn=sfn,
            n_hf=n_hf,
            ssb_index=ssb_index,
            l_max=l_max,
        )

        grids = _generate_3gpp_ssb_tx_grids_vectorized(
            payload_bits=payload,
            pci=pci,
            ssb_index=ssb_index,
            l_max=l_max,
            n_hf=n_hf,
            device=device,
        )
        return grids.unsqueeze(1).expand(batch_size, num_bursts, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS).contiguous()

    return _tx_grid_fn


@torch.no_grad()
def generate_time_domain_base_bank(
    config_or_path: Union[str, Path, Mapping[str, Any], ChannelConfig],
    *,
    num_realizations: int,
    batch_size: int = 64,
    output_path: Optional[Union[str, Path]] = None,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
    l_max: int = 8,
    n_hf: int = 0,
) -> Dict[str, Any]:
    """Generate a clean, noiseless, pre-CFO, pre-STO time-domain channel bank for training."""
    if num_realizations < 1:
        raise ValueError("num_realizations must be >= 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    cfg = _load_channel_config(
        config_or_path,
        device=device,
        seed=seed,
        domain="time",
        num_bursts=1,
    )
    gen = SionnaSSBChannelGenerator(cfg)
    dev = gen.device
    tx_grid_fn = _make_3gpp_ssb_tx_grid_fn(l_max=l_max, n_hf=n_hf, seed=int(seed))

    num_batches = math.ceil(num_realizations / batch_size)
    y_td_list: List[torch.Tensor] = []
    h_clean_list: List[torch.Tensor] = []
    tx_grid_list: List[torch.Tensor] = []
    pci_list: List[torch.Tensor] = []
    ssb_index_list: List[torch.Tensor] = []
    rid_list: List[torch.Tensor] = []
    ds_list: List[torch.Tensor] = []
    doppler_list: List[torch.Tensor] = []
    speed_list: List[torch.Tensor] = []
    model_names_all: List[str] = []

    logger = get_logger("nr_ics.data.hybrid_augmentation")
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    speed_bin_step = max(cfg.speed_bin_mps, 1e-3)
    n_td_out = gen._td_num_samples + gen._l_tot - 1

    for idx in range(num_batches):
        cur_b = min(batch_size, num_realizations - idx * batch_size)
        if idx == 0 or (idx + 1) % 32 == 0 or (idx + 1) == num_batches:
            logger.info(
                "generate_time_domain_base_bank: batch %d/%d (%d/%d realizations)",
                idx + 1,
                num_batches,
                min((idx + 1) * batch_size, num_realizations),
                num_realizations,
            )
        start_rid = SPLIT_OFFSETS["train"] + idx * batch_size
        batch_seed = int(seed) + SPLIT_SEED_OFFSETS["train"] + idx
        set_global_seed(batch_seed)
        g = torch.Generator(device=dev)
        g.manual_seed(batch_seed)

        params = gen._sample_parameters(cur_b, start_rid, g)
        tx_grid_4d = tx_grid_fn(cur_b, 1, params["pci"], params["ssb_index"], dev)
        ds_actual = params["delay_spread_ns"].clone()

        h_t_all = torch.empty(
            (cur_b, 1, cfg.num_rx_ant, n_td_out, gen._l_tot),
            dtype=torch.complex64,
            device=dev,
        )

        groups: Dict[Tuple[str, float], List[int]] = {}
        speeds_list = params["ue_speed_mps"].tolist()
        for i, (m_name, spd) in enumerate(zip(params["model_names"], speeds_list)):
            q_spd = round(spd / speed_bin_step) * speed_bin_step
            groups.setdefault((m_name, q_spd), []).append(i)

        for (m_name, _), idxs in groups.items():
            h_t_grp, ds_grp = gen._generate_cir_group_time(
                m_name,
                idxs,
                params["delay_spread_ns"],
                params["ue_speed_mps"],
            )
            idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
            h_t_all[idx_t] = h_t_grp
            ds_actual[idx_t] = ds_grp

        adj_re = torch.randint(0, 2, (cur_b, 1, 2, SSB_NUM_SUBCARRIERS), device=dev, generator=g)
        adj_im = torch.randint(0, 2, (cur_b, 1, 2, SSB_NUM_SUBCARRIERS), device=dev, generator=g)
        adj_syms = torch.complex(adj_re.float() * 2.0 - 1.0, adj_im.float() * 2.0 - 1.0) * inv_sqrt2

        full_grid = torch.zeros(
            (cur_b, 1, gen._td_syms_per_burst, cfg.n_fft),
            dtype=torch.complex64,
            device=dev,
        )
        full_grid[:, :, 0, gen._ssb_sc_start : gen._ssb_sc_end] = adj_syms[:, :, 0, :]
        full_grid[:, :, 1:5, gen._ssb_sc_start : gen._ssb_sc_end] = tx_grid_4d.permute(0, 1, 3, 2)
        full_grid[:, :, 5, gen._ssb_sc_start : gen._ssb_sc_end] = adj_syms[:, :, 1, :]

        x_td = gen._ofdm_mod(full_grid[:, 0:1, :, :].unsqueeze(1))
        h_t_k = h_t_all[:, 0, :, :, :].unsqueeze(1).unsqueeze(3).unsqueeze(4)
        y_td_clean = gen._apply_td(x_td, h_t_k)[:, 0, :, :]

        h_ofdm_6 = sc.time_to_ofdm_channel(h_t_k, gen._rg_6sym, l_min=gen._l_min)
        h_clean = h_ofdm_6[:, 0, :, 0, 0, 1:5, gen._ssb_sc_start : gen._ssb_sc_end].permute(0, 1, 3, 2).contiguous()

        y_td_list.append(y_td_clean.to(torch.complex64).detach().cpu())
        h_clean_list.append(h_clean.to(torch.complex64).detach().cpu())
        tx_grid_list.append(tx_grid_4d[:, 0, :, :].to(torch.complex64).detach().cpu())
        pci_list.append(params["pci"].to(torch.int64).detach().cpu())
        ssb_index_list.append(params["ssb_index"].to(torch.int64).detach().cpu())
        rid_list.append(params["realization_id"].to(torch.int64).detach().cpu())
        ds_list.append(ds_actual.to(torch.float32).detach().cpu())
        doppler_list.append(params["doppler_hz"].to(torch.float32).detach().cpu())
        speed_list.append(params["ue_speed_mps"].to(torch.float32).detach().cpu())
        model_names_all.extend(params["model_names"])

    payload: Dict[str, Any] = {
        "y_td_clean": torch.cat(y_td_list, dim=0)[:num_realizations].contiguous(),
        "h_clean": torch.cat(h_clean_list, dim=0)[:num_realizations].contiguous(),
        "tx_grid": torch.cat(tx_grid_list, dim=0)[:num_realizations].contiguous(),
        "pci": torch.cat(pci_list, dim=0)[:num_realizations].contiguous(),
        "ssb_index": torch.cat(ssb_index_list, dim=0)[:num_realizations].contiguous(),
        "realization_id": torch.cat(rid_list, dim=0)[:num_realizations].contiguous(),
        "delay_spread_ns": torch.cat(ds_list, dim=0)[:num_realizations].contiguous(),
        "doppler_hz": torch.cat(doppler_list, dim=0)[:num_realizations].contiguous(),
        "ue_speed_mps": torch.cat(speed_list, dim=0)[:num_realizations].contiguous(),
        "channel_model": model_names_all[:num_realizations],
        "split": "train",
        "meta": {
            "n_fft": int(cfg.n_fft),
            "n_cp": int(cfg.n_cp),
            "sampling_frequency_hz": float(cfg.sampling_frequency_hz),
            "subcarrier_spacing_hz": float(cfg.subcarrier_spacing_hz),
            "carrier_frequency_hz": float(cfg.carrier_frequency_hz),
            "l_min": int(gen._l_min),
            "l_max": int(gen._l_max),
            "l_tot": int(gen._l_tot),
            "ssb_sc_start": int(gen._ssb_sc_start),
            "ssb_sc_end": int(gen._ssb_sc_end),
            "seed": int(seed),
            "l_max_ssb": int(l_max),
            "n_hf": int(n_hf),
            "channel_config": cfg.to_dict(),
        },
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_p)

    return payload


@torch.no_grad()
def generate_fixed_eval_split(
    config_or_path: Union[str, Path, Mapping[str, Any], ChannelConfig],
    *,
    split: str,
    num_realizations: int,
    batch_size: int = 64,
    output_path: Optional[Union[str, Path]] = None,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
    l_max: int = 8,
    n_hf: int = 0,
) -> Dict[str, Any]:
    """Generate a deterministic, split-isolated ``val`` or ``test`` cache compatible with ``SSBCachedDataset``."""
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}.")
    if num_realizations < 1:
        raise ValueError("num_realizations must be >= 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    cfg = _load_channel_config(
        config_or_path,
        device=device,
        seed=seed,
        num_bursts=1,
    )
    num_batches = math.ceil(num_realizations / batch_size)
    tx_grid_fn = _make_3gpp_ssb_tx_grid_fn(
        l_max=l_max,
        n_hf=n_hf,
        seed=int(seed) + SPLIT_SEED_OFFSETS[split],
    )
    dataset = SionnaStreamingDataset(
        cfg,
        split=split,
        batch_size=batch_size,
        num_batches=num_batches,
        mode="single_ssb",
        seed=int(seed),
        tx_grid_fn=tx_grid_fn,
    )

    batches = [b for b in dataset]
    rx = torch.cat([b.rx.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    h_true = torch.cat([b.h_true.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    tx_grid = torch.cat([b.tx_grid.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    nv_true = torch.cat([b.nv_true.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    pci = torch.cat([b.pci.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    ssb_index = torch.cat([b.ssb_index.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    realization_id = torch.cat([b.realization_id.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    snr_db = torch.cat([b.snr_db.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    delay_spread_ns = torch.cat([b.delay_spread_ns.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    doppler_hz = torch.cat([b.doppler_hz.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    ue_speed_mps = torch.cat([b.ue_speed_mps.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    cfo_hz = torch.cat([b.cfo_hz.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()
    sto_samples = torch.cat([b.sto_samples.detach().cpu() for b in batches], dim=0)[:num_realizations].contiguous()

    models: List[str] = []
    for b in batches:
        models.extend(b.channel_model)
    models = models[:num_realizations]

    payload: Dict[str, Any] = {
        "rx": rx,
        "h_true": h_true,
        "tx_grid": tx_grid,
        "nv_true": nv_true,
        "pci": pci,
        "ssb_index": ssb_index,
        "realization_id": realization_id,
        "snr_db": snr_db,
        "delay_spread_ns": delay_spread_ns,
        "doppler_hz": doppler_hz,
        "ue_speed_mps": ue_speed_mps,
        "cfo_hz": cfo_hz,
        "sto_samples": sto_samples,
        "channel_model": models,
        "split": [split] * num_realizations,
        "frame_group_id": [str(int(r)) for r in realization_id.tolist()],
        "mode": "single_ssb",
        "meta": {
            "split": split,
            "seed": int(seed),
            "channel_config": cfg.to_dict(),
        },
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_p)

    return payload


def _apply_td_aug_impl(
    y_td_clean: torch.Tensor,
    h_clean: torch.Tensor,
    *,
    n_fft: int,
    n_cp: int,
    fs: float,
    l_min: int,
    ssb_sc_start: int,
    ssb_sc_end: int,
    t_samp: torch.Tensor,
    fft_offsets: torch.Tensor,
    k_ssb_rel: torch.Tensor,
    t_sym_centers: torch.Tensor,
    snr_db: torch.Tensor,
    cfo_hz: torch.Tensor,
    sto_samples: torch.Tensor,
    phase0_rad: Optional[torch.Tensor] = None,
    rx_gain_lin: Optional[torch.Tensor] = None,
    noise_td: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = y_td_clean.device
    batch_size, num_rx_ant, n_td_out = y_td_clean.shape

    snr_db = snr_db.to(device=dev, dtype=torch.float32)
    cfo_hz = cfo_hz.to(device=dev, dtype=torch.float32)
    sto_samples = sto_samples.to(device=dev, dtype=torch.float32)

    y_td = y_td_clean.to(torch.complex64)
    h_eff = h_clean.to(torch.complex64)

    if phase0_rad is not None:
        p0 = phase0_rad.to(device=dev, dtype=torch.float32)
        rot0 = torch.complex(torch.cos(p0), torch.sin(p0))
        y_td = y_td * rot0.view(batch_size, 1, 1)
        h_eff = h_eff * rot0.view(batch_size, 1, 1, 1)

    cfo_phase_td = 2.0 * math.pi * cfo_hz.view(batch_size, 1) * t_samp.view(1, n_td_out)
    cfo_rot_td = torch.complex(torch.cos(cfo_phase_td), torch.sin(cfo_phase_td)).view(batch_size, 1, n_td_out)
    y_td = y_td * cfo_rot_td

    nv_base = torch.pow(10.0, -snr_db / 10.0).to(torch.float32)
    if noise_td is None:
        std_re = torch.sqrt(nv_base * 0.5).view(batch_size, 1, 1)
        n_re = torch.randn(y_td.shape, device=dev, dtype=torch.float32, generator=generator) * std_re
        n_im = torch.randn(y_td.shape, device=dev, dtype=torch.float32, generator=generator) * std_re
        y_td = y_td + torch.complex(n_re, n_im)
    else:
        y_td = y_td + noise_td.to(device=dev, dtype=torch.complex64) * torch.sqrt(nv_base).view(batch_size, 1, 1)

    sym_len = n_fft + n_cp
    sto_int = torch.round(sto_samples).to(torch.int64)
    sto_frac = sto_samples - sto_int.float()
    max_idx = n_td_out - 1

    sym_grids: List[torch.Tensor] = []
    for sym_l in range(1, 5):
        base_start = (-l_min) + sym_l * sym_len + n_cp
        starts = (base_start + sto_int).view(batch_size, 1)
        win_idx = torch.clamp(starts + fft_offsets.view(1, n_fft), 0, max_idx)
        win_idx_exp = win_idx.view(batch_size, 1, n_fft).expand(batch_size, num_rx_ant, n_fft)
        y_win = torch.gather(y_td, dim=-1, index=win_idx_exp)
        y_fd = torch.fft.fftshift(torch.fft.fft(y_win, dim=-1, norm="ortho"), dim=-1)
        sym_grids.append(y_fd[:, :, ssb_sc_start:ssb_sc_end])

    rx = torch.stack(sym_grids, dim=-1)
    frac_phase = (
        2.0
        * math.pi
        * k_ssb_rel.view(1, 1, SSB_NUM_SUBCARRIERS, 1)
        * sto_frac.view(batch_size, 1, 1, 1)
        / float(n_fft)
    )
    rx = rx * torch.complex(torch.cos(frac_phase), torch.sin(frac_phase))

    sto_phase_all = (
        2.0
        * math.pi
        * k_ssb_rel.view(1, 1, SSB_NUM_SUBCARRIERS, 1)
        * sto_samples.view(batch_size, 1, 1, 1)
        / float(n_fft)
    )
    cfo_phase_eff = 2.0 * math.pi * cfo_hz.view(batch_size, 1, 1, 1) * t_sym_centers
    eff_phase = sto_phase_all + cfo_phase_eff
    h_eff = h_eff * torch.complex(torch.cos(eff_phase), torch.sin(eff_phase))

    if rx_gain_lin is not None:
        gain = rx_gain_lin.to(device=dev, dtype=torch.float32)
        rx = rx * gain.view(batch_size, 1, 1, 1)
        h_eff = h_eff * gain.view(batch_size, 1, 1, 1)
        nv_eff = nv_base * (gain ** 2)
    else:
        nv_eff = nv_base

    return rx.to(torch.complex64), h_eff.to(torch.complex64), nv_eff.to(torch.float32)


def apply_time_domain_online_augmentation(
    y_td_clean: torch.Tensor,
    h_clean: torch.Tensor,
    *,
    meta: Mapping[str, Any],
    snr_db: torch.Tensor,
    cfo_hz: torch.Tensor,
    sto_samples: torch.Tensor,
    phase0_rad: Optional[torch.Tensor] = None,
    rx_gain_lin: Optional[torch.Tensor] = None,
    noise_td: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply GPU-native CFO, AWGN, STO, phase0, and RX gain to clean time-domain signals."""
    dev = y_td_clean.device
    n_td_out = int(y_td_clean.shape[-1])
    n_fft = int(meta["n_fft"])
    n_cp = int(meta["n_cp"])
    fs = float(meta["sampling_frequency_hz"])
    l_min = int(meta["l_min"])
    ssb_sc_start = int(meta["ssb_sc_start"])
    ssb_sc_end = int(meta["ssb_sc_end"])

    sym_len = n_fft + n_cp
    t_samp = torch.arange(n_td_out, dtype=torch.float32, device=dev) / fs
    fft_offsets = torch.arange(n_fft, dtype=torch.int64, device=dev)
    k_ssb_rel = torch.arange(
        -SSB_NUM_SUBCARRIERS // 2,
        SSB_NUM_SUBCARRIERS // 2,
        dtype=torch.float32,
        device=dev,
    )
    sym_l_t = torch.arange(1, 5, dtype=torch.float32, device=dev).view(1, 1, 1, 4)
    t_sym_centers = (sym_l_t * sym_len + n_cp + 0.5 * n_fft) / fs

    return _apply_td_aug_impl(
        y_td_clean,
        h_clean,
        n_fft=n_fft,
        n_cp=n_cp,
        fs=fs,
        l_min=l_min,
        ssb_sc_start=ssb_sc_start,
        ssb_sc_end=ssb_sc_end,
        t_samp=t_samp,
        fft_offsets=fft_offsets,
        k_ssb_rel=k_ssb_rel,
        t_sym_centers=t_sym_centers,
        snr_db=snr_db,
        cfo_hz=cfo_hz,
        sto_samples=sto_samples,
        phase0_rad=phase0_rad,
        rx_gain_lin=rx_gain_lin,
        noise_td=noise_td,
        generator=generator,
    )


def _sample_uniform_range(
    bounds: Tuple[float, float],
    batch_size: int,
    device: torch.device,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    lo, hi = float(bounds[0]), float(bounds[1])
    if hi <= lo:
        return torch.full((batch_size,), lo, dtype=torch.float32, device=device)
    u = torch.rand((batch_size,), dtype=torch.float32, device=device, generator=generator)
    return lo + (hi - lo) * u


class TimeDomainOnlineAugmenter:
    """Low-overhead GPU online augmenter with pre-cached FFT/phase geometry tensors."""

    def __init__(
        self,
        meta: Mapping[str, Any],
        *,
        snr_db_range: Tuple[float, float] = (-10.0, 20.0),
        cfo_hz_range: Tuple[float, float] = (-500.0, 500.0),
        sto_samples_range: Tuple[float, float] = (-4.0, 4.0),
        positive_late_fft_window: bool = True,
        enable_random_phase: bool = True,
        rx_gain_db_range: Tuple[float, float] = (0.0, 0.0),
        device: str = "auto",
    ) -> None:
        self.meta = dict(meta)
        self.snr_db_range = (float(snr_db_range[0]), float(snr_db_range[1]))
        self.cfo_hz_range = (float(cfo_hz_range[0]), float(cfo_hz_range[1]))
        self.sto_samples_range = (float(sto_samples_range[0]), float(sto_samples_range[1]))
        self.positive_late_fft_window = bool(positive_late_fft_window)
        self.enable_random_phase = bool(enable_random_phase)
        self.rx_gain_db_range = (float(rx_gain_db_range[0]), float(rx_gain_db_range[1]))
        self.device = torch.device(resolve_device(device))

        self.n_fft = int(self.meta["n_fft"])
        self.n_cp = int(self.meta["n_cp"])
        self.fs = float(self.meta["sampling_frequency_hz"])
        self.l_min = int(self.meta["l_min"])
        self.ssb_sc_start = int(self.meta["ssb_sc_start"])
        self.ssb_sc_end = int(self.meta["ssb_sc_end"])

        sym_len = self.n_fft + self.n_cp
        l_tot = int(self.meta.get("l_tot", int(self.meta["l_max"]) - self.l_min + 1))
        n_td_default = 6 * sym_len + l_tot - 1

        self.t_samp = torch.arange(n_td_default, dtype=torch.float32, device=self.device) / self.fs
        self.fft_offsets = torch.arange(self.n_fft, dtype=torch.int64, device=self.device)
        self.k_ssb_rel = torch.arange(
            -SSB_NUM_SUBCARRIERS // 2,
            SSB_NUM_SUBCARRIERS // 2,
            dtype=torch.float32,
            device=self.device,
        )
        sym_l_t = torch.arange(1, 5, dtype=torch.float32, device=self.device).view(1, 1, 1, 4)
        self.t_sym_centers = (sym_l_t * sym_len + self.n_cp + 0.5 * self.n_fft) / self.fs

    @classmethod
    def from_channel_config(
        cls,
        cfg: ChannelConfig,
        meta: Mapping[str, Any],
        *,
        enable_random_phase: bool = True,
        device: Optional[str] = None,
    ) -> "TimeDomainOnlineAugmenter":
        if cfg.cfo_ppm_range is not None:
            cfo_hz_range = (
                float(cfg.cfo_ppm_range[0]) * 1e-6 * float(cfg.carrier_frequency_hz),
                float(cfg.cfo_ppm_range[1]) * 1e-6 * float(cfg.carrier_frequency_hz),
            )
        else:
            cfo_hz_range = cfg.cfo_hz_range

        return cls(
            meta=meta,
            snr_db_range=cfg.snr_db_range,
            cfo_hz_range=cfo_hz_range,
            sto_samples_range=cfg.sto_samples_range,
            positive_late_fft_window=cfg.positive_late_fft_window,
            enable_random_phase=enable_random_phase,
            rx_gain_db_range=cfg.rx_gain_db_range,
            device=cfg.device if device is None else device,
        )

    @torch.no_grad()
    def augment_batch(
        self,
        y_td_clean: torch.Tensor,
        h_clean: torch.Tensor,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        dev = self.device
        y_td_dev = y_td_clean.to(dev)
        h_clean_dev = h_clean.to(dev)
        batch_size = int(y_td_dev.shape[0])
        n_td_out = int(y_td_dev.shape[-1])

        if self.t_samp.shape[0] != n_td_out:
            self.t_samp = torch.arange(n_td_out, dtype=torch.float32, device=dev) / self.fs

        snr_db = _sample_uniform_range(self.snr_db_range, batch_size, dev, generator)
        cfo_hz = _sample_uniform_range(self.cfo_hz_range, batch_size, dev, generator)
        sto_samples = _sample_uniform_range(self.sto_samples_range, batch_size, dev, generator)
        if not self.positive_late_fft_window:
            sto_samples = -sto_samples

        if self.enable_random_phase:
            phase0_rad = _sample_uniform_range((0.0, 2.0 * math.pi), batch_size, dev, generator)
        else:
            phase0_rad = torch.zeros((batch_size,), dtype=torch.float32, device=dev)

        rx_gain_db = _sample_uniform_range(self.rx_gain_db_range, batch_size, dev, generator)
        rx_gain_lin = torch.pow(10.0, rx_gain_db / 20.0)

        rx, h_true, nv_true = _apply_td_aug_impl(
            y_td_dev,
            h_clean_dev,
            n_fft=self.n_fft,
            n_cp=self.n_cp,
            fs=self.fs,
            l_min=self.l_min,
            ssb_sc_start=self.ssb_sc_start,
            ssb_sc_end=self.ssb_sc_end,
            t_samp=self.t_samp,
            fft_offsets=self.fft_offsets,
            k_ssb_rel=self.k_ssb_rel,
            t_sym_centers=self.t_sym_centers,
            snr_db=snr_db,
            cfo_hz=cfo_hz,
            sto_samples=sto_samples,
            phase0_rad=phase0_rad,
            rx_gain_lin=rx_gain_lin,
            generator=generator,
        )

        aug_meta = {
            "snr_db": snr_db,
            "cfo_hz": cfo_hz,
            "sto_samples": sto_samples,
            "phase0_rad": phase0_rad,
            "rx_gain_lin": rx_gain_lin,
        }
        return rx, h_true, nv_true, aug_meta


class HybridTimeDomainTrainDataset:
    """In-GPU-memory clean time-domain bank with deterministic per-epoch online augmentation."""

    def __init__(
        self,
        cache_or_payload: Union[str, Path, Mapping[str, Any]],
        *,
        device: str = "auto",
    ) -> None:
        self.device = torch.device(resolve_device(device))
        if isinstance(cache_or_payload, (str, Path)):
            data = torch.load(Path(cache_or_payload), map_location="cpu", weights_only=False)
        elif isinstance(cache_or_payload, Mapping):
            data = cache_or_payload
        else:
            raise TypeError(f"Unsupported cache_or_payload type: {type(cache_or_payload).__name__}")

        self.y_td_clean = data["y_td_clean"].to(self.device, dtype=torch.complex64)
        self.h_clean = data["h_clean"].to(self.device, dtype=torch.complex64)
        self.tx_grid = data["tx_grid"].to(self.device, dtype=torch.complex64)
        self.pci = data["pci"].to(self.device, dtype=torch.int64)
        self.ssb_index = data["ssb_index"].to(self.device, dtype=torch.int64)
        self.realization_id = data["realization_id"].to(self.device, dtype=torch.int64)
        self.delay_spread_ns = data["delay_spread_ns"].to(self.device, dtype=torch.float32)
        self.doppler_hz = data["doppler_hz"].to(self.device, dtype=torch.float32)
        self.ue_speed_mps = data["ue_speed_mps"].to(self.device, dtype=torch.float32)
        self.channel_model = tuple(str(m) for m in data["channel_model"])
        self.meta = dict(data["meta"])

    def __len__(self) -> int:
        return int(self.y_td_clean.shape[0])

    @torch.no_grad()
    def iter_augmented_batches(
        self,
        batch_size: int,
        augmenter: TimeDomainOnlineAugmenter,
        *,
        epoch: int = 0,
        seed: int = DEFAULT_SEED,
        shuffle: bool = True,
        drop_last: bool = True,
        include_channel_model: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        n = len(self)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed) + int(epoch) * 10007)

        if shuffle:
            order = torch.randperm(n, generator=gen, device=self.device)
        else:
            order = torch.arange(n, dtype=torch.long, device=self.device)

        for start in range(0, n, batch_size):
            if drop_last and start + batch_size > n:
                break
            sl = order[start : start + batch_size]
            rx, h_true, nv_true, aug_meta = augmenter.augment_batch(
                self.y_td_clean[sl],
                self.h_clean[sl],
                generator=gen,
            )
            batch_out: Dict[str, Any] = {
                "indices": sl,
                "rx": rx,
                "h_true": h_true,
                "nv_true": nv_true,
                "pci": self.pci[sl],
                "ssb_index": self.ssb_index[sl],
                "realization_id": self.realization_id[sl],
                "snr_db": aug_meta["snr_db"],
                "cfo_hz": aug_meta["cfo_hz"],
                "sto_samples": aug_meta["sto_samples"],
                "phase0_rad": aug_meta["phase0_rad"],
                "delay_spread_ns": self.delay_spread_ns[sl],
                "ue_speed_mps": self.ue_speed_mps[sl],
            }
            if include_channel_model:
                sl_list = sl.detach().cpu().tolist()
                batch_out["channel_model"] = tuple(self.channel_model[i] for i in sl_list)
            yield batch_out


__all__ = [
    "HybridTimeDomainTrainDataset",
    "TimeDomainOnlineAugmenter",
    "apply_time_domain_online_augmentation",
    "generate_fixed_eval_split",
    "generate_time_domain_base_bank",
]
