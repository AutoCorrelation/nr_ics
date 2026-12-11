"""Unit tests and MATLAB 5G Toolbox bit-exact cross-verification for 3GPP TS 38.211 / TS 38.212 modules."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.standard.bch import (
    BCH_E,
    BCH_PAYLOAD_LENGTH,
    MIB_LENGTH,
    PBCH_NUM_SYMBOLS,
    bch_decode,
    bch_encode,
    bch_payload_deinterleave,
    bch_payload_generate,
    bch_payload_interleave,
    bch_payload_scramble,
    bch_polar_decode,
    bch_polar_encode,
    crc24c_check,
    crc24c_encode,
    pbch_decode,
    pbch_encode,
)
from src.standard.sequences import (
    PBCH_DMRS_LENGTH,
    PBCH_NUM_RE,
    PSS_LENGTH,
    SSB_GUARD_NUM_RE,
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    SSS_LENGTH,
    build_ssb_grid,
    guard_indices,
    pbch_dmrs_indices,
    pbch_dmrs_sequence,
    pbch_indices,
    pss_indices,
    pss_sequence,
    ssb_case_c_start_symbol,
    ssb_case_c_start_symbols,
    ssb_indices_linear,
    ssb_resource_grid_masks,
    sss_indices,
    sss_sequence,
)


# ---------------------------------------------------------------------------
# 1. Pure-Python structural, norm, orthogonality, and disjointness tests
# ---------------------------------------------------------------------------


def test_pss_shape_norm_and_distinctness() -> None:
    seqs = [pss_sequence(nid2) for nid2 in (0, 1, 2)]
    for seq in seqs:
        assert seq.shape == (PSS_LENGTH,)
        assert seq.dtype == np.float64
        assert np.all(np.isin(seq, (-1.0, 1.0)))
        assert np.isclose(np.linalg.norm(seq), np.sqrt(PSS_LENGTH))

    for i in range(3):
        for j in range(i + 1, 3):
            corr = abs(float(np.dot(seqs[i], seqs[j])))
            assert corr < PSS_LENGTH


def test_sss_shape_norm_and_distinctness() -> None:
    pcis = [0, 1, 2, 42, 336, 503, 1007]
    seqs = [sss_sequence(p) for p in pcis]
    for seq in seqs:
        assert seq.shape == (SSS_LENGTH,)
        assert seq.dtype == np.float64
        assert np.all(np.isin(seq, (-1.0, 1.0)))
        assert np.isclose(np.linalg.norm(seq), np.sqrt(SSS_LENGTH))

    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            assert not np.array_equal(seqs[i], seqs[j])


def test_pbch_dmrs_shape_qpsk_norm_and_distinctness() -> None:
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    seqs = [pbch_dmrs_sequence(42, ibar) for ibar in range(8)]
    for seq in seqs:
        assert seq.shape == (PBCH_DMRS_LENGTH,)
        assert seq.dtype == np.complex128
        assert np.allclose(np.abs(seq), 1.0, atol=1e-12)
        assert np.isclose(np.linalg.norm(seq), np.sqrt(PBCH_DMRS_LENGTH))
        assert np.allclose(np.abs(seq.real), inv_sqrt2, atol=1e-12)
        assert np.allclose(np.abs(seq.imag), inv_sqrt2, atol=1e-12)

    for i in range(8):
        for j in range(i + 1, 8):
            assert not np.allclose(seqs[i], seqs[j])


@pytest.mark.parametrize("pci", [0, 1, 2, 3, 42, 503, 1007])
def test_ssb_re_partition_disjointness_and_counts(pci: int) -> None:
    masks = ssb_resource_grid_masks(pci)
    expected_counts = {
        "pss": PSS_LENGTH,
        "sss": SSS_LENGTH,
        "dmrs": PBCH_DMRS_LENGTH,
        "pbch": PBCH_NUM_RE,
        "guard": SSB_GUARD_NUM_RE,
    }
    assert sum(expected_counts.values()) == SSB_NUM_SUBCARRIERS * SSB_NUM_SYMBOLS == 960

    total = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.int64)
    for name, count in expected_counts.items():
        mask = masks[name]
        assert mask.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
        assert int(mask.sum()) == count
        total += mask.astype(np.int64)

    # Every RE in the 240x4 grid belongs to exactly one category (disjoint & exhaustive)
    assert np.all(total == 1)

    # Verify v = pci % 4 frequency shift on DM-RS and exclusion from PBCH data
    v = pci % 4
    k_dmrs, l_dmrs = pbch_dmrs_indices(pci)
    k_pbch, l_pbch = pbch_indices(pci)
    assert np.all(k_dmrs % 4 == v)
    assert np.all(k_pbch % 4 != v)
    assert set(l_dmrs.tolist()) == {1, 2, 3}
    assert set(l_pbch.tolist()) == {1, 2, 3}


def test_ssb_case_c_start_symbols() -> None:
    assert ssb_case_c_start_symbols(l_max=8) == (2, 8, 16, 22, 30, 36, 44, 50)
    assert ssb_case_c_start_symbols(l_max=4) == (2, 8, 16, 22)
    assert ssb_case_c_start_symbol(0, l_max=8) == 2
    assert ssb_case_c_start_symbol(7, l_max=8) == 50


def test_build_ssb_grid_populates_all_signals() -> None:
    pci = 17
    ibar = 5
    rng = np.random.default_rng(123)
    mib = rng.integers(0, 2, size=MIB_LENGTH, dtype=np.uint8)
    cw = bch_encode(mib, sfn=321, hrf=1, l_max=8, idx_offset=4, pci=pci)
    pbch_sym = pbch_encode(cw, pci=pci, v=ibar)

    grid = build_ssb_grid(pci=pci, i_bar_ssb=ibar, pbch_symbols=pbch_sym)
    assert grid.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)

    k_pss, l_pss = pss_indices()
    k_sss, l_sss = sss_indices()
    k_dmrs, l_dmrs = pbch_dmrs_indices(pci)
    k_pbch, l_pbch = pbch_indices(pci)
    k_guard, l_guard = guard_indices()

    assert np.array_equal(grid[k_pss, l_pss], pss_sequence(pci % 3))
    assert np.array_equal(grid[k_sss, l_sss], sss_sequence(pci))
    assert np.array_equal(grid[k_dmrs, l_dmrs], pbch_dmrs_sequence(pci, ibar))
    assert np.array_equal(grid[k_pbch, l_pbch], pbch_sym)
    assert np.all(grid[k_guard, l_guard] == 0.0)


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        pss_sequence(3)
    with pytest.raises(ValueError):
        sss_sequence(1008)
    with pytest.raises(ValueError):
        pbch_dmrs_sequence(0, 8)
    with pytest.raises(ValueError):
        ssb_case_c_start_symbols(l_max=64)
    with pytest.raises(ValueError):
        ssb_case_c_start_symbol(8, l_max=8)


# ---------------------------------------------------------------------------
# 2. BCH / PBCH encode -> decode roundtrip tests
# ---------------------------------------------------------------------------


def test_crc24c_encode_and_error_detection() -> None:
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=BCH_PAYLOAD_LENGTH, dtype=np.uint8)
    with_crc = crc24c_encode(bits)
    assert with_crc.shape == (BCH_PAYLOAD_LENGTH + 24,)
    assert crc24c_check(with_crc) is True

    corrupted = with_crc.copy()
    corrupted[10] ^= 1
    assert crc24c_check(corrupted) is False


@pytest.mark.parametrize("l_max", [4, 8, 64])
def test_bch_payload_interleave_and_scramble_roundtrip(l_max: int) -> None:
    rng = np.random.default_rng(100 + l_max)
    mib = rng.integers(0, 2, size=MIB_LENGTH, dtype=np.uint8)
    idx_offset = 45 if l_max == 64 else 19
    a_bar = bch_payload_generate(mib, sfn=777, hrf=1, l_max=l_max, idx_offset=idx_offset)
    a_prime = bch_payload_interleave(a_bar)
    assert np.array_equal(bch_payload_deinterleave(a_prime), a_bar)

    a = bch_payload_scramble(a_prime, pci=503, l_max=l_max)
    # Self-inverse property
    assert np.array_equal(bch_payload_scramble(a, pci=503, l_max=l_max), a_prime)


@pytest.mark.parametrize(
    "pci,sfn,hrf,l_max,idx_offset,v",
    [
        (0, 0, 0, 4, 0, 0),
        (42, 123, 0, 8, 5, 3),
        (255, 514, 1, 8, 23, 7),
        (1007, 1023, 1, 64, 59, 6),
    ],
)
def test_pbch_noiseless_encode_decode_roundtrip(
    pci: int, sfn: int, hrf: int, l_max: int, idx_offset: int, v: int
) -> None:
    rng = np.random.default_rng(pci + sfn + l_max)
    mib = rng.integers(0, 2, size=MIB_LENGTH, dtype=np.uint8)

    cw = bch_encode(mib=mib, sfn=sfn, hrf=hrf, l_max=l_max, idx_offset=idx_offset, pci=pci)
    assert cw.shape == (BCH_E,)
    pbch_sym = pbch_encode(cw, pci=pci, v=v)
    assert pbch_sym.shape == (PBCH_NUM_SYMBOLS,)
    assert np.allclose(np.abs(pbch_sym), 1.0, atol=1e-12)

    res = pbch_decode(pbch_sym, pci=pci, v=v, l_max=l_max, noise_var=0.1, list_size=8)
    assert res.crc_ok is True
    assert np.array_equal(res.mib, mib)
    assert res.sfn_lsb == (sfn & 0xF)
    assert res.hrf == hrf
    expected_a_bar = bch_payload_generate(mib, sfn, hrf, l_max, idx_offset)
    assert np.array_equal(res.payload_bits, expected_a_bar)


def test_pbch_awgn_decode_and_crc_failure_on_noise() -> None:
    rng = np.random.default_rng(2026)
    pci, sfn, hrf, l_max, idx_offset, v = 137, 456, 1, 8, 12, 4
    mib = rng.integers(0, 2, size=MIB_LENGTH, dtype=np.uint8)

    cw = bch_encode(mib, sfn, hrf, l_max, idx_offset, pci)
    tx_sym = pbch_encode(cw, pci, v)

    # Moderate SNR = 0 dB (noise_var = 1.0) -> Polar rate 56/864 easily decodes cleanly
    n0 = 1.0
    noise = np.sqrt(n0 / 2.0) * (rng.standard_normal(PBCH_NUM_SYMBOLS) + 1j * rng.standard_normal(PBCH_NUM_SYMBOLS))
    res_ok = pbch_decode(tx_sym + noise, pci=pci, v=v, l_max=l_max, noise_var=n0, list_size=8)
    assert res_ok.crc_ok is True
    assert np.array_equal(res_ok.mib, mib)

    # Wrong PCI / pure noise -> CRC must reject
    pure_noise = np.sqrt(0.5) * (rng.standard_normal(PBCH_NUM_SYMBOLS) + 1j * rng.standard_normal(PBCH_NUM_SYMBOLS))
    res_fail = pbch_decode(pure_noise, pci=pci, v=v, l_max=l_max, noise_var=1.0, list_size=8)
    assert res_fail.crc_ok is False


def test_bch_polar_roundtrip_direct() -> None:
    rng = np.random.default_rng(99)
    a = rng.integers(0, 2, size=BCH_PAYLOAD_LENGTH, dtype=np.uint8)
    cw = bch_polar_encode(a)
    llr = (1.0 - 2.0 * cw.astype(np.float64)) * 5.0
    a_hat, crc_ok = bch_polar_decode(llr, list_size=8)
    assert crc_ok is True
    assert np.array_equal(a_hat, a)


# ---------------------------------------------------------------------------
# 3. Bit-exact cross-verification against MATLAB 5G Toolbox via `matlab -batch`
# ---------------------------------------------------------------------------


_MATLAB_BCH_CASES = [
    # (mib_seed, sfn, hrf, l_max, idx_offset, pci, v_pbch)
    (1, 0, 0, 4, 0, 0, 0),
    (2, 123, 0, 8, 0, 42, 3),
    (3, 514, 1, 8, 19, 255, 7),
    (4, 789, 1, 4, 23, 503, 2),
    (5, 1022, 0, 64, 59, 1007, 5),
]

_MATLAB_SSS_PCIS = [0, 1, 2, 42, 335, 336, 503, 777, 1007]
_MATLAB_IDX_PCIS = [0, 1, 2, 3, 42, 1007]
_MATLAB_DMRS_CASES = [(0, 0), (1, 1), (42, 3), (255, 5), (503, 7), (1007, 6)]


@pytest.fixture(scope="module")
def matlab_reference(tmp_path_factory: pytest.TempPathFactory) -> dict:
    matlab_bin = shutil.which("matlab")
    if matlab_bin is None:
        pytest.skip("MATLAB binary not available on PATH")

    work_dir: Path = tmp_path_factory.mktemp("matlab_5g_ref")
    in_path = work_dir / "inputs.json"
    out_path = work_dir / "outputs.json"
    script_path = work_dir / "gen_ref.m"

    bch_inputs = []
    for seed, sfn, hrf, l_max, idx_offset, pci, v_pbch in _MATLAB_BCH_CASES:
        rng = np.random.default_rng(seed)
        mib = rng.integers(0, 2, size=MIB_LENGTH, dtype=np.uint8).tolist()
        bch_inputs.append(
            {
                "mib": mib,
                "sfn": sfn,
                "hrf": hrf,
                "l_max": l_max,
                "idx_offset": idx_offset,
                "pci": pci,
                "v_pbch": v_pbch,
            }
        )

    in_path.write_text(
        json.dumps(
            {
                "sss_pcis": _MATLAB_SSS_PCIS,
                "idx_pcis": _MATLAB_IDX_PCIS,
                "dmrs_cases": [{"pci": p, "ibar": b} for p, b in _MATLAB_DMRS_CASES],
                "bch_cases": bch_inputs,
            }
        ),
        encoding="utf-8",
    )

    matlab_code = f"""
inData = jsondecode(fileread('{in_path.as_posix()}'));
out = struct();

% 1. PSS for nid2 = 0, 1, 2
pss = cell(1, 3);
for nid2 = 0:2
    pss{{nid2 + 1}} = nrPSS(nid2).';
end
out.pss = pss;

% 2. SSS
sss = cell(1, numel(inData.sss_pcis));
for i = 1:numel(inData.sss_pcis)
    sss{{i}} = nrSSS(inData.sss_pcis(i)).';
end
out.sss = sss;

% 3. PBCH DM-RS sequences (split real/imag for exact JSON serialization)
dmrs_re = cell(1, numel(inData.dmrs_cases));
dmrs_im = cell(1, numel(inData.dmrs_cases));
for i = 1:numel(inData.dmrs_cases)
    c = inData.dmrs_cases(i);
    seq = nrPBCHDMRS(c.pci, c.ibar).';
    dmrs_re{{i}} = real(seq);
    dmrs_im{{i}} = imag(seq);
end
out.dmrs_re = dmrs_re;
out.dmrs_im = dmrs_im;

% 4. PBCH DM-RS & PBCH 1-based linear indices
dmrs_idx = cell(1, numel(inData.idx_pcis));
pbch_idx = cell(1, numel(inData.idx_pcis));
for i = 1:numel(inData.idx_pcis)
    p = inData.idx_pcis(i);
    dmrs_idx{{i}} = double(nrPBCHDMRSIndices(p)).';
    pbch_idx{{i}} = double(nrPBCHIndices(p)).';
end
out.dmrs_idx = dmrs_idx;
out.pbch_idx = pbch_idx;

% 5. BCH & PBCH
bch_cw = cell(1, numel(inData.bch_cases));
pbch_re = cell(1, numel(inData.bch_cases));
pbch_im = cell(1, numel(inData.bch_cases));
for i = 1:numel(inData.bch_cases)
    c = inData.bch_cases(i);
    mib_col = double(c.mib(:));
    cw = nrBCH(mib_col, c.sfn, c.hrf, c.l_max, c.idx_offset, c.pci);
    sym = nrPBCH(cw, c.pci, c.v_pbch);
    bch_cw{{i}} = double(cw).';
    pbch_re{{i}} = real(sym).';
    pbch_im{{i}} = imag(sym).';
end
out.bch_cw = bch_cw;
out.pbch_re = pbch_re;
out.pbch_im = pbch_im;

fid = fopen('{out_path.as_posix()}', 'w');
fwrite(fid, jsonencode(out), 'char');
fclose(fid);
"""
    script_path.write_text(matlab_code, encoding="utf-8")

    proc = subprocess.run(
        [matlab_bin, "-batch", f"run('{script_path.as_posix()}')"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"MATLAB batch execution failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    ref = json.loads(out_path.read_text(encoding="utf-8"))
    ref["bch_inputs"] = bch_inputs
    return ref


def test_matlab_nrPSS_bit_exact(matlab_reference: dict) -> None:
    for nid2 in range(3):
        expected = np.asarray(matlab_reference["pss"][nid2], dtype=np.float64)
        actual = pss_sequence(nid2)
        assert np.array_equal(actual, expected), f"PSS mismatch for nid2={nid2}"


def test_matlab_nrSSS_bit_exact(matlab_reference: dict) -> None:
    for idx, pci in enumerate(_MATLAB_SSS_PCIS):
        expected = np.asarray(matlab_reference["sss"][idx], dtype=np.float64)
        actual = sss_sequence(pci)
        assert np.array_equal(actual, expected), f"SSS mismatch for pci={pci}"


def test_matlab_nrPBCHDMRS_bit_exact(matlab_reference: dict) -> None:
    for idx, (pci, ibar) in enumerate(_MATLAB_DMRS_CASES):
        re = np.asarray(matlab_reference["dmrs_re"][idx], dtype=np.float64)
        im = np.asarray(matlab_reference["dmrs_im"][idx], dtype=np.float64)
        expected = re + 1j * im
        actual = pbch_dmrs_sequence(pci, ibar)
        assert np.allclose(actual, expected, atol=1e-12, rtol=0.0), (
            f"PBCH DM-RS mismatch for pci={pci}, i_bar_ssb={ibar}"
        )


def test_matlab_nrPBCHDMRSIndices_and_nrPBCHIndices_bit_exact(matlab_reference: dict) -> None:
    for idx, pci in enumerate(_MATLAB_IDX_PCIS):
        exp_dmrs = np.asarray(matlab_reference["dmrs_idx"][idx], dtype=np.int64)
        exp_pbch = np.asarray(matlab_reference["pbch_idx"][idx], dtype=np.int64)

        k_dmrs, l_dmrs = pbch_dmrs_indices(pci)
        act_dmrs = ssb_indices_linear(k_dmrs, l_dmrs, one_based=True)
        assert np.array_equal(act_dmrs, exp_dmrs), f"PBCH DM-RS indices mismatch for pci={pci}"

        k_pbch, l_pbch = pbch_indices(pci)
        act_pbch = ssb_indices_linear(k_pbch, l_pbch, one_based=True)
        assert np.array_equal(act_pbch, exp_pbch), f"PBCH indices mismatch for pci={pci}"


def test_matlab_nrBCH_and_nrPBCH_bit_exact(matlab_reference: dict) -> None:
    for idx, case in enumerate(matlab_reference["bch_inputs"]):
        mib = np.asarray(case["mib"], dtype=np.uint8)
        exp_cw = np.asarray(matlab_reference["bch_cw"][idx], dtype=np.uint8)
        exp_sym = np.asarray(matlab_reference["pbch_re"][idx], dtype=np.float64) + 1j * np.asarray(
            matlab_reference["pbch_im"][idx], dtype=np.float64
        )

        act_cw = bch_encode(
            mib=mib,
            sfn=case["sfn"],
            hrf=case["hrf"],
            l_max=case["l_max"],
            idx_offset=case["idx_offset"],
            pci=case["pci"],
        )
        assert np.array_equal(act_cw, exp_cw), f"nrBCH mismatch for case {case}"

        act_sym = pbch_encode(act_cw, pci=case["pci"], v=case["v_pbch"])
        assert np.allclose(act_sym, exp_sym, atol=1e-12, rtol=0.0), f"nrPBCH mismatch for case {case}"

        # Also verify our Python receiver decodes MATLAB's exact PBCH symbols back to original MIB!
        dec_res = pbch_decode(
            exp_sym,
            pci=case["pci"],
            v=case["v_pbch"],
            l_max=case["l_max"],
            noise_var=0.1,
            list_size=8,
        )
        assert dec_res.crc_ok is True
        assert np.array_equal(dec_res.mib, mib)
        assert dec_res.sfn_lsb == (case["sfn"] & 0xF)
        assert dec_res.hrf == case["hrf"]
