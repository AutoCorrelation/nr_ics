[Task]
Write and run a standalone, zero-training diagnostic script `scripts/run_step1_assumption_diagnostics.py` using the existing Step 1 cached datasets (`tdl_b_usrp_n78_step1` and `tdl_d_usrp_n78_step1`, Train 12k / Val 4k / Test 4k, 9 SNRs `[-8, -6, -4, -2, 0, 2, 5, 10, 20] dB`, stratified `v = PCI % 4`) and existing PBCH/LMMSE modules (`src/standard/pbch.py`, `src/baselines/estimators.py`).

[Strict Guardrails]

- Keep all existing `reports/`, `models/`, `NRdump/`, `references/`, and prior `results/` directories strictly read-only.
- Write all outputs to `results/step1_assumption_diagnostics/`.
- Report ONLY `PBCH-432 NMSE (dB)` and `PBCH Polar SCL-8 BLER` (CRC-24C) as headline metrics. Do NOT compute or report ZF `evm_pct` or `Grid-720` as main metrics.
- Use Common Random Numbers (CRN) across all estimators on the 4,000-trial Test splits.

[4 Diagnostic Experiments to Implement]

1. Step A — Pooled Dilution, Cross-Scenario Mismatch & Fair 2D Classical Baseline
   - Compute `Sample 2D-LMMSE (on r_p)` (per `v ∈ {0,1,2,3}`, `432×144` or `720×144` evaluated on PBCH-432) for:
     (a) In-domain (`W_B -> B`, `W_D -> D`) [reference]
     (b) Pooled (`W_pool` from combined 24k `TDL-B + TDL-D` Train -> evaluated separately on `B` and `D`)
     (c) Cross-scenario (`W_B -> D`, `W_D -> B`)
   - Add two fair 2D classical baselines: `LS (1D + 3sym avg)` and `OAI filt8 + 3sym avg` (outer bands `k=0..47, 192..239` averaged over 3 symbols; center `k=48..191` averaged over symbols 1 & 3).

2. Step B — Instance-Adaptive Upper Bound (STO/CFO-Conditional Oracle LMMSE)
   - Check if per-trial true `sto_samples` and `cfo_hz` are stored in the cached dataset.
   - If present: de-rotate each Train frame by its true `(sto, cfo)` phase to estimate clean `R_base` per `(scenario, v)`, then at Test time form per-sample conditional filter `W_cond = D_h(sto, cfo) @ R_base_hp @ inv(R_base_pp + sigma^2 I) @ D_p^H(sto, cfo)` (can be applied cleanly by de-rotating `r_p`, applying `W_base`, and re-rotating `h_hat`).
   - Evaluate both `Scenario + STO/CFO Conditional` and `Pooled + STO/CFO Conditional` to decompose:
     (1) Profile-adaptation headroom (`Pooled -> Scenario`)
     (2) Sync-adaptation headroom (`Scenario -> Scenario + STO/CFO Conditional`)
   - If `sto/cfo` metadata is missing from the cache, log a clear warning and skip only Step B (do not regenerate datasets silently).

3. Step C — Single-Snapshot (144-RE) Phase-Invariant Feature Probes
   - For each SNR in the 9-point grid, extract two feature sets from RMS-normalized `r_p ∈ C^144` (Train 24k -> Test 8k, balanced `TDL-B` + `TDL-D`):
     - Set 1 (Magnitude-only control): `|r_f(Δk)|` (freq lag autocorr magnitudes) + `|r_t|` (symbol lag autocorr magnitude)
     - Set 2 (Global-phase-invariant, relative-phase-preserving): two-sided wrapped delay power spectrum `|F_p^H r_p_norm|^2` (`D=64`, covering `[-16, +47]` delay bins) + `Re/Im(r_f(Δk))` + `Re/Im(r_t)`
   - Fit lightweight closed-form / `sklearn` linear probes (LogisticRegression for `TDL-B` vs `TDL-D` accuracy; Ridge regression for `sto_samples` RMSE and `snr_db` MAE if metadata exists). Compare Set 1 vs Set 2 across all 9 SNRs.

4. Step D — Single All-SNR Filter vs. Pilot-Estimated `sigma_hat^2` Bank Sensitivity
   - (a) Fit one single `W_all_snr` per `(scenario, v)` using pooled noise variance across all 9 SNRs (or fixed nominal SNR = 0 dB) and evaluate across all 9 SNRs.
   - (b) Implement a lightweight pilot-only noise variance estimator `sigma_hat^2` from `r_p` (e.g., high-delay-bin energy in `|F_p^H r_p|^2` outside `[-12, +32]` delay bins, or adjacent-pilot difference variance). Use `sigma_hat^2` to select the nearest SNR filter from the 9-SNR (and a 3-SNR `{-6, 0, 10} dB`) `Sample 2D-LMMSE (on r_p)` bank, and measure BLER/NMSE loss vs. genie `sigma^2`.

[Deliverables in `results/step1_assumption_diagnostics/`]

1. `diagnostics_summary.json` & `diagnostics_summary.csv`
2. `step1_diagnostics_report.md` with clear quantitative tables for Steps A–D (including interpolated SNR @ 1% BLER and key NMSE points `-6, 0, 10, 20 dB`).
3. 3 compact figures:
   - `fig_stepA_B_headroom.png` (PBCH-432 NMSE & BLER: Pooled/Cross vs. In-Domain vs. STO/CFO-Conditional Oracle + `3sym avg`)
   - `fig_stepC_probe_identifiability.png` (Profile Acc & STO RMSE vs. SNR: Set 1 vs. Set 2)
   - `fig_stepD_snr_sensitivity.png` (`W_all_snr` vs. Pilot-est `sigma_hat^2` 3-bank/9-bank vs. Genie)

[Verification]

- Run a quick unit test (`tests/test_step1_diagnostics.py`) checking: (1) de-rotate -> `W_base` -> re-rotate equivalence, (2) global-phase invariance `s(e^{jφ} r_p) == s(r_p)` for Set 1 & Set 2, and (3) `git status` shows zero edits to read-only directories.
