# MATLAB NR SSB implementation contract

Implement the project described by the root AGENTS.md using MATLAB R2026a and 5G Toolbox. Preserve NRdump, the existing verify_* scripts, and archive. The archived Python/Sionna pipeline is reference material, not the new implementation. New code lives under matlab/+nrssb. This contract coordinates three Orca workers sharing the current workspace; each worker owns only its assigned files. Do not commit, spawn additional workers, or reset MATLAB paths.

## Required behavior

- Generate a standard SS/PBCH block with PSS, SSS, PBCH DM-RS, and BCH-encoded PBCH from the LG U+, SKT, or KT capture JSON parameters.
- Use nrOFDMModulate and nrOFDMDemodulate, normal CP, 30 kHz SCS, 30.72 MHz sample rate, Nfft=1024, Case C, Lmax=8. Place the SSB at a valid Case C candidate symbol for its SSB index, with matching initial slot/CP alignment. One isolated SSB is sufficient; do not claim a complete 40 ms carrier was generated.
- Recover timing, CFO, PCI, and SSB index from received signals. Metadata supplies the search band/SCS/sample rate, not the PCI or SSB-index decision. Never use transmitted MIB or channel path gains in estimation or decoding.
- Compare AWGN, nrTDLChannel with TDL-B, and nrCDLChannel with CDL-B. The initial supported antenna configuration is SISO. Use normalized channel gains, configured delay spread/Doppler, reproducible independent trial seeds, and sufficient zero padding to flush filters. Do not normalize each faded realization by its measured power.
- Estimators are exactly: "LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT". Use only PBCH DM-RS for these estimates. LMMSE may use a documented assumed covariance derived from configured delay spread/Doppler; never use the true channel realization. Handle the central PBCH/DM-RS gap in the middle symbol and interpolate/extrapolate edge REs explicitly. Split FIR smoothing at wide pilot gaps. For DFT/IDFT, retain bounded negative and nonnegative delay support to account for receiver timing uncertainty within one ordinary CP, in addition to the configured physical delay support.
- SNR is the transmit-reference per-subcarrier Es/N0 for unit-energy SSB symbols. Use the 5G noise normalization from matlab-add-awgn/references/5g-link-noise.md. All estimators may use the same analytically known frequency-domain simulation noise variance; label this assumption in documentation. No waveform-power-based noise adjustment after fading. Verify the grid-domain noise variance empirically.
- Every estimator receives the same waveform and synchronization result in a trial. Every attempted trial is in the denominator, including synchronization failures. CRC PASS means nrBCHDecode CRC==0, independent of transmitted-payload equality. Track PayloadMatch separately if desired.
- Plot X axis "SNR (dB)", Y axis "CRC PASS success rate (%)", limits [0 100], legend = estimator names. Use a separate axes/panel for each channel, so legend continues to represent estimators. Store counts, trial totals, rates, configuration, and seed, with CSV/MAT/PNG artifacts.

## Shared API

Strings may be char or string scalars at function boundaries, but normalize them consistently inside functions. Struct field names below are fixed. Additional diagnostic fields are allowed. Configuration fields are flat, using these exact names.

### Configuration and profile (core worker)

`config = nrssb.default_config()` returns:

```matlab
config.Operator = "lgu";
config.SNRdB = -15:5:15;
config.TrialsPerSNR = 100;
config.Seed = 20261112;
config.ChannelModels = ["AWGN", "TDL-B", "CDL-B"];
config.Estimators = ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"];
config.DelaySpread = 100e-9;
config.MaximumDopplerShift = 5;
config.ListLength = 8;
config.FIRLength = 9;
config.DFTDelaySpreadMultiplier = 5;
config.CoarseCFOHz = -15000:2500:15000;
config.OutputDirectory = fullfile(projectRoot, 'results', 'matlab_ssb');
config.SaveResults = true;
config.MakePlots = true;
config.FigureVisible = "off";
```

`profile = nrssb.load_profile(operator)` loads root NRdump/{operator}_40ms.json. At minimum it contains Operator, PCI, SSBIndex, SCSkHz, SampleRate, Nfft, SSBPattern, Lmax, CarrierFrequencyHz, and Metadata (the original JSON). Expected ground truth: lgu=(PCI960,index4), skt=(508,1), kt=(325,1). The receiver must not read profile.PCI or profile.SSBIndex as decisions.

`tx = nrssb.generate(profile, mib, sfn)` takes a binary 24-by-1 BCH transport payload and frame number. The MIB API name is retained, but random transport bits do not represent a semantically formatted MIB. Returns Waveform (complex column), Grid (complete generated OFDM grid), SSBGrid (240-by-4), MIB, Profile, OFDMInfo (including Nfft), SSBStartSymbol (zero based), InitialSlot. Generate only the slot containing the selected SSB. Matching half-frame and BCH index-offset assumptions must be documented. For Lmax=8, the BCH idxoffset is k_SSB, expressed in 15 kHz units in FR1; it is distinct from the SSB index. Ensure generated waveform includes suitable pre/post observation samples for practical PSS timing. The main experiment injects zero deterministic CFO; the core timing/CFO test injects -3911 Hz.

`observation = nrssb.search(waveform, profile, config)` returns Success (logical), Grid (240-by-4 when success), PCI, SSBIndexCandidates (a ranked vector of 0:7), TimingOffsetSamples, CFOHz. Search PSS/SSS and rank DM-RS hypotheses. Handle short/failed observations with Success=false, without swallowing unrelated programming errors.

`decoded = nrssb.decode(observation, estimator, frequencyNoiseVariance, profile, config)` calls nrssb.estimate for DM-RS hypotheses then MMSE equalization, PBCH soft demodulation, CSI weighting, and BCH decoding. Returns Success (logical), CRC (0 on pass, nonzero on fail), PCI, SSBIndex, MIB. Failed search returns a failed decode. Evaluate hypotheses until first pass. Use correct PBCH scrambling phase versus DM-RS i_bar_SSB and correct CSI/LLR ordering.

### Channels and estimators (estimation worker)

`received = nrssb.apply_channel(tx, channelName, snrDb, config, seed)` returns Waveform, FrequencyNoiseVariance, TimeNoiseVariance, and optional diagnostics. Do not trim using true path gains; the receiver estimates timing. Follow the 5G noise reference, explicit SISO arrays for CDL, and flush channel-filter tails. Seed fading and noise reproducibly without leaking RNG changes to callers.

`[channelEstimate, diagnostics] = nrssb.estimate(ssbGrid, pci, ibar, estimator, frequencyNoiseVariance, config)` returns a finite complex 240-by-4 estimate. It must not use tx or true channel gains. Additional package helper files are allowed with prefix estimate_ or channel_. Validate names rather than silently falling back. Document assumed channel covariance and the DFT delay-support treatment.

### Experiment and validation (experiment worker)

`results = nrssb.run(config)` runs generation/channel/search once per trial and all estimator decodes on that observation. Restore caller RNG state, validate config, propagate programming errors, and count valid attempted search failures. Cache deterministic data where practical. Returns a struct with Config, Profile, and a Summary table containing Channel, Estimator, SNRdB, Trials, PassCount, SuccessRatePercent. Additional diagnostics and artifact paths are allowed.

`figures = nrssb.plot_results(results)` creates the required channel panels and estimator legends, respecting config.FigureVisible.

`results = run_ssb_simulation(mode)` is the root entry point; mode can be "quick" or "full" (default "quick"), or a config struct. It adds only the matlab folder. Quick can use a small documented sample count and SNR grid; full uses the default configuration. Save artifacts in the configured output directory, with distinct configuration/seed provenance. Documentation must distinguish smoke curves from statistically stable benchmarks.

Use meaningful MATLAB function-based tests under tests/matlab. At minimum validate three metadata profiles, noiseless generated CRC and payload recovery, grid-domain noise calibration, a non-flat synthetic pilot channel, estimator output dimensions/finiteness, seed reproducibility, result denominators including search failures, and graph axes/legends. Validate noiseless recovery for all three profiles and every estimator where feasible. Include smoke execution for each channel, and inspect actual capture recovery using existing scripts if practical. Do not label a code-only or unexecuted test as passed.

## Worker ownership and evidence

1. Core worker owns default_config.m, load_profile.m, generate.m, search.m, decode.m, and core-prefixed helpers. It validates noiseless core round trips (it can temporarily use direct known channels in its own test script outside the repository until the estimator API exists), and adds tests/matlab/test_core.m. Report exact commands, outcomes, and interface details.
2. Estimation worker owns apply_channel.m, estimate.m, estimate_* and channel_* helpers, and tests/matlab/test_estimation.m. Validate normalization, all channels, and all estimators independently using synthetic inputs. Report mathematical assumptions, executed checks, and limitations.
3. Experiment worker owns run.m, plot_results.m, root run_ssb_simulation.m, tests/matlab/test_experiment.m, README.md, and docs/VALIDATION.md. Prepare tests and documentation without waiting for other workers. Once APIs exist, run integrated tests and a quick experiment; report artifact paths and actual pass counts. Do not modify another worker's files to fix integration; ask the coordinator to route fixes. A failing required test means the task is not complete.

Workers must read the applicable MATLAB skill files before writing related code and use local MATLAB help to verify APIs. All workers use model gpt-6-luna with effort max as requested by the user. Follow Orca dispatched-worker reporting instructions and report through worker_done. The coordinator will review evidence and route necessary fixes.
