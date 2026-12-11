# Default synchronization and PBCH diagnostic figures

The user requests default figures for PSS correlations, SSS correlations, PBCH DM-RS correlations (with the maximum correlation marked by an x), received PBCH constellation, and equalized PBCH constellation. Continue using Orca workers with gpt-6-luna / max. Read AGENTS.md and the existing implementation before editing. Preserve validated receiver decisions, channel noise calibration, the CRC summary plot, and fair trial counting. Do not commit, spawn other workers, or modify files assigned to another worker.

## Figure behavior

- Keep the existing SNR-versus-CRC summary figure. Add one diagnostic figure per configured channel by default.
- Each channel's example is the first trial at the numerically highest configured SNR. This is deterministic and does not select a trial because its CRC passed. Reuse the exact observation and decodes from that trial; do not rerun the channel or RNG to create a better-looking example.
- Display a measured time-domain PSS matched-correlation trace versus zero-based sample offset, with separate curves for NID2=0, 1, and 2. The coordinate is the PSS OFDM-symbol CP-start sample in the input received waveform. Mark the global numerical maximum across all sample offsets and NID2 curves with one x and label its time sample, NID2, and value. Keep SSS normalized correlation versus NID1 (0:335, conditioned on detected NID2) and actual PBCH DM-RS normalized correlation versus i_bar_SSB (0:7), with their numerical maxima marked. Keep legacy PSS identity scores in data if required for compatibility, but never plot them on the time axis. A DM-RS roughness score is not a correlation; never relabel the current roughness ranking metric.
- Generate PSS references from `nrPSS` and standard 5G Toolbox OFDM modulation with normal cyclic prefix and no windowing. Translate the received samples from the configured SSB center to baseband and apply the receiver-estimated CFO before matching. Include the CP in the reference. For reference length `L`, an output at offset `k` correlates the reference against input samples `k:(k+L-1)`, so its zero-based offset is the CP-start sample with no additional convolution or filter delay. Normalize by the square root of reference-symbol energy times sliding received-window energy. A zero-energy window has correlation zero; empty, short, nonfinite, or CFO-unavailable input produces an unavailable trace.
- Capture dense PSS traces only for deterministic representative trials. Add the measurement after the normal search call without repeating or perturbing synchronization, decoding, channel processing, RNG state, or trial seeds. Use the received waveform, profile frequency parameters, and receiver-estimated CFO only. Do not use transmitted timing or PCI to define the trace coordinate or hypotheses.
- The existing receiver can keep its DM-RS roughness-based ranking. Clearly distinguish correlation maximum from the selected decoding hypothesis when they differ.
- Show the raw received PBCH RE symbols from the synchronized/CFO-corrected SSB grid, and the actual equalizer output for every configured estimator. Do not plot transmitted reference symbols as received data, normalize away channel/noise impairments, or discard symbols. Use I/Q axis labels, equal aspect ratio, grids, and comparable received/equalized limits where useful. Optional ideal QPSK markers must be labeled separately.
- Prefer a 2-row by 4-column layout with the three correlation panels and received PBCH in row one, and up to four equalized constellations in row two. Adapt gracefully to an estimator subset. Include operator, channel, SNR, trial number, PCI, CFO, estimator, selected SSB index, and CRC status in figure/panel titles without crowding.
- Failed synchronization or missing stage data produces clearly labeled unavailable panels, not fabricated traces, stale data, or a plotting exception. A measured all-zero correlation may mark its first maximum, but missing data must not be represented as measured zeros.
- Interactive defaults must show the figures: change FigureVisible to "on". Automated tests and headless evidence runs explicitly set it to "off". MakePlots=false suppresses all figures. Add MakeDiagnosticPlots=true to defaults; setting it false disables the extra diagnostic figures while preserving the CRC plot.
- Save diagnostic PNG and MATLAB .fig files alongside existing MAT/CSV/PNG artifacts by default. Record exact file paths and representative snapshots in results so the diagnostic data can be replotted without rerunning simulation. Avoid storing graphics handles in MAT data.

## Shared data contract

Core worker keeps the existing identity-score fields in every observation, including the initial failed-search struct:

```matlab
observation.Correlations = struct( ...
    'PSS', struct('Hypotheses', [], 'Values', []), ...
    'SSS', struct('Hypotheses', [], 'Values', []), ...
    'PBCHDMRS', struct('Hypotheses', [], 'Values', []));
```

For a successful selected SSB grid, the identity scores and hypotheses are real finite row vectors with lengths 3, 336, and 8. Use normalized magnitude correlations in [0,1] (allow tiny floating point error). PSS and SSS use the same selected grid and reference sequences as receiver diagnostics. For DM-RS, compute a documented actual matched correlation, for example the noncoherent average of the normalized magnitude matched correlations for each DM-RS-bearing symbol. This accounts for symbolwise common phase without using the transmitted payload or true channel. Preserve `observation.DMRSScores` as its original roughness values for compatibility. Correlation maxima do not override receiver decisions.

Add `observation.PSSTimeCorrelation` to representative snapshots. The search result initializes this field as unavailable with empty offsets and values; the runner fills it only for the deterministic representative example after its normal search call:

```matlab
observation.PSSTimeCorrelation = struct( ...
    'SampleOffsets', sampleOffsets, ...
    'NID2Hypotheses', 0:2, ...
    'Values', correlationBySampleAndNID2, ...
    'ReferenceLengthSamples', referenceLength, ...
    'CoordinateDefinition', ...
        "Zero-based input-waveform sample at the PSS OFDM-symbol CP start.", ...
    'Status', "available", ...
    'Reason', "");
```

`Values` is a finite real `numel(SampleOffsets)`-by-3 matrix in [0,1], with columns ordered by NID2=0:2 and contiguous zero-based offsets from 0 through `numel(waveform)-ReferenceLengthSamples`. The reference contains its CP and the saved offset is the first sample of the matched window. Apply the profile SSB-band frequency translation and only the receiver-estimated CFO. Do not use transmitter timing or PCI. Old MAT snapshots without this field and representative searches without a finite CFO estimate stay explicitly unavailable. Never reconstruct sample traces from the three legacy PSS identity scores or interpolate sparse receiver candidates. Dense traces are not retained for nonrepresentative Monte Carlo trials.

Every decoded struct adds ReceivedPBCH and EqualizedPBCH as complex column vectors. A successful search gives 432 received PBCH symbols. EqualizedPBCH must contain the actual nrEqualizeMMSE output for the hypothesis represented by decoded.SSBIndex, including when CRC fails. A failed search returns empty vectors. Preserve all existing output fields and coding behavior.

Runner captures one example struct per configured channel at the fixed trial/SNR point:

```matlab
example = struct( ...
    'Channel', channelName, ...
    'SNRdB', snrDb, ...
    'TrialIndex', trialIndex, ...
    'Observation', observation, ...
    'EstimatorNames', config.Estimators, ...
    'Decodes', decodedCellArray, ...
    'FrequencyNoiseVariance', received.FrequencyNoiseVariance);
results.Diagnostics.Examples = exampleStructArray;
```

Decodes is a 1-by-numEstimators cell array of complete decoded structs; for failed search, use the same failed observation to obtain failed decoded structs without channel/receiver replay. If MakeDiagnosticPlots=false, Examples may be an empty struct array. Do not change existing Diagnostics fields.

`figures = nrssb.plot_diagnostics(results)` returns a column vector of figure handles, one per example, respecting Config.FigureVisible. It does not write files itself. The PSS panel uses only the saved time-domain trace and is unavailable when that trace is missing. It never places legacy identity scores on the sample axis. SSS, DM-RS, received PBCH, and equalized PBCH panels continue to use their saved measured values. Runner saves figures using a collision-free existing artifact base and channel-name suffixes. Keep column string vectors `results.ArtifactPaths.DiagnosticsPNG` and `results.ArtifactPaths.DiagnosticsFIG`, empty when not saved. Keep existing MAT/CSV/PNG fields unchanged. Include representative data and paths in saved MAT.

## Ownership

1. Core diagnostics worker owns search.m, decode.m, core_* helpers, default_config.m, tests/matlab/test_core.m, and a new tests/matlab/test_core_diagnostics.m. It adds measured correlation arrays and real symbol vectors, updates FigureVisible and MakeDiagnosticPlots defaults, and preserves existing tests. Validate peak identity for noiseless profiles, correlation shapes/ranges, no ground-truth leakage, actual equalizer-output consistency, and graceful failed search. Do not modify run.m or plot files.
2. Diagnostic plotting worker owns new matlab/+nrssb/plot_diagnostics.m, any diagnostic_plot_* helpers, and tests/matlab/test_diagnostic_plots.m. Develop fixtures independently; validate the PSS global maximum across its sample/NID2 matrix and the SSS/DM-RS maximum on each unchanged hypothesis axis. Also validate every received/equalized point value, estimator panels, titles/axes, visibility, and unavailable data handling. This is a moderate functional addition, so meaningful tests are required. Do not modify receiver or runner files.
3. Integration worker owns run.m, experiment_validate_config.m, experiment-prefixed helpers, run_ssb_simulation.m if needed, tests/matlab/test_experiment.m, README.md, and docs/VALIDATION.md. Add config validation, deterministic representative capture, default plotting/saving and path storage, preserve prior summary results, and document usage. Prepare integration without waiting for other workers. When dependencies exist, run the complete test suite and a quick experiment with FigureVisible="off" and SaveResults/MakePlots=true. Inspect every diagnostic figure export and verify snapshots match original trials, paths and .fig files exist, and no extra stochastic trials occur. Report concrete cross-owner failures for routing rather than editing their code. Do not mark unexecuted or failing checks as passed. Do not rerun the full benchmark or unchanged capture validations.

Use function-local variables or separate matlab -batch processes because MATLAB MCP state can be shared. Do not clear/reset another worker's MATLAB state or paths. Read relevant MATLAB skills and local R2026a help for APIs before using them. Report executed commands, pass counts, artifact paths, changed files, assumptions, and blockers via worker_done. Root reviews evidence and routes fixes.
