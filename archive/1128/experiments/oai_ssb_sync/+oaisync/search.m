function [observation, oaiOut] = search(waveform, profile, config)
%SEARCH OAI-style SSB pre-channel-estimation synchronization pipeline.
%   Implements: Initial FO -> Time-domain PSS search + FFO -> PSS CFO comp ->
%   1/8 CP back-off OFDM demod -> SSS detect + residual FFO -> PBCH DM-RS rank.

if nargin < 3 || isempty(config)
    config = oaisync.default_config();
end

fp = oaisync.derive_frame_params(profile);
if isvector(waveform)
    rx = reshape(double(waveform), 1, []);
else
    rx = double(waveform);
end
rxLen = size(rx, 2);

oaiOut = struct( ...
    'cell_detected', false, ...
    'nid2', -1, ...
    'nid1', -1, ...
    'nid_cell', -1, ...
    'sync_pos', -1, ...
    'ssb_time_offset', -1, ...
    'freq_offset_pss', 0, ...
    'freq_offset_sss', 0, ...
    'freq_offset_total', config.InitialFOHz, ...
    'rxdataF_ssb', complex(zeros(4, size(rx, 1), fp.N_FFT)), ...
    'best_ssb', table());

observation = struct( ...
    'Success', false, ...
    'Grid', complex(zeros(0, 0)), ...
    'PCI', -1, ...
    'SSBIndexCandidates', 0:(fp.Lmax - 1), ...
    'TimingOffsetSamples', -1, ...
    'CFOHz', NaN, ...
    'NID2', -1, ...
    'NID1', -1, ...
    'PSSPeakToAvg', NaN, ...
    'SSSMetricNorm', NaN);

requiredSamples = 4 * (fp.N_FFT + fp.nb_prefix_samples);
if rxLen < requiredSamples || any(~isfinite(rx(:)))
    return;
end

% Step 0: Initial frequency offset compensation (nr_scan_ssb)
nIdx = 0:(rxLen - 1);
if config.InitialFOHz ~= 0
    rx = rx .* exp(-1j * 2 * pi * config.InitialFOHz * nIdx / fp.sampling_rate);
end

% Step 1 & 2: Time-domain PSS generation, sliding correlation & FFO
[pssTime, dPss] = oaisync.generate_pss_time(fp);
pssCands = oaisync.pss_search_time(rx, pssTime, fp, config);

% Step 3-5: Iterate PSS candidates (sorted by peak_val descending)
fOffApplied = 0; % cumulative FO applied inside candidate loop
for c = 1:numel(pssCands)
    cand = pssCands(c);
    if ~cand.pss_found
        continue;
    end

    ssbTimeOff0 = cand.sync_pos - fp.nb_prefix_samples;
    if ssbTimeOff0 < 0 || (ssbTimeOff0 + requiredSamples) > rxLen
        continue;
    end

    % Step 3: Compensate PSS FFO (reverting previous failed candidate's FO if any)
    targetFo = 0;
    if config.ApplyFreqOffset
        targetFo = cand.freq_offset_pss;
    end
    deltaFo = targetFo - fOffApplied;
    if deltaFo ~= 0
        rx = rx .* exp(-1j * 2 * pi * deltaFo * nIdx / fp.sampling_rate);
        fOffApplied = targetFo;
    end

    % Step 4: 4-symbol SSB OFDM demodulation (1/8 CP back-off + timeshift rot)
    [rxdataF_ssb, ssbGrid] = oaisync.demod_ssb_oai(rx, ssbTimeOff0, fp, config);

    % Step 5: SSS detection + residual FFO
    [sssOk, nid1, nidCell, foSss, sssMetric] = oaisync.sss_detect( ...
        rxdataF_ssb, cand.nid2, dPss, fp, config);
    if ~sssOk
        continue;
    end
    if config.TargetNIDCell >= 0 && nidCell ~= config.TargetNIDCell
        continue;
    end

    % Optional toggle: re-compensate residual SSS FFO before PBCH
    if config.CompensateSSSResidualFO && config.ApplyFreqOffset && foSss ~= 0
        rx = rx .* exp(-1j * 2 * pi * foSss * nIdx / fp.sampling_rate);
        fOffApplied = fOffApplied + foSss;
        [rxdataF_ssb, ssbGrid] = oaisync.demod_ssb_oai(rx, ssbTimeOff0, fp, config);
    end

    % Step 6: PBCH DM-RS hypothesis ranking
    [bestSsbTable, ssbCandidates] = oaisync.rank_pbch_dmrs(rxdataF_ssb, nidCell, fp);

    oaiOut.cell_detected = true;
    oaiOut.nid2 = cand.nid2;
    oaiOut.nid1 = nid1;
    oaiOut.nid_cell = nidCell;
    oaiOut.sync_pos = cand.sync_pos;
    oaiOut.ssb_time_offset = ssbTimeOff0;
    oaiOut.freq_offset_pss = cand.freq_offset_pss;
    oaiOut.freq_offset_sss = foSss;
    oaiOut.freq_offset_total = config.InitialFOHz + cand.freq_offset_pss + foSss;
    oaiOut.rxdataF_ssb = rxdataF_ssb;
    oaiOut.best_ssb = bestSsbTable;

    observation.Success = true;
    observation.Grid = ssbGrid;
    observation.PCI = nidCell;
    observation.SSBIndexCandidates = ssbCandidates;
    observation.TimingOffsetSamples = ssbTimeOff0;
    observation.CFOHz = oaiOut.freq_offset_total;
    observation.NID2 = cand.nid2;
    observation.NID1 = nid1;
    observation.PSSPeakToAvg = cand.peak_val / max(cand.avg, eps);
    observation.SSSMetricNorm = sssMetric;
    return;
end
end
