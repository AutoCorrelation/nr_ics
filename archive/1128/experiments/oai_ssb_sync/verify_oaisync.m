function ok = verify_oaisync()
%VERIFY_OAISYNC Self-test for OAI pre-CE sync and MDR/BLER experiment reporting.

oaiRoot = fileparts(mfilename('fullpath'));
projectRoot = fileparts(fileparts(oaiRoot));
addpath(fullfile(projectRoot, 'matlab'));
addpath(oaiRoot);

profile = nrssb.load_profile('lgu');
cfg = oaisync.default_config();
cfg.SaveResults = false;
cfg.MakePlots = false;

% 1. Clean waveform + known CFO + known delay verification
rng(12345, 'twister');
mib = randi([0 1], 24, 1);
tx = nrssb.generate(profile, mib, 42);
fp = oaisync.derive_frame_params(profile);

knownCfoHz = 4300; % within +/-30 kHz OAI PSS FFO range
nIdx = (0:(numel(tx.Waveform) - 1)).';
rxClean = tx.Waveform .* exp(1j * 2 * pi * knownCfoHz * nIdx / fp.sampling_rate);

[obs, oaiOut] = oaisync.search(rxClean, profile, cfg);
assert(obs.Success && oaiOut.cell_detected, 'Clean OAI search failed.');
assert(obs.PCI == profile.PCI, 'PCI mismatch: got %d, expected %d', obs.PCI, profile.PCI);
assert(obs.SSBIndexCandidates(1) == profile.SSBIndex, ...
    'Top SSB index mismatch: got %d, expected %d', obs.SSBIndexCandidates(1), profile.SSBIndex);
assert(abs(oaiOut.freq_offset_pss - knownCfoHz) < 500, ...
    'PSS FFO error too large: got %.1f Hz vs %.1f Hz', oaiOut.freq_offset_pss, knownCfoHz);

dec = nrssb.decode(obs, "LS + interpolation", 1e-4, profile, cfg);
assert(dec.CRC == 0, 'PBCH CRC failed on clean OAI-synced grid.');
assert(isequal(dec.MIB(:), mib(:)), 'Decoded MIB mismatch.');

% 2. End-to-end mini experiment verifying separated MDR and BLER metrics
cfgExp = oaisync.default_config();
cfgExp.ChannelModels = ["AWGN", "TDL-B"];
cfgExp.SNRdB = [-15, 10];
cfgExp.TrialsPerSNR = 10;
cfgExp.Estimators = ["LS + interpolation", "LS + FIR"];
cfgExp.SaveResults = true;
cfgExp.MakePlots = true;
cfgExp.FigureVisible = "off";
cfgExp.OutputDirectory = fullfile(projectRoot, 'results', 'oai_ssb_sync_verify');

res = oaisync.run_experiment(cfgExp);
T = res.Summary;
reqCols = ["PSS_SSS_MDR_Percent", "PSS_SSS_NoDetect_Percent", ...
    "Conditional_BLER_Percent", "Overall_BLER_Percent"];
assert(all(ismember(reqCols, string(T.Properties.VariableNames))), ...
    'Missing required MDR/BLER columns.');
assert(isfile(res.ArtifactPaths.CSV) && isfile(res.ArtifactPaths.PNG), ...
    'Expected CSV and PNG artifacts were not saved.');

disp(T(:, {'Channel', 'Estimator', 'SNRdB', 'PSS_SSS_MDR_Percent', ...
    'Conditional_BLER_Percent', 'Overall_BLER_Percent'}));
fprintf('verify_oaisync: ALL CHECKS PASSED.\n');
ok = true;
end
