function tests = test_estimation
%TEST_ESTIMATION Tests for channel application and DM-RS channel estimators.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
projectRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(projectRoot, 'matlab'));
testCase.TestData.ProjectRoot = projectRoot;
end

function testFlatNoiselessPilots(testCase)
pci = 960;
ibar = 4;
flatChannel = 0.73 - 0.21i;
receivedGrid = pilot_observation(pci, ibar, ...
    repmat(flatChannel, 240, 4));
config = estimator_config();
estimators = ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"];

for estimator = estimators
    estimate = nrssb.estimate(receivedGrid, pci, ibar, estimator, 0, config);
    verifySize(testCase, estimate, [240 4]);
    verifyTrue(testCase, all(isfinite(estimate(:))));
    verifyLessThan(testCase, sqrt(mean(abs(estimate(:) - flatChannel).^2)), 0.03, ...
        sprintf('%s should recover noiseless flat pilots.', estimator));
end
end

function testNonflatSyntheticPilotChannelUsesDMRSOnly(testCase)
pci = 508;
ibar = 1;
subcarrier = (0:239).';
symbolTime = 0:3;
frequencyResponse = 0.78 + 0.22 .* exp(-1i * 2*pi*subcarrier/240);
truth = frequencyResponse .* exp(1i * 0.025 .* symbolTime);
receivedGrid = pilot_observation(pci, ibar, truth);
changedData = receivedGrid;
pilotIndices = nrPBCHDMRSIndices(pci);
dataMask = true(size(changedData));
dataMask(pilotIndices) = false;
changedData(dataMask) = 1000 - 700i;
config = estimator_config();
estimators = ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"];

for estimator = estimators
    estimate = nrssb.estimate(receivedGrid, pci, ibar, estimator, 1e-3, config);
    changedEstimate = nrssb.estimate(changedData, pci, ibar, estimator, ...
        1e-3, config);
    verifySize(testCase, estimate, [240 4]);
    verifyTrue(testCase, all(isfinite(estimate(:))));
    verifyLessThan(testCase, sqrt(mean(abs(estimate(:) - truth(:)).^2)), 0.25, ...
        sprintf('%s should track the smooth non-flat synthetic channel.', estimator));
    verifyEqual(testCase, estimate, changedEstimate, 'AbsTol', 1e-12, ...
        sprintf('%s must ignore non-DM-RS resource elements.', estimator));
end
end

function testDFTHandlesTimingShiftedMultipath(testCase)
pci = 960;
ibar = 4;
subcarrier = (0:239).';
% A four-sample late FFT window shifts the physical 0- and 8-sample paths
% to approximately -0.94 and +0.94 bins in the 240-point SSB delay grid.
timingShiftSamples = 4;
latePathSamples = 8;
nfft = 1024;
truthByFrequency = 0.65 .* exp(1i * 2*pi * subcarrier * ...
    timingShiftSamples / nfft) + ...
    0.35 .* exp(-1i * 2*pi * subcarrier * ...
    (latePathSamples - timingShiftSamples) / nfft);
truth = repmat(truthByFrequency, 1, 4);
receivedGrid = pilot_observation(pci, ibar, truth);
config = estimator_config();
[timingAware, diagnostics] = nrssb.estimate(receivedGrid, pci, ibar, ...
    "DFT/IDFT", 0, config);

pilotData = pilot_data_from_grid(receivedGrid, pci, ibar);
causalOnly = nrssb.estimate_dft_idft(pilotData, config.DelaySpread, ...
    config.DFTDelaySpreadMultiplier, config.SCSkHz * 1e3, nfft, ...
    30.72e6, 0);
timingAwareError = sqrt(mean(abs(timingAware(:,2) - truth(:,2)).^2));
causalOnlyError = sqrt(mean(abs(causalOnly(:,2) - truth(:,2)).^2));

verifyEqual(testCase, diagnostics.MethodDetails.ReceiverTimingMarginSamples, 72);
verifyGreaterThan(testCase, diagnostics.MethodDetails.RetainedNegativeDelayBins, 0);
verifyGreaterThan(testCase, causalOnlyError, 0.25, ...
    'A causal-only window should lose the early path after a late FFT timing shift.');
verifyLessThan(testCase, timingAwareError, 0.15, ...
    'The bounded CP timing margin should recover the shifted multipath response.');
end

function testLMMSEHandlesPositiveAndNegativeTimingShiftedPilots(testCase)
pci = 960;
ibar = 4;
subcarrier = (0:239).';
nfft = 1024;
config = estimator_config();
config.Nfft = nfft;
config.SampleRate = 30.72e6;
symbolPhase = exp(1i * 1.9 .* (0:3));
timingShifts = [-48 48];

for timingShift = timingShifts
    truthByFrequency = 0.65 .* exp(1i * 2*pi*subcarrier * ...
        timingShift / nfft) + ...
        0.35 .* exp(-1i * 2*pi*subcarrier * ...
        (8 - timingShift) / nfft);
    truth = truthByFrequency .* symbolPhase;
    receivedGrid = pilot_observation(pci, ibar, truth);
    [estimate, diagnostics] = nrssb.estimate(receivedGrid, pci, ibar, ...
        "LMMSE", 1e-3, config);

    verifyLessThan(testCase, sqrt(mean(abs(estimate(:) - truth(:)).^2)), ...
        0.02, sprintf('LMMSE should recover a %d-sample shifted multipath channel.', ...
        timingShift));
    verifyLessThan(testCase, abs( ...
        diagnostics.MethodDetails.EquivalentTimingOffsetSamples - timingShift), ...
        3, 'DM-RS-only phase fitting should locate both timing-shift signs.');
    verifyGreaterThan(testCase, diagnostics.MethodDetails.TimingMarginSamples, ...
        abs(timingShift));
    verifyEqual(testCase, ...
        diagnostics.MethodDetails.TemporalPhaseRadBySymbol(2:4), ...
        [0 1.9 3.8], 'AbsTol', 0.03);
end
end

function testNoisyAwgnCRCRecoveryAcrossSNRsAndSeeds(testCase)
callerRngState = rng;
rngCleanup = onCleanup(@() rng(callerRngState));
config = nrssb.default_config();
profile = nrssb.load_profile("lgu");
waveformSeeds = [191 527 8303];
snrValues = [0 10 20];
estimators = config.Estimators;

for trialIndex = 1:numel(waveformSeeds)
    rng(waveformSeeds(trialIndex), 'twister');
    mib = randi([0 1], 24, 1);
    tx = nrssb.generate(profile, mib, trialIndex - 1);

    for snrIndex = 1:numel(snrValues)
        snrDb = snrValues(snrIndex);
        channelSeed = 9000 + trialIndex * 31 + snrIndex;
        received = nrssb.apply_channel(tx, "AWGN", snrDb, ...
            config, channelSeed);
        observation = nrssb.search(received.Waveform, profile, config);
        verifyTrue(testCase, observation.Success, sprintf( ...
            'AWGN search should succeed at %g dB for waveform seed %d.', ...
            snrDb, waveformSeeds(trialIndex)));

        for estimator = estimators
            decoded = nrssb.decode(observation, estimator, ...
                received.FrequencyNoiseVariance, profile, config);
            if snrDb >= 10
                verifyEqual(testCase, decoded.CRC, 0, sprintf( ...
                    '%s should pass CRC at %g dB for waveform seed %d.', ...
                    estimator, snrDb, waveformSeeds(trialIndex)));
            end
        end
    end
end
end

function testFIRDoesNotBridgeDMRSGapInItsSmoothingSupport(testCase)
pci = 508;
indices = nrPBCHDMRSIndices(pci);
[rows, symbols] = ind2sub([240 4], indices);
middleRows = sort(rows(symbols == 3));
gaps = diff(middleRows);
[largestGap, splitAfter] = max(gaps);
verifyGreaterThan(testCase, largestGap, 1.5 * median(gaps));

pilotData = struct('Subcarriers', double(rows(:)), ...
    'Symbols', double(symbols(:)), 'LS', ones(numel(indices),1));
changedPilotData = pilotData;
middleRightRows = middleRows(splitAfter + 1:end);
changeMask = symbols == 3 & ismember(rows, middleRightRows);
changedPilotData.LS(changeMask) = 100;

[baseline, pilotSymbols] = nrssb.estimate_pilot_grid(pilotData, 9);
[changed, changedSymbols] = nrssb.estimate_pilot_grid(changedPilotData, 9);
frequencyColumn = find(pilotSymbols == 3, 1);
verifyEqual(testCase, changedSymbols, pilotSymbols);
verifyEqual(testCase, baseline(middleRows(splitAfter), frequencyColumn), 1, ...
    'AbsTol', 1e-12);
verifyEqual(testCase, changed(middleRows(splitAfter), frequencyColumn), 1, ...
    'AbsTol', 1e-12, ...
    'Right-side pilots across the large gap must not enter the left FIR window.');
verifyEqual(testCase, changed(middleRows(splitAfter + 1), frequencyColumn), 100, ...
    'AbsTol', 1e-12);
end

function testEstimatorNameValidation(testCase)
receivedGrid = complex(zeros(240,4));
verifyError(testCase, @() nrssb.estimate(receivedGrid, 1, 0, ...
    "unknown", 0.1, estimator_config()), 'nrssb:estimate:UnknownEstimator');
end

function testAllChannelsSmokeAndSeedReproducibility(testCase)
tx = make_test_waveform();
config = channel_config();
channelNames = ["AWGN", "TDL-B", "CDL-B"];
stateBefore = rng;

for channelName = channelNames
    first = nrssb.apply_channel(tx, channelName, 8, config, 21401);
    second = nrssb.apply_channel(tx, channelName, 8, config, 21401);
    verifyTrue(testCase, isvector(first.Waveform));
    verifyTrue(testCase, all(isfinite(first.Waveform(:))));
    verifyEqual(testCase, first.Waveform, second.Waveform, 'AbsTol', 0);
    verifyEqual(testCase, first.FrequencyNoiseVariance, 10^(-8/10), ...
        'RelTol', 1e-12);
    verifyEqual(testCase, first.TimeNoiseVariance, ...
        first.FrequencyNoiseVariance / tx.OFDMInfo.Nfft, 'RelTol', 1e-12);
    verifyTrue(testCase, first.Diagnostics.NormalizePathGains);
    verifyTrue(testCase, first.Diagnostics.NormalizeChannelOutputs);
    if channelName ~= "AWGN"
        verifyGreaterThan(testCase, first.Diagnostics.TailSamples, 0);
        verifyGreaterThan(testCase, numel(first.Waveform), numel(tx.Waveform));
    end
end

verifyEqual(testCase, rng, stateBefore, ...
    'Channel application must not change the caller random stream.');
end

function testGridDomainNoiseCalibration(testCase)
tx = make_test_waveform();
config = channel_config();
channelNames = ["AWGN", "TDL-B", "CDL-B"];
snrDb = 10;

for channelName = channelNames
    noisy = nrssb.apply_channel(tx, channelName, snrDb, config, 21402);
    nearlyNoiseless = nrssb.apply_channel(tx, channelName, 200, config, 21402);
    sigma = sqrt(noisy.TimeNoiseVariance);
    highSnrSigma = sqrt(nearlyNoiseless.TimeNoiseVariance);
    recoveredNoise = (noisy.Waveform - nearlyNoiseless.Waveform) .* ...
        (sigma / (sigma - highSnrSigma));
    noiseGrid = nrOFDMDemodulate(recoveredNoise, 20, 30, 0, ...
        Nfft=1024, SampleRate=30.72e6);
    empiricalVariance = mean(abs(noiseGrid(:)).^2);
    verifyEqual(testCase, empiricalVariance, noisy.FrequencyNoiseVariance, ...
        'RelTol', 0.08, ...
        sprintf('%s grid-domain noise variance should match the analytic value.', ...
            channelName));
end
end

function receivedGrid = pilot_observation(pci, ibar, truth)
indices = nrPBCHDMRSIndices(pci);
pilots = nrPBCHDMRS(pci, ibar);
receivedGrid = complex(zeros(240,4));
receivedGrid(indices) = pilots(:) .* truth(indices);
end

function pilotData = pilot_data_from_grid(receivedGrid, pci, ibar)
indices = nrPBCHDMRSIndices(pci);
references = nrPBCHDMRS(pci, ibar);
[rows, symbols] = ind2sub([240 4], indices);
pilotData = struct('Indices', indices(:), ...
    'Subcarriers', double(rows(:)), ...
    'Symbols', double(symbols(:)), ...
    'Reference', references(:), ...
    'LS', receivedGrid(indices(:)) ./ references(:));
end

function tx = make_test_waveform()
grid = complex(ones(240,14));
[waveform, ofdmInfo] = nrOFDMModulate(grid, 30, 0, ...
    Nfft=1024, SampleRate=30.72e6);
tx = struct;
tx.Waveform = waveform;
tx.Profile = struct('SampleRate', 30.72e6, ...
    'CarrierFrequencyHz', 3.5e9, 'Nfft', 1024);
tx.OFDMInfo = ofdmInfo;
end

function config = estimator_config()
config = struct('DelaySpread', 100e-9, ...
    'MaximumDopplerShift', 5, ...
    'FIRLength', 9, ...
    'DFTDelaySpreadMultiplier', 5, ...
    'SCSkHz', 30);
end

function config = channel_config()
config = struct('DelaySpread', 100e-9, ...
    'MaximumDopplerShift', 5);
end
