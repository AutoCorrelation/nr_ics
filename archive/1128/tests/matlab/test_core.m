function tests = test_core
% Function-based tests for metadata, isolated SSB generation, and decoding.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
projectRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(projectRoot, 'matlab'));
testCase.TestData.ProjectRoot = projectRoot;
end

function testCaptureProfiles(testCase)
operators = {'lgu', 'skt', 'kt'};
expectedPCI = [960 508 325];
expectedSSBIndex = [4 1 1];
expectedKssbValues = [12 12 16];
for profileIndex = 1:numel(operators)
    profile = nrssb.load_profile(operators{profileIndex});
    verifyEqual(testCase, profile.PCI, expectedPCI(profileIndex));
    verifyEqual(testCase, profile.SSBIndex, expectedSSBIndex(profileIndex));
    verifyEqual(testCase, profile.Kssb, expectedKssbValues(profileIndex));
    verifyEqual(testCase, profile.SCSkHz, 30);
    verifyEqual(testCase, profile.SampleRate, 30.72e6);
    verifyEqual(testCase, profile.Nfft, 1024);
    verifyEqual(testCase, profile.Lmax, 8);
    verifyEqual(testCase, profile.SSBPattern, "Case C");
    verifyTrue(testCase, isfield(profile, 'Metadata'));
end
verifyEqual(testCase, nrssb.load_profile('LG U+').Operator, "lgu");
end

function testDefaultConfigMatchesContract(testCase)
config = nrssb.default_config();
verifyEqual(testCase, config.Operator, "lgu");
verifyEqual(testCase, config.SNRdB, -15:5:15);
verifyEqual(testCase, config.TrialsPerSNR, 100);
verifyEqual(testCase, config.Seed, 20261112);
verifyEqual(testCase, config.ChannelModels, ["AWGN", "TDL-B", "CDL-B"]);
verifyEqual(testCase, config.Estimators, ...
    ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"]);
verifyEqual(testCase, config.DelaySpread, 100e-9);
verifyEqual(testCase, config.MaximumDopplerShift, 5);
verifyEqual(testCase, config.ListLength, 8);
verifyEqual(testCase, config.FIRLength, 9);
verifyEqual(testCase, config.DFTDelaySpreadMultiplier, 5);
verifyEqual(testCase, config.CoarseCFOHz, -15000:2500:15000);
verifyEqual(testCase, config.OutputDirectory, fullfile( ...
    testCase.TestData.ProjectRoot, 'results', 'matlab_ssb'));
verifyTrue(testCase, config.SaveResults);
verifyTrue(testCase, config.MakePlots);
verifyTrue(testCase, config.MakeDiagnosticPlots);
verifyEqual(testCase, config.FigureVisible, "on");
end

function testNoiselessRoundTripAllProfilesAndEstimators(testCase)
config = nrssb.default_config();
config.FigureVisible = "off";
% Synthetic BCH transport payload for coding round trips, not an ASN.1 MIB.
syntheticPayload = double(mod((0:23).', 2));
operators = {'lgu', 'skt', 'kt'};
expectedPCI = [960 508 325];
expectedSSBIndex = [4 1 1];
expectedKssbValues = [12 12 16];

for profileIndex = 1:numel(operators)
    profile = nrssb.load_profile(operators{profileIndex});
    tx = nrssb.generate(profile, syntheticPayload, 77);
    verifyEqual(testCase, size(tx.Grid), [profile.NumPRB * 12 14]);
    verifyEqual(testCase, tx.SSBStartSymbol, ...
        nrssb.core_case_c_start_symbol(expectedSSBIndex(profileIndex)));
    verifyEqual(testCase, tx.InitialSlot, floor(tx.SSBStartSymbol / 14));
    verifyEqual(testCase, tx.BCHIndexOffset, expectedKssbValues(profileIndex));
    verifyLessThan(testCase, numel(tx.Waveform), 3e4);

    observation = nrssb.search(tx.Waveform, profile, config);
    verifyTrue(testCase, observation.Success);
    verifyEqual(testCase, observation.PCI, expectedPCI(profileIndex));
    verifyEqual(testCase, observation.SSBIndexCandidates(1), ...
        expectedSSBIndex(profileIndex));
    verifyEqual(testCase, size(observation.Grid), [240 4]);
    verifyNoiselessCorrelationDiagnostics(testCase, observation, ...
        expectedPCI(profileIndex), expectedSSBIndex(profileIndex));

    for estimator = config.Estimators
        decoded = nrssb.decode(observation, estimator, 1e-9, profile, config);
        verifyTrue(testCase, decoded.Success, ...
            sprintf('%s failed for %s.', estimator, operators{profileIndex}));
        verifyEqual(testCase, decoded.CRC, 0);
        verifyEqual(testCase, decoded.PCI, expectedPCI(profileIndex));
        verifyEqual(testCase, decoded.SSBIndex, expectedSSBIndex(profileIndex));
        verifyEqual(testCase, decoded.MIB, syntheticPayload);
    end
end
end

function testBlindSearchTimingAndCFO(testCase)
config = nrssb.default_config();
config.FigureVisible = "off";
profile = nrssb.load_profile('skt');
syntheticPayload = double(mod((0:23).', 2));
tx = nrssb.generate(profile, syntheticPayload, 91);
delaySamples = 37;
cfoHz = -3911;
waveform = [complex(zeros(delaySamples, 1)); tx.Waveform; ...
    complex(zeros(50, 1))];
sampleNumber = (0:(numel(waveform) - 1)).';
waveform = waveform .* exp(1i * 2 * pi * cfoHz * ...
    sampleNumber / profile.SampleRate);

observation = nrssb.search(waveform, profile, config);
expectedTiming = delaySamples + tx.PrefixSamples + ...
    sum(tx.OFDMInfo.SymbolLengths(1:tx.SSBStartSymbolInSlot));
verifyTrue(testCase, observation.Success);
verifyEqual(testCase, observation.PCI, 508);
verifyEqual(testCase, observation.SSBIndexCandidates(1), 1);
verifyEqual(testCase, observation.TimingOffsetSamples, expectedTiming);
verifyEqual(testCase, observation.CFOHz, cfoHz, 'AbsTol', 2);

decoded = nrssb.decode(observation, "LS + interpolation", 1e-9, ...
    profile, config);
verifyTrue(testCase, decoded.Success);
verifyEqual(testCase, decoded.MIB, syntheticPayload);
end

function testShortAndEmptyObservationsFailCleanly(testCase)
config = nrssb.default_config();
config.FigureVisible = "off";
profile = nrssb.load_profile('kt');
shortObservation = nrssb.search(complex(zeros(128, 1)), profile, config);
verifyFalse(testCase, shortObservation.Success);
verifyEqual(testCase, shortObservation.PCI, -1);
verifyEmpty(testCase, shortObservation.Grid);
verifyEmpty(testCase, shortObservation.Correlations.PSS.Hypotheses);
verifyEmpty(testCase, shortObservation.Correlations.PSS.Values);
verifyEmpty(testCase, shortObservation.Correlations.SSS.Hypotheses);
verifyEmpty(testCase, shortObservation.Correlations.SSS.Values);
verifyEmpty(testCase, shortObservation.Correlations.PBCHDMRS.Hypotheses);
verifyEmpty(testCase, shortObservation.Correlations.PBCHDMRS.Values);

emptyObservation = shortObservation;
decoded = nrssb.decode(emptyObservation, "LS + interpolation", 1e-9, ...
    profile, config);
verifyFalse(testCase, decoded.Success);
verifyEqual(testCase, decoded.CRC, 1);
verifyEmpty(testCase, decoded.ReceivedPBCH);
verifyEmpty(testCase, decoded.EqualizedPBCH);
end

function verifyNoiselessCorrelationDiagnostics(testCase, observation, ...
        expectedPCI, expectedSSBIndex)
correlations = observation.Correlations;
verifyCorrelationVector(testCase, correlations.PSS, 3);
verifyCorrelationVector(testCase, correlations.SSS, 336);
verifyCorrelationVector(testCase, correlations.PBCHDMRS, 8);

[~, peakPosition] = max(correlations.PSS.Values);
verifyEqual(testCase, correlations.PSS.Hypotheses(peakPosition), ...
    mod(expectedPCI, 3));
verifyEqual(testCase, max(correlations.PSS.Values), 1, 'AbsTol', 1e-10);
[~, peakPosition] = max(correlations.SSS.Values);
verifyEqual(testCase, correlations.SSS.Hypotheses(peakPosition), ...
    floor(expectedPCI / 3));
verifyEqual(testCase, max(correlations.SSS.Values), 1, 'AbsTol', 1e-10);
[~, peakPosition] = max(correlations.PBCHDMRS.Values);
verifyEqual(testCase, correlations.PBCHDMRS.Hypotheses(peakPosition), ...
    expectedSSBIndex);
verifyEqual(testCase, max(correlations.PBCHDMRS.Values), 1, ...
    'AbsTol', 1e-10);

% These results are reproducible from receiver outputs, without transmit data.
recomputed = nrssb.core_compute_correlations( ...
    observation.Grid, observation.PCI, observation.NID2);
verifyEqual(testCase, correlations, recomputed);
end

function verifyCorrelationVector(testCase, correlation, expectedLength)
verifyEqual(testCase, numel(correlation.Hypotheses), expectedLength);
verifyEqual(testCase, numel(correlation.Values), expectedLength);
verifyEqual(testCase, size(correlation.Hypotheses), [1 expectedLength]);
verifyEqual(testCase, size(correlation.Values), [1 expectedLength]);
verifyTrue(testCase, isreal(correlation.Hypotheses));
verifyTrue(testCase, isreal(correlation.Values));
verifyTrue(testCase, all(isfinite(correlation.Hypotheses)));
verifyTrue(testCase, all(isfinite(correlation.Values)));
verifyGreaterThanOrEqual(testCase, min(correlation.Values), 0);
verifyLessThanOrEqual(testCase, max(correlation.Values), 1);
end

