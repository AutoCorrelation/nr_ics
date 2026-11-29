function tests = test_core_diagnostics
% Function-based tests for receiver correlation and PBCH symbol diagnostics.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
projectRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(projectRoot, 'matlab'));
config = nrssb.default_config();
config.FigureVisible = "off";
profile = nrssb.load_profile('lgu');
payload = double(mod((0:23).', 2));
tx = nrssb.generate(profile, payload, 77);
observation = nrssb.search(tx.Waveform, profile, config);
testCase.assumeTrue(observation.Success, ...
    'The deterministic noiseless fixture must synchronize.');
testCase.TestData.ProjectRoot = projectRoot;
testCase.TestData.Config = config;
testCase.TestData.Profile = profile;
testCase.TestData.Observation = observation;
end

function testDefaultDiagnosticsAreEnabledAndInteractive(testCase)
config = nrssb.default_config();
verifyTrue(testCase, config.MakeDiagnosticPlots);
verifyEqual(testCase, config.FigureVisible, "on");
end

function testNormalSearchDoesNotRetainDenseTimeTrace(testCase)
trace = testCase.TestData.Observation.PSSTimeCorrelation;
verifyEqual(testCase, trace.Status, "unavailable");
verifyEmpty(testCase, trace.SampleOffsets);
verifyEmpty(testCase, trace.Values);
end

function testCorrelationVectorsUseExpectedHypothesesAndRange(testCase)
observation = testCase.TestData.Observation;
expected = {observation.Correlations.PSS, ...
    observation.Correlations.SSS, observation.Correlations.PBCHDMRS};
expectedHypotheses = {0:2, 0:335, 0:7};
expectedLengths = [3 336 8];
for index = 1:numel(expected)
    verifyEqual(testCase, expected{index}.Hypotheses, expectedHypotheses{index});
    verifyEqual(testCase, size(expected{index}.Values), ...
        [1 expectedLengths(index)]);
    verifyTrue(testCase, isreal(expected{index}.Values));
    verifyTrue(testCase, all(isfinite(expected{index}.Values)));
    verifyGreaterThanOrEqual(testCase, min(expected{index}.Values), 0);
    verifyLessThanOrEqual(testCase, max(expected{index}.Values), 1);
end

profile = testCase.TestData.Profile;
[~, pssPeak] = max(observation.Correlations.PSS.Values);
[~, sssPeak] = max(observation.Correlations.SSS.Values);
[~, dmrsPeak] = max(observation.Correlations.PBCHDMRS.Values);
verifyEqual(testCase, observation.Correlations.PSS.Hypotheses(pssPeak), ...
    mod(profile.PCI, 3));
verifyEqual(testCase, observation.Correlations.SSS.Hypotheses(sssPeak), ...
    floor(profile.PCI / 3));
verifyEqual(testCase, ...
    observation.Correlations.PBCHDMRS.Hypotheses(dmrsPeak), profile.SSBIndex);
end

function testCorrelationAndRoughnessResultsRemainIndependent(testCase)
observation = testCase.TestData.Observation;
[rankedIndices, roughnessScores] = nrssb.core_rank_ssb_index( ...
    observation.Grid, observation.PCI);
verifyEqual(testCase, observation.SSBIndexCandidates, rankedIndices);
verifyEqual(testCase, observation.DMRSScores, roughnessScores);

recomputed = nrssb.core_compute_correlations( ...
    observation.Grid, observation.PCI, observation.NID2);
verifyEqual(testCase, observation.Correlations, recomputed);
end

function testTimeCorrelationPeakUsesZeroBasedInputSampleAndTracksInjectedDelay(testCase)
profile = testCase.TestData.Profile;
payload = double(mod((0:23).', 2));
tx = nrssb.generate(profile, payload, 77);
noiseStream = RandStream("mt19937ar", "Seed", 9127);
noise = 1e-4 .* (randn(noiseStream, size(tx.Waveform)) + ...
    1i .* randn(noiseStream, size(tx.Waveform))) ./ sqrt(2);
received = tx.Waveform + noise;
trace = nrssb.core_compute_pss_time_correlation(received, profile, 0);
delay = 37;
delayedTrace = nrssb.core_compute_pss_time_correlation( ...
    [zeros(delay, 1); received], profile, 0);

verifyEqual(testCase, trace.Status, "available");
verifyEqual(testCase, trace.NID2Hypotheses, 0:2);
verifySize(testCase, trace.Values, [numel(received) - ...
    trace.ReferenceLengthSamples + 1, 3]);
verifyTrue(testCase, all(isfinite(trace.Values(:))));
verifyGreaterThanOrEqual(testCase, min(trace.Values(:)), 0);
verifyLessThanOrEqual(testCase, max(trace.Values(:)), 1);
[~, maximumLinearIndex] = max(trace.Values(:));
[maximumOffsetIndex, maximumNID2Index] = ...
    ind2sub(size(trace.Values), maximumLinearIndex);
expectedPssStart = tx.PrefixSamples + sum(tx.OFDMInfo.SymbolLengths( ...
    1:tx.SSBStartSymbolInSlot));
verifyEqual(testCase, trace.SampleOffsets(maximumOffsetIndex), ...
    expectedPssStart);
verifyEqual(testCase, trace.NID2Hypotheses(maximumNID2Index), ...
    mod(profile.PCI, 3));

profileWithoutTransmitterHints = rmfield(profile, {'PCI', 'SSBIndex'});
withoutHintsTrace = nrssb.core_compute_pss_time_correlation( ...
    received, profileWithoutTransmitterHints, 0);
verifyEqual(testCase, withoutHintsTrace.Values, trace.Values, ...
    'AbsTol', 1e-12);

cfoHz = -3911;
sampleNumber = (0:(numel(received) - 1)).';
cfoWaveform = received .* exp(1i * 2 * pi * cfoHz .* sampleNumber ./ ...
    profile.SampleRate);
cfoCorrectedTrace = nrssb.core_compute_pss_time_correlation( ...
    cfoWaveform, profile, cfoHz);
[cfoCorrectedPeak, cfoCorrectedLinearIndex] = ...
    max(cfoCorrectedTrace.Values(:));
[cfoCorrectedOffsetIndex, cfoCorrectedNID2Index] = ind2sub( ...
    size(cfoCorrectedTrace.Values), cfoCorrectedLinearIndex);
verifyEqual(testCase, ...
    cfoCorrectedTrace.SampleOffsets(cfoCorrectedOffsetIndex), ...
    expectedPssStart);
verifyEqual(testCase, ...
    cfoCorrectedTrace.NID2Hypotheses(cfoCorrectedNID2Index), ...
    mod(profile.PCI, 3));
verifyEqual(testCase, cfoCorrectedPeak, max(trace.Values(:)), ...
    'AbsTol', 1e-9);

[~, delayedMaximumLinearIndex] = max(delayedTrace.Values(:));
[delayedOffsetIndex, ~] = ind2sub( ...
    size(delayedTrace.Values), delayedMaximumLinearIndex);
verifyEqual(testCase, delayedTrace.SampleOffsets(delayedOffsetIndex), ...
    trace.SampleOffsets(maximumOffsetIndex) + delay);
end

function testTimeCorrelationHandlesZeroShortEmptyAndFailedInputs(testCase)
profile = testCase.TestData.Profile;
waveformLength = 1200;
zeroTrace = nrssb.core_compute_pss_time_correlation( ...
    complex(zeros(waveformLength, 1)), profile, 0);
verifyEqual(testCase, zeroTrace.Status, "available");
verifyTrue(testCase, all(isfinite(zeroTrace.Values(:))));
verifyEqual(testCase, zeroTrace.Values, zeros( ...
    waveformLength - zeroTrace.ReferenceLengthSamples + 1, 3));

shortTrace = nrssb.core_compute_pss_time_correlation( ...
    complex(zeros(16, 1)), profile, 0);
verifyEqual(testCase, shortTrace.Status, "unavailable");
verifyEmpty(testCase, shortTrace.SampleOffsets);
verifyEmpty(testCase, shortTrace.Values);

emptyTrace = nrssb.core_compute_pss_time_correlation( ...
    complex(zeros(0, 1)), profile, 0);
verifyEqual(testCase, emptyTrace.Status, "unavailable");
verifyEmpty(testCase, emptyTrace.SampleOffsets);
verifyEmpty(testCase, emptyTrace.Values);

missingCfoTrace = nrssb.core_compute_pss_time_correlation( ...
    complex(zeros(waveformLength, 1)), profile, NaN);
verifyEqual(testCase, missingCfoTrace.Status, "unavailable");
verifyEmpty(testCase, missingCfoTrace.Values);
end

function testReceivedAndEqualizedPBCHAreActualReceiverVectors(testCase)
observation = testCase.TestData.Observation;
profile = testCase.TestData.Profile;
config = testCase.TestData.Config;
noiseVariance = 1e-9;
estimator = "LS + interpolation";
decoded = nrssb.decode(observation, estimator, noiseVariance, profile, config);

verifyTrue(testCase, decoded.Success);
verifySize(testCase, decoded.ReceivedPBCH, [432 1]);
verifySize(testCase, decoded.EqualizedPBCH, [432 1]);
verifyFalse(testCase, isreal(decoded.ReceivedPBCH));
verifyFalse(testCase, isreal(decoded.EqualizedPBCH));
pbchIndices = nrPBCHIndices(observation.PCI);
verifyEqual(testCase, decoded.ReceivedPBCH, ...
    complex(observation.Grid(pbchIndices(:))));

channelEstimate = nrssb.estimate(observation.Grid, observation.PCI, ...
    decoded.SSBIndex, estimator, noiseVariance, config);
[expectedEqualized, ~] = nrEqualizeMMSE( ...
    reshape(decoded.ReceivedPBCH, [], 1, 1), ...
    reshape(channelEstimate(pbchIndices(:)), [], 1, 1), noiseVariance);
verifyEqual(testCase, decoded.EqualizedPBCH, ...
    complex(expectedEqualized(:)), 'AbsTol', 1e-12);
end

function testCrcFailureStillReturnsSelectedEqualizerOutput(testCase)
observation = testCase.TestData.Observation;
profile = testCase.TestData.Profile;
config = testCase.TestData.Config;
noiseVariance = 1e-9;
estimator = "LS + interpolation";
pbchIndices = nrPBCHIndices(observation.PCI);
observation.Grid(pbchIndices(:)) = complex(zeros(numel(pbchIndices), 1));
decoded = nrssb.decode(observation, estimator, noiseVariance, profile, config);

verifyFalse(testCase, decoded.Success);
verifyNotEqual(testCase, decoded.CRC, 0);
verifyEqual(testCase, decoded.SSBIndex, observation.SSBIndexCandidates(end));
verifySize(testCase, decoded.ReceivedPBCH, [432 1]);
verifySize(testCase, decoded.EqualizedPBCH, [432 1]);
verifyEqual(testCase, decoded.ReceivedPBCH, complex(zeros(432, 1)));

channelEstimate = nrssb.estimate(observation.Grid, observation.PCI, ...
    decoded.SSBIndex, estimator, noiseVariance, config);
[expectedEqualized, ~] = nrEqualizeMMSE( ...
    reshape(decoded.ReceivedPBCH, [], 1, 1), ...
    reshape(channelEstimate(pbchIndices(:)), [], 1, 1), noiseVariance);
verifyEqual(testCase, decoded.EqualizedPBCH, ...
    complex(expectedEqualized(:)), 'AbsTol', 1e-12);
end

function testFailedSearchKeepsDiagnosticsUnavailable(testCase)
profile = testCase.TestData.Profile;
config = testCase.TestData.Config;
observation = nrssb.search(complex(zeros(128, 1)), profile, config);
verifyFalse(testCase, observation.Success);
verifyEmpty(testCase, observation.Correlations.PSS.Hypotheses);
verifyEmpty(testCase, observation.Correlations.PSS.Values);
verifyEmpty(testCase, observation.Correlations.SSS.Hypotheses);
verifyEmpty(testCase, observation.Correlations.SSS.Values);
verifyEmpty(testCase, observation.Correlations.PBCHDMRS.Hypotheses);
verifyEmpty(testCase, observation.Correlations.PBCHDMRS.Values);
verifyEqual(testCase, observation.PSSTimeCorrelation.Status, "unavailable");
verifyEmpty(testCase, observation.PSSTimeCorrelation.SampleOffsets);
verifyEmpty(testCase, observation.PSSTimeCorrelation.Values);

decoded = nrssb.decode(observation, "LS + interpolation", 1e-9, ...
    profile, config);
verifyFalse(testCase, decoded.Success);
verifyEmpty(testCase, decoded.ReceivedPBCH);
verifyEmpty(testCase, decoded.EqualizedPBCH);
end

function testMeasuredZeroGridIsNotReportedAsMissing(testCase)
correlations = nrssb.core_compute_correlations( ...
    complex(zeros(240, 4)), 960, 0);
verifyEqual(testCase, correlations.PSS.Values, zeros(1, 3));
verifyEqual(testCase, correlations.SSS.Values, zeros(1, 336));
verifyEqual(testCase, correlations.PBCHDMRS.Values, zeros(1, 8));
end
