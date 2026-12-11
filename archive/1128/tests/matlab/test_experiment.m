function tests = test_experiment
tests = functiontests(localfunctions);
end

function testSearchFailureRemainsInEveryDenominator(testCase)
state = makeExperimentState(1, 2, 1);
state = nrssb.experiment_accumulate_trial(state, 1, 1, false, []);

verifyEqual(testCase, state.Trials, ones(1, 2, 1));
verifyEqual(testCase, state.PassCount, zeros(1, 2, 1));
verifyEqual(testCase, state.SearchFailureCount, 1);
verifyEqual(testCase, state.DecodeAttemptCount, zeros(1, 2, 1));

summary = nrssb.experiment_make_summary( ...
    "AWGN", ["LS + interpolation", "LMMSE"], 0, ...
    state.Trials, state.PassCount);
verifyEqual(testCase, summary.Trials, [1; 1]);
verifyEqual(testCase, summary.SuccessRatePercent, [0; 0]);
end

function testOnlyZeroCRCAddsPassCount(testCase)
state = makeExperimentState(1, 2, 1);
state = nrssb.experiment_accumulate_trial(state, 1, 1, true, [0 1]);
verifyEqual(testCase, state.Trials, ones(1, 2, 1));
verifyEqual(testCase, state.PassCount, reshape([1 0], 1, 2, 1));
verifyEqual(testCase, state.SearchSuccessCount, 1);
verifyEqual(testCase, state.DecodeAttemptCount, ones(1, 2, 1));
end

function testTrialSeedsAreDistinctAndReproducible(testCase)
waveformSeeds = arrayfun(@(trialIndex) nrssb.experiment_seed( ...
    0, trialIndex, 0, 0, 3, 3), 1:3);
channelSeeds = zeros(3, 3, 3, "uint32");
for channelIndex = 1:3
    for snrIndex = 1:3
        for trialIndex = 1:3
            channelSeeds(channelIndex, snrIndex, trialIndex) = ...
                nrssb.experiment_seed(0, trialIndex, channelIndex, ...
                snrIndex, 3, 3);
        end
    end
end
allSeeds = [waveformSeeds(:); channelSeeds(:)];
verifyEqual(testCase, numel(unique(allSeeds)), numel(allSeeds));
verifyEqual(testCase, waveformSeeds, arrayfun(@(trialIndex) ...
    nrssb.experiment_seed(0, trialIndex, 0, 0, 3, 3), 1:3));
end

function testConfigurationValidationMergesDefaultsAndRejectsUnknownFields(testCase)
config = nrssb.experiment_validate_config(struct( ...
    "SNRdB", [-2 3], "TrialsPerSNR", 4, "ChannelModels", "AWGN"));
verifyEqual(testCase, config.SNRdB, [-2 3]);
verifyEqual(testCase, config.TrialsPerSNR, 4);
verifyEqual(testCase, config.ChannelModels, "AWGN");
verifyEqual(testCase, config.Estimators, ...
    ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"]);
verifyTrue(testCase, config.MakeDiagnosticPlots);
verifyEqual(testCase, config.FigureVisible, "on");
disabledConfig = nrssb.experiment_validate_config( ...
    struct("MakeDiagnosticPlots", 0));
verifyFalse(testCase, disabledConfig.MakeDiagnosticPlots);
verifyError(testCase, @() nrssb.experiment_validate_config( ...
    struct("Unrecognized", 1)), "nrssb:experiment:UnknownConfigField");
verifyError(testCase, @() nrssb.experiment_validate_config( ...
    struct("MakeDiagnosticPlots", [true false])), ...
    "nrssb:experiment:InvalidLogical");
end

function testRepresentativeSnapshotUsesFirstTrialAtHighestSNR(testCase)
config = nrssb.default_config();
config.ChannelModels = "AWGN";
config.Estimators = "LS + interpolation";
config.SNRdB = [0 40 -10];
config.TrialsPerSNR = 2;
config.SaveResults = false;
config.MakePlots = false;
config.MakeDiagnosticPlots = true;
config.FigureVisible = "off";

callerState = rng;
rngCleanup = onCleanup(@() rng(callerState));
rng(74291, "twister");
expectedState = rng;
figureCountBefore = numel(findall(groot, "Type", "figure"));
results = nrssb.run(config);
verifyEqual(testCase, rng, expectedState);
verifyEqual(testCase, numel(findall(groot, "Type", "figure")), ...
    figureCountBefore);

verifyEqual(testCase, results.Summary.Trials, 2 * ones(3, 1));
verifyEqual(testCase, ...
    results.Diagnostics.SearchSuccessCount + ...
    results.Diagnostics.SearchFailureCount, 2 * ones(1, 3));
verifySize(testCase, results.Diagnostics.WaveformSeeds, [2 1]);
verifySize(testCase, results.Diagnostics.ChannelSeeds, [1 3 2]);
verifyEqual(testCase, numel(results.Diagnostics.Examples), 1);

example = results.Diagnostics.Examples(1);
verifyEqual(testCase, example.Channel, "AWGN");
verifyEqual(testCase, example.SNRdB, 40);
verifyEqual(testCase, example.TrialIndex, 1);
verifyEqual(testCase, example.EstimatorNames, "LS + interpolation");
verifyEqual(testCase, example.FrequencyNoiseVariance, 1e-4, ...
    "AbsTol", 10 * eps(1e-4));
verifyEqual(testCase, numel(example.Decodes), 1);
verifyTrue(testCase, any(example.Decodes{1}.CRC == [0 1]));
verifyEqual(testCase, example.Observation.PSSTimeCorrelation.Status, ...
    "available");
pssTimeTrace = example.Observation.PSSTimeCorrelation;
verifyEqual(testCase, pssTimeTrace.CoordinateDefinition, ...
    "Zero-based input-waveform sample at the PSS OFDM-symbol CP start.");
verifyEqual(testCase, size(pssTimeTrace.Values, 2), 3);
verifyEqual(testCase, pssTimeTrace.SampleOffsets, ...
    (0:(numel(pssTimeTrace.SampleOffsets) - 1)).');
verifyEmpty(testCase, results.ArtifactPaths.DiagnosticsPNG);
verifyEmpty(testCase, results.ArtifactPaths.DiagnosticsFIG);
end

function testRepresentativeDecodeHandlesFailedSearchWithoutReplay(testCase)
config = nrssb.experiment_validate_config(struct( ...
    "Estimators", ["LS + interpolation", "LMMSE"]));
profile = nrssb.load_profile(config.Operator);
failedObservation = struct("Success", false);
[decodedCellArray, crcValues] = nrssb.experiment_decode_snapshot( ...
    failedObservation, config.Estimators, 1, profile, config);

verifyEmpty(testCase, crcValues);
verifyEqual(testCase, numel(decodedCellArray), numel(config.Estimators));
for estimatorIndex = 1:numel(decodedCellArray)
    decoded = decodedCellArray{estimatorIndex};
    verifyFalse(testCase, decoded.Success);
    verifyEqual(testCase, decoded.CRC, 1);
    verifyEmpty(testCase, decoded.ReceivedPBCH);
    verifyEmpty(testCase, decoded.EqualizedPBCH);
end
end

function testDiagnosticPlotsCanBeDisabledWhileSummaryPlotRemains(testCase)
config = nrssb.default_config();
config.ChannelModels = "AWGN";
config.Estimators = "LS + interpolation";
config.SNRdB = 40;
config.TrialsPerSNR = 1;
config.SaveResults = false;
config.MakePlots = true;
config.MakeDiagnosticPlots = false;
config.FigureVisible = "off";

figuresBefore = findall(groot, "Type", "figure");
figureNumbersBefore = figure_numbers(figuresBefore);
results = nrssb.run(config);
figureHandles = findall(groot, "Type", "figure");
newFigureMask = ~ismember(figure_numbers(figureHandles), figureNumbersBefore);
newFigures = figureHandles(newFigureMask);
figureCleanup = onCleanup(@() close_named_figures(newFigures));

verifyEqual(testCase, numel(newFigures), 1);
figureNames = string(get(figureHandles, "Name"));
verifyEqual(testCase, nnz(contains(figureNames, "NR SSB CRC PASS")), 1);
verifyEmpty(testCase, results.Diagnostics.Examples);
verifyEmpty(testCase, results.ArtifactPaths.DiagnosticsPNG);
verifyEmpty(testCase, results.ArtifactPaths.DiagnosticsFIG);
end

function testPlotUsesOneChannelPanelAndEstimatorLegendPerChannel(testCase)
config = nrssb.default_config();
config.ChannelModels = ["AWGN", "TDL-B", "CDL-B"];
config.Estimators = ["LS + interpolation", "LMMSE"];
config.SNRdB = [-5 0 5];
config.TrialsPerSNR = 2;
config.FigureVisible = "off";
results = struct("Config", config, "Summary", makePlotSummary(config));
figureHandle = nrssb.plot_results(results);
figureCleanup = onCleanup(@() close(figureHandle));

axesHandles = findall(figureHandle, "Type", "axes");
verifyEqual(testCase, numel(axesHandles), numel(config.ChannelModels));
expectedLineStyles = ["-"; "--"];
expectedMarkers = ["o"; "square"];
for axesIndex = 1:numel(axesHandles)
    axesHandle = axesHandles(axesIndex);
    verifyEqual(testCase, axesHandle.XLabel.String, 'SNR (dB)');
    verifyEqual(testCase, axesHandle.YLabel.String, ...
        'CRC PASS success rate (%)');
    verifyEqual(testCase, axesHandle.YLim, [0 100]);
    legendHandle = legend(axesHandle);
    verifyEqual(testCase, string(legendHandle.String), config.Estimators);
    lineHandles = findall(axesHandle, "Type", "line");
    verifyEqual(testCase, numel(lineHandles), numel(config.Estimators));
    displayNames = string(get(lineHandles, "DisplayName"));
    [~, displayOrder] = ismember(config.Estimators, displayNames);
    verifyTrue(testCase, all(displayOrder > 0));
    orderedLines = lineHandles(displayOrder);
    verifyEqual(testCase, string(get(orderedLines, "LineStyle")), ...
        expectedLineStyles);
    verifyEqual(testCase, string(get(orderedLines, "Marker")), ...
        expectedMarkers);
end
end

function testHighSnrAllEstimatorsPassForEachOperatorAndRunRestoresRng(testCase)
config = nrssb.default_config();
config.SNRdB = 40;
config.TrialsPerSNR = 1;
config.ChannelModels = "AWGN";
operatorNames = ["lgu", "skt", "kt"];
config.SaveResults = false;
config.MakePlots = false;

rng(1984, "twister");
expectedState = rng;
figureCountBefore = numel(findall(groot, "Type", "figure"));
for operatorIndex = 1:numel(operatorNames)
    config.Operator = operatorNames(operatorIndex);
    results = nrssb.run(config);
    actualState = rng;

    verifyEqual(testCase, actualState, expectedState);
    verifyEqual(testCase, results.Summary.Trials, ones(4, 1));
    verifyEqual(testCase, results.Summary.PassCount, ones(4, 1));
    verifyEqual(testCase, results.Summary.SuccessRatePercent, 100 * ones(4, 1));
    verifyEqual(testCase, ...
        results.Diagnostics.SearchSuccessCount + ...
        results.Diagnostics.SearchFailureCount, 1);
    verifyEqual(testCase, numel(results.Diagnostics.Examples), 1);
end
verifyEqual(testCase, numel(findall(groot, "Type", "figure")), ...
    figureCountBefore);
end

function close_named_figures(figureHandles)
for figureIndex = 1:numel(figureHandles)
    if isgraphics(figureHandles(figureIndex), "figure")
        close(figureHandles(figureIndex));
    end
end
end

function numbers = figure_numbers(figureHandles)
numbers = zeros(numel(figureHandles), 1);
for figureIndex = 1:numel(figureHandles)
    numbers(figureIndex) = figureHandles(figureIndex).Number;
end
end

function state = makeExperimentState(numChannels, numEstimators, numSnr)
state = struct( ...
    "Trials", zeros(numChannels, numEstimators, numSnr), ...
    "PassCount", zeros(numChannels, numEstimators, numSnr), ...
    "DecodeAttemptCount", zeros(numChannels, numEstimators, numSnr), ...
    "SearchSuccessCount", zeros(numChannels, numSnr), ...
    "SearchFailureCount", zeros(numChannels, numSnr));
end

function summary = makePlotSummary(config)
numRows = numel(config.ChannelModels) * ...
    numel(config.Estimators) * numel(config.SNRdB);
channelColumn = strings(numRows, 1);
estimatorColumn = strings(numRows, 1);
snrColumn = zeros(numRows, 1);
trialColumn = zeros(numRows, 1);
passColumn = zeros(numRows, 1);
rateColumn = zeros(numRows, 1);
rowIndex = 0;
for channelIndex = 1:numel(config.ChannelModels)
    for estimatorIndex = 1:numel(config.Estimators)
        for snrIndex = 1:numel(config.SNRdB)
            rowIndex = rowIndex + 1;
            channelColumn(rowIndex) = config.ChannelModels(channelIndex);
            estimatorColumn(rowIndex) = config.Estimators(estimatorIndex);
            snrColumn(rowIndex) = config.SNRdB(snrIndex);
            trialColumn(rowIndex) = config.TrialsPerSNR;
            passColumn(rowIndex) = mod(channelIndex + estimatorIndex + snrIndex, 3);
            rateColumn(rowIndex) = 100 * passColumn(rowIndex) / trialColumn(rowIndex);
        end
    end
end
summary = table(channelColumn, estimatorColumn, snrColumn, ...
    trialColumn, passColumn, rateColumn, ...
    'VariableNames', {'Channel', 'Estimator', 'SNRdB', 'Trials', ...
    'PassCount', 'SuccessRatePercent'});
end
