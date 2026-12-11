function tests = test_diagnostic_plots
tests = functiontests(localfunctions);
end

function testFiguresMarkTrueMaximaAndPreserveAllSymbolValues(testCase)
[results, fixture] = makeDiagnosticResults();
figures = nrssb.plot_diagnostics(results);
figureCleanup = onCleanup(@() closeFigures(figures));

verifySize(testCase, figures, [1, 1]);
verifyEqual(testCase, string(figures.Visible), "off");
verifyEqual(testCase, figures.Position(3:4), [1600, 900]);
verifyTrue(testCase, contains(figures.Name, "operator-A"));
verifyTrue(testCase, contains(figures.Name, "AWGN"));
verifyTrue(testCase, contains(figures.Name, "SNR 10 dB"));
verifyTrue(testCase, contains(figures.Name, "trial 2"));

pssAxes = findall(figures, "Tag", "DiagnosticPSSCorrelation");
sssAxes = findall(figures, "Tag", "DiagnosticSSSCorrelation");
dmrsAxes = findall(figures, "Tag", "DiagnosticPBCHDMRSCorrelation");
verifyEqual(testCase, numel(pssAxes), 1);
verifyEqual(testCase, numel(sssAxes), 1);
verifyEqual(testCase, numel(dmrsAxes), 1);
verifyCorrelationMaximum(testCase, pssAxes, 2, 0.95);
verifyCorrelationMaximum(testCase, sssAxes, 117, 0.8);
verifyCorrelationMaximum(testCase, dmrsAxes, 2, 0.9);
verifyEqual(testCase, string(pssAxes.XLabel.String), ...
    "PSS CP-start sample (0-based)");
verifyEqual(testCase, string(pssAxes.YLabel.String), ...
    "Normalized matched correlation");
pssTraces = findall(pssAxes, "Tag", "DiagnosticPSSTimeCorrelationTrace");
verifyEqual(testCase, numel(pssTraces), 3);
for hypothesisIndex = 1:3
    nid2Hypothesis = fixture.PSSTimeCorrelation.NID2Hypotheses( ...
        hypothesisIndex);
    trace = pssTraces(find(string(get(pssTraces, "DisplayName")) == ...
        "NID2=" + string(nid2Hypothesis), 1));
    verifyNotEmpty(testCase, trace);
    verifyEqual(testCase, trace.XData, ...
        fixture.PSSTimeCorrelation.SampleOffsets(:).');
    verifyEqual(testCase, trace.YData, ...
        fixture.PSSTimeCorrelation.Values(:, hypothesisIndex).');
end
[expectedMaximum, maximumLinearIndex] = ...
    max(fixture.PSSTimeCorrelation.Values(:));
[maximumOffsetIndex, maximumNID2Index] = ind2sub( ...
    size(fixture.PSSTimeCorrelation.Values), maximumLinearIndex);
maximumMarker = findall(pssAxes, ...
    "Tag", "DiagnosticCorrelationMaximum");
verifyEqual(testCase, maximumMarker.XData, ...
    fixture.PSSTimeCorrelation.SampleOffsets(maximumOffsetIndex));
verifyEqual(testCase, maximumMarker.YData, expectedMaximum);
pssMaximumLabel = findall(pssAxes, ...
    "Tag", "DiagnosticCorrelationMaximumLabel");
verifyTrue(testCase, contains(pssMaximumLabel.String, ...
    "NID2=" + string(fixture.PSSTimeCorrelation.NID2Hypotheses( ...
    maximumNID2Index))));
verifyTrue(testCase, contains(strjoin(string(pssAxes.Title.String), " "), ...
    "receiver NID2=1 (differs)"));
verifyTrue(testCase, contains(strjoin(string(sssAxes.Title.String), " "), ...
    "receiver NID1=28 (differs)"));
verifyTrue(testCase, contains(strjoin(string(dmrsAxes.Title.String), " "), ...
    "decoder SSB index=4 (differs)"));

receivedAxes = findall(figures, "Tag", "DiagnosticReceivedPBCH");
receivedScatter = findall(receivedAxes, ...
    "Tag", "DiagnosticReceivedSymbols");
verifyEqual(testCase, numel(receivedScatter), 1);
verifyEqual(testCase, receivedScatter.XData, ...
    real(fixture.ReceivedPBCH(:)).');
verifyEqual(testCase, receivedScatter.YData, ...
    imag(fixture.ReceivedPBCH(:)).');
verifyEqual(testCase, string(receivedAxes.XLabel.String), "In-phase (I)");
verifyEqual(testCase, string(receivedAxes.YLabel.String), "Quadrature (Q)");
verifyEqual(testCase, string(receivedAxes.XGrid), "on");
verifyEqual(testCase, string(receivedAxes.YGrid), "on");
verifyEqual(testCase, receivedAxes.DataAspectRatio, [1, 1, 1]);
verifyTrue(testCase, contains(strjoin(string(receivedAxes.Title.String), " "), ...
    "PCI 511 | CFO 1250 Hz"));

equalizedAxes = findall(figures, "Tag", "DiagnosticEqualizedPBCH");
verifyEqual(testCase, numel(equalizedAxes), 4);
for estimatorIndex = 1:numel(equalizedAxes)
    estimatorName = fixture.EstimatorNames(estimatorIndex);
    axesHandle = findAxisWithTitle(equalizedAxes, estimatorName);
    verifyNotEmpty(testCase, axesHandle);
    pointHandle = findall(axesHandle, "Tag", "DiagnosticEqualizedSymbols");
    verifyEqual(testCase, numel(pointHandle), 1);
    verifyEqual(testCase, pointHandle.XData, ...
        real(fixture.EqualizedPBCH{estimatorIndex}(:)).');
    verifyEqual(testCase, pointHandle.YData, ...
        imag(fixture.EqualizedPBCH{estimatorIndex}(:)).');
    panelTitle = strjoin(string(axesHandle.Title.String), " ");
    verifyTrue(testCase, contains(panelTitle, estimatorName));
    verifyTrue(testCase, contains(panelTitle, ...
        "SSB index 4 | CRC " + crcLabel(fixture.CRC(estimatorIndex))));
end
end

function testEstimatorSubsetUsesOnlyRequestedEqualizedPanels(testCase)
[results, fixture] = makeDiagnosticResults();
results.Diagnostics.Examples.EstimatorNames = fixture.EstimatorNames([2, 4]);
results.Diagnostics.Examples.Decodes = fixture.Decodes([2, 4]);
figures = nrssb.plot_diagnostics(results);
figureCleanup = onCleanup(@() closeFigures(figures));

equalizedAxes = findall(figures, "Tag", "DiagnosticEqualizedPBCH");
verifyEqual(testCase, numel(equalizedAxes), 2);
panelTitles = strings(numel(equalizedAxes), 1);
for axesIndex = 1:numel(equalizedAxes)
    panelTitles(axesIndex) = strjoin( ...
        string(equalizedAxes(axesIndex).Title.String), " ");
end
for estimatorName = fixture.EstimatorNames([2, 4])
    verifyTrue(testCase, any(contains(panelTitles, estimatorName)));
end
end

function testMeasuredAllZeroCorrelationMarksItsFirstMaximum(testCase)
[results, ~] = makeDiagnosticResults();
results.Diagnostics.Examples.Observation.PSSTimeCorrelation.Values = ...
    zeros(5, 3);
figures = nrssb.plot_diagnostics(results);
figureCleanup = onCleanup(@() closeFigures(figures));

pssAxes = findall(figures, "Tag", "DiagnosticPSSCorrelation");
verifyCorrelationMaximum(testCase, pssAxes, 0, 0);
maximumLabel = findall(pssAxes, "Tag", ...
    "DiagnosticCorrelationMaximumLabel");
verifyTrue(testCase, contains(maximumLabel.String, "NID2=0"));
end

function testLegacyPssIdentityScoresAreUnavailableOnSampleAxis(testCase)
[results, ~] = makeDiagnosticResults();
results.Diagnostics.Examples.Observation = rmfield( ...
    results.Diagnostics.Examples.Observation, "PSSTimeCorrelation");
figures = nrssb.plot_diagnostics(results);
figureCleanup = onCleanup(@() closeFigures(figures));

pssAxes = findall(figures, "Tag", "DiagnosticPSSCorrelation");
verifyEqual(testCase, numel(findall(pssAxes, ...
    "Tag", "DiagnosticUnavailableMessage")), 1);
verifyTrue(testCase, contains(strjoin(string(pssAxes.Title.String), " "), ...
    "PSS time-domain matched correlation"));
verifyEmpty(testCase, findall(pssAxes, ...
    "Tag", "DiagnosticPSSTimeCorrelationTrace"));
verifyEmpty(testCase, findall(pssAxes, ...
    "Tag", "DiagnosticCorrelationMaximum"));
end

function testMissingStagesAreLabeledUnavailable(testCase)
[results, fixture] = makeDiagnosticResults();
observation = struct( ...
    "Success", false, ...
    "PCI", -1, ...
    "CFOHz", NaN, ...
    "Correlations", struct( ...
    "PSS", struct("Hypotheses", [], "Values", []), ...
    "SSS", struct("Hypotheses", [], "Values", []), ...
    "PBCHDMRS", struct("Hypotheses", [], "Values", [])));
failedDecode = struct( ...
    "SSBIndex", -1, ...
    "CRC", 1, ...
    "ReceivedPBCH", complex(zeros(0, 1)), ...
    "EqualizedPBCH", complex(zeros(0, 1)));
example = struct( ...
    "Channel", "AWGN", ...
    "SNRdB", 10, ...
    "TrialIndex", 1, ...
    "Observation", observation, ...
    "EstimatorNames", fixture.EstimatorNames(1:2), ...
    "Decodes", {{failedDecode, failedDecode}}, ...
    "FrequencyNoiseVariance", 0.1);
results.Diagnostics.Examples = example;
figures = nrssb.plot_diagnostics(results);
figureCleanup = onCleanup(@() closeFigures(figures));

verifySize(testCase, figures, [1, 1]);
for tag = ["DiagnosticPSSCorrelation", "DiagnosticSSSCorrelation", ...
        "DiagnosticPBCHDMRSCorrelation", "DiagnosticReceivedPBCH"]
    axesHandle = findall(figures, "Tag", tag);
    verifyEqual(testCase, numel(axesHandle), 1);
    verifyEqual(testCase, ...
        numel(findall(axesHandle, "Tag", "DiagnosticUnavailableMessage")), 1);
end
equalizedAxes = findall(figures, "Tag", "DiagnosticEqualizedPBCH");
verifyEqual(testCase, numel(equalizedAxes), 2);
for axesIndex = 1:numel(equalizedAxes)
    verifyEqual(testCase, ...
        numel(findall(equalizedAxes(axesIndex), ...
        "Tag", "DiagnosticUnavailableMessage")), 1);
end
verifyEmpty(testCase, findall(figures, ...
    "Tag", "DiagnosticCorrelationMaximum"));
verifyEqual(testCase, string(figures.Visible), "off");
end

function testMissingSingleCorrelationDoesNotBecomeZeroTrace(testCase)
[results, ~] = makeDiagnosticResults();
results.Diagnostics.Examples.Observation.Correlations.SSS.Values = [];
figures = nrssb.plot_diagnostics(results);
figureCleanup = onCleanup(@() closeFigures(figures));

sssAxes = findall(figures, "Tag", "DiagnosticSSSCorrelation");
verifyEqual(testCase, numel(findall(sssAxes, ...
    "Tag", "DiagnosticUnavailableMessage")), 1);
verifyEmpty(testCase, findall(sssAxes, ...
    "Tag", "DiagnosticCorrelationMaximum"));
end

function testConfiguredVisibleOnIsRespected(testCase)
[results, ~] = makeDiagnosticResults();
results.Config.FigureVisible = "on";
figures = nrssb.plot_diagnostics(results);
figureCleanup = onCleanup(@() closeFigures(figures));
verifyEqual(testCase, string(figures.Visible), "on");
end

function testNoExamplesReturnsNoFigures(testCase)
results = struct( ...
    "Config", struct("Operator", "test", "FigureVisible", "off"), ...
    "Diagnostics", struct("Examples", struct.empty));
verifyEmpty(testCase, nrssb.plot_diagnostics(results));
end

function testReturnsOneFigurePerExampleInColumnOrder(testCase)
[results, ~] = makeDiagnosticResults();
secondExample = results.Diagnostics.Examples;
secondExample.Channel = "TDL-B";
secondExample.TrialIndex = 3;
results.Diagnostics.Examples = ...
    [results.Diagnostics.Examples, secondExample];
figures = nrssb.plot_diagnostics(results);
figureCleanup = onCleanup(@() closeFigures(figures));

verifySize(testCase, figures, [2, 1]);
verifyTrue(testCase, contains(figures(1).Name, "AWGN"));
verifyTrue(testCase, contains(figures(2).Name, "TDL-B"));
verifyTrue(testCase, contains(figures(2).Name, "trial 3"));
end

function verifyCorrelationMaximum(testCase, axesHandle, expectedX, expectedY)
markers = findall(axesHandle, "Tag", "DiagnosticCorrelationMaximum");
verifyEqual(testCase, numel(markers), 1);
verifyEqual(testCase, markers.XData, expectedX);
verifyEqual(testCase, markers.YData, expectedY);
verifyEqual(testCase, string(markers.Marker), "x");
labels = findall(axesHandle, "Tag", "DiagnosticCorrelationMaximumLabel");
verifyEqual(testCase, numel(labels), 1);
verifyTrue(testCase, contains(labels.String, "max "));
verifyTrue(testCase, contains(labels.String, "=" + string(expectedX)));
verifyTrue(testCase, contains(labels.String, ...
    "(" + compose("%.4f", expectedY) + ")"));
end

function axesHandle = findAxisWithTitle(axesHandles, estimatorName)
axesHandle = gobjects(0);
for axesIndex = 1:numel(axesHandles)
    titleText = strjoin(string(axesHandles(axesIndex).Title.String), " ");
    if contains(titleText, estimatorName)
        axesHandle = axesHandles(axesIndex);
        return;
    end
end
end

function [results, fixture] = makeDiagnosticResults()
estimatorNames = ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"];
receivedSymbols = complex((1:432).', (432:-1:1).');
equalizedSymbols = cell(1, numel(estimatorNames));
crcValues = [0, 1, 0, 1];
decodedValues = cell(1, numel(estimatorNames));
for estimatorIndex = 1:numel(estimatorNames)
    equalizedSymbols{estimatorIndex} = receivedSymbols + ...
        estimatorIndex + 1i * estimatorIndex;
    decodedValues{estimatorIndex} = struct( ...
        "SSBIndex", 4, ...
        "CRC", crcValues(estimatorIndex), ...
        "Success", crcValues(estimatorIndex) == 0, ...
        "ReceivedPBCH", receivedSymbols, ...
        "EqualizedPBCH", equalizedSymbols{estimatorIndex});
end

sssValues = zeros(1, 336);
sssValues(118) = 0.8;
correlations = struct( ...
    "PSS", struct("Hypotheses", 0:2, "Values", [0.2, 0.3, 0.9]), ...
    "SSS", struct("Hypotheses", 0:335, "Values", sssValues), ...
    "PBCHDMRS", struct("Hypotheses", 0:7, ...
    "Values", [0.1, 0.6, 0.9, 0.2, 0.1, 0.3, 0.4, 0.5]));
pssTimeValues = [ ...
    0.10, 0.30, 0.20; ...
    0.50, 0.40, 0.60; ...
    0.40, 0.70, 0.95; ...
    0.20, 0.80, 0.10; ...
    0.10, 0.20, 0.30];
pssTimeCorrelation = struct( ...
    "SampleOffsets", (0:4).', ...
    "NID2Hypotheses", 0:2, ...
    "Values", pssTimeValues, ...
    "ReferenceLengthSamples", 1096, ...
    "CoordinateDefinition", ...
        "Zero-based input-waveform sample at the PSS OFDM-symbol CP start.", ...
    "Status", "available", ...
    "Reason", "");
observation = struct( ...
    "Success", true, ...
    "PCI", 511, ...
    "CFOHz", 1250, ...
    "NID2", 1, ...
    "NID1", 28, ...
    "PSSTimeCorrelation", pssTimeCorrelation, ...
    "Correlations", correlations);
example = struct( ...
    "Channel", "AWGN", ...
    "SNRdB", 10, ...
    "TrialIndex", 2, ...
    "Observation", observation, ...
    "EstimatorNames", estimatorNames, ...
    "Decodes", {decodedValues}, ...
    "FrequencyNoiseVariance", 0.01);
config = struct("Operator", "operator-A", "FigureVisible", "off");
results = struct("Config", config, ...
    "Diagnostics", struct("Examples", example));
fixture = struct( ...
    "PSSTimeCorrelation", pssTimeCorrelation, ...
    "ReceivedPBCH", receivedSymbols, ...
    "EqualizedPBCH", {equalizedSymbols}, ...
    "CRC", crcValues, ...
    "Decodes", {decodedValues}, ...
    "EstimatorNames", estimatorNames);
end

function textValue = crcLabel(crcValue)
if crcValue == 0
    textValue = "PASS";
else
    textValue = "FAIL";
end
end

function closeFigures(figures)
validFigures = figures(isgraphics(figures, "figure"));
if ~isempty(validFigures)
    close(validFigures);
end
end
