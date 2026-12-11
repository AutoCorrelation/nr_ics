function figures = plot_diagnostics(results)
%PLOT_DIAGNOSTICS Plot synchronization correlations and PBCH constellations.
%   FIGURES = PLOT_DIAGNOSTICS(RESULTS) creates one diagnostic figure for
%   every captured channel example in RESULTS.Diagnostics.Examples. The
%   function plots only supplied measurements and decoded symbols, and it
%   does not write files.

arguments
    results (1, 1) struct
end

figures = gobjects(0, 1);
if ~isfield(results, "Config") || ~isstruct(results.Config) || ...
        ~isscalar(results.Config) || ~isfield(results, "Diagnostics") || ...
        ~isstruct(results.Diagnostics) || ~isscalar(results.Diagnostics) || ...
        ~isfield(results.Diagnostics, "Examples")
    return;
end

examples = results.Diagnostics.Examples;
if ~isstruct(examples) || isempty(examples)
    return;
end

figureVisible = "on";
if isfield(results.Config, "FigureVisible")
    configuredVisibility = string(results.Config.FigureVisible);
    if isscalar(configuredVisibility) && ...
            any(configuredVisibility == ["on", "off"])
        figureVisible = configuredVisibility;
    end
end

figures = gobjects(numel(examples), 1);
for exampleIndex = 1:numel(examples)
    figures(exampleIndex) = diagnosticPlotExample( ...
        examples(exampleIndex), results.Config, figureVisible);
end
end

function figureHandle = diagnosticPlotExample(example, config, figureVisible)
observation = diagnosticPlotStructField(example, "Observation");
[estimatorNames, decodedValues] = diagnosticPlotDecodes(example);
numEstimatorPanels = max(1, numel(estimatorNames));
numRows = max(2, 1 + ceil(numEstimatorPanels / 4));

operatorName = diagnosticPlotTextField(config, "Operator", "unknown operator");
channelName = diagnosticPlotTextField(example, "Channel", "unknown channel");
snrText = diagnosticPlotNumberField(example, "SNRdB", "unavailable");
trialText = diagnosticPlotNumberField(example, "TrialIndex", "unavailable");
pciText = diagnosticPlotNumberField(observation, "PCI", "unavailable");
cfoText = diagnosticPlotNumberField(observation, "CFOHz", "unavailable");
searchText = diagnosticPlotSearchStatus(observation);
titleLine = sprintf("%s | %s | SNR %s dB | trial %s", ...
    operatorName, channelName, snrText, trialText);
figureHandle = figure( ...
    "Visible", char(figureVisible), ...
    "Color", "white", ...
    "Name", titleLine, ...
    "NumberTitle", "off", ...
    "Units", "pixels", ...
    "Position", [100, 100, 1600, 900]);
layout = tiledlayout(figureHandle, numRows, 4, ...
    "TileSpacing", "compact", "Padding", "compact");

pssAxes = nexttile(layout, 1);
pssAxes.Tag = "DiagnosticPSSCorrelation";
diagnosticPlotPSSTimeCorrelation(pssAxes, observation);

sssAxes = nexttile(layout, 2);
sssAxes.Tag = "DiagnosticSSSCorrelation";
diagnosticPlotCorrelation(sssAxes, observation, "SSS", ...
    "SSS normalized correlation", "NID1", 336, ...
    diagnosticPlotNumericField(observation, "NID1"));

dmrsAxes = nexttile(layout, 3);
dmrsAxes.Tag = "DiagnosticPBCHDMRSCorrelation";
[selectedSsbIndices, hasSelectedSsbIndex] = ...
    diagnosticPlotSelectedSsbIndices(estimatorNames, decodedValues);
diagnosticPlotCorrelation(dmrsAxes, observation, "PBCHDMRS", ...
    "PBCH DM-RS normalized correlation", "i_bar_SSB", 8, ...
    selectedSsbIndices, hasSelectedSsbIndex);

receivedAxes = nexttile(layout, 4);
receivedSymbols = diagnosticPlotReceivedSymbols(decodedValues);
selectedSsbText = diagnosticPlotSelectionTitle( ...
    selectedSsbIndices, hasSelectedSsbIndex);

equalizedSymbols = cell(1, numEstimatorPanels);
for estimatorIndex = 1:numel(estimatorNames)
    decoded = diagnosticPlotCellValue(decodedValues, estimatorIndex);
    if isstruct(decoded) && isscalar(decoded) && ...
            isfield(decoded, "EqualizedPBCH")
        equalizedSymbols{estimatorIndex} = ...
            diagnosticPlotSymbolVector(decoded.EqualizedPBCH);
    else
        equalizedSymbols{estimatorIndex} = [];
    end
end
sharedLimits = diagnosticPlotConstellationLimits( ...
    receivedSymbols, equalizedSymbols);

diagnosticPlotConstellation(receivedAxes, receivedSymbols, ...
    "DiagnosticReceivedSymbols", "Received PBCH", ...
    sprintf("PCI %s | CFO %s Hz | %s", pciText, cfoText, selectedSsbText), ...
    sharedLimits);
receivedAxes.Tag = "DiagnosticReceivedPBCH";

if isempty(estimatorNames)
    unavailableAxes = nexttile(layout, 5);
    diagnosticPlotUnavailable(unavailableAxes, ...
        "Equalized PBCH | estimator unavailable", ...
        "Unavailable: no estimator data was supplied.");
else
    for estimatorIndex = 1:numel(estimatorNames)
        axesHandle = nexttile(layout, 4 + estimatorIndex);
        decoded = diagnosticPlotCellValue(decodedValues, estimatorIndex);
        selectedIndex = diagnosticPlotDecodedIndex(decoded);
        crcText = diagnosticPlotCrcStatus(decoded);
        panelTitle = "Equalized PBCH | " + estimatorNames(estimatorIndex);
        panelDetail = sprintf("SSB index %s | %s", ...
            selectedIndex, crcText);
        diagnosticPlotConstellation(axesHandle, ...
            equalizedSymbols{estimatorIndex}, ...
            "DiagnosticEqualizedSymbols", panelTitle, panelDetail, ...
            sharedLimits);
        axesHandle.Tag = "DiagnosticEqualizedPBCH";
    end
end

sgtitle(figureHandle, ...
    [string(titleLine); "PCI " + pciText + " | CFO " + cfoText + ...
    " Hz | " + searchText], ...
    "Interpreter", "none", "FontSize", 11);
end

function diagnosticPlotCorrelation(axesHandle, observation, fieldName, ...
        panelName, hypothesisName, expectedCount, selectedHypotheses, ...
        hasSelectedHypotheses)
if nargin < 8
    hasSelectedHypotheses = ~isempty(selectedHypotheses) && ...
        isnumeric(selectedHypotheses) && all(isfinite(selectedHypotheses));
end
correlation = diagnosticPlotStructField(observation, "Correlations");
correlation = diagnosticPlotStructField(correlation, fieldName);
[hypotheses, values, isAvailable] = diagnosticPlotCorrelationData( ...
    correlation, expectedCount);
if ~isAvailable
    diagnosticPlotUnavailable(axesHandle, panelName, ...
        "Unavailable: measured correlation data is missing.");
    return;
end

hold(axesHandle, "on");
plot(axesHandle, hypotheses, values, "-o", ...
    "Color", [0.00, 0.35, 0.70], ...
    "LineWidth", 1.1, ...
    "MarkerSize", 3, ...
    "DisplayName", "Measured normalized correlation");
[maximumValue, maximumIndex] = max(values);
maximumHypothesis = hypotheses(maximumIndex);
scatter(axesHandle, maximumHypothesis, maximumValue, 64, ...
    "Marker", "x", ...
    "LineWidth", 1.8, ...
    "MarkerEdgeColor", [0.85, 0.10, 0.10], ...
    "Tag", "DiagnosticCorrelationMaximum", ...
    "DisplayName", "Numerical maximum");
text(axesHandle, maximumHypothesis, maximumValue, ...
    sprintf("  max %s=%g (%.4f)", ...
    char(hypothesisName), maximumHypothesis, maximumValue), ...
    "FontSize", 8, ...
    "Interpreter", "none", ...
    "VerticalAlignment", "bottom", ...
    "HorizontalAlignment", diagnosticPlotMaximumLabelAlignment( ...
    hypotheses, maximumHypothesis), ...
    "Tag", "DiagnosticCorrelationMaximumLabel");
hold(axesHandle, "off");

if hasSelectedHypotheses
    selectionText = diagnosticPlotCorrelationSelection( ...
        hypothesisName, maximumHypothesis, selectedHypotheses, fieldName);
else
    selectionText = "receiver selection unavailable";
end
title(axesHandle, [string(panelName); selectionText], ...
    "Interpreter", "none", "FontSize", 9);
xlabel(axesHandle, hypothesisName, "Interpreter", "none");
ylabel(axesHandle, "Normalized correlation");
ylim(axesHandle, [0, 1.05]);
grid(axesHandle, "on");
box(axesHandle, "on");
end

function diagnosticPlotPSSTimeCorrelation(axesHandle, observation)
trace = diagnosticPlotStructField(observation, "PSSTimeCorrelation");
[sampleOffsets, nid2Hypotheses, values, isAvailable] = ...
    diagnosticPlotPSSTimeCorrelationData(trace);
panelName = "PSS time-domain matched correlation";
if ~isAvailable
    diagnosticPlotUnavailable(axesHandle, panelName, ...
        "Unavailable: time-domain PSS trace is missing from this snapshot.");
    return;
end

colors = [0.00, 0.35, 0.70; 0.80, 0.25, 0.10; 0.15, 0.55, 0.25];
hold(axesHandle, "on");
for hypothesisIndex = 1:numel(nid2Hypotheses)
    plot(axesHandle, sampleOffsets, values(:, hypothesisIndex), "-", ...
        "Color", colors(hypothesisIndex, :), ...
        "LineWidth", 1.0, ...
        "DisplayName", "NID2=" + string(nid2Hypotheses(hypothesisIndex)), ...
        "Tag", "DiagnosticPSSTimeCorrelationTrace");
end
[maximumValue, maximumLinearIndex] = max(values(:));
[maximumOffsetIndex, maximumHypothesisIndex] = ...
    ind2sub(size(values), maximumLinearIndex);
maximumSampleOffset = sampleOffsets(maximumOffsetIndex);
maximumNID2 = nid2Hypotheses(maximumHypothesisIndex);
scatter(axesHandle, maximumSampleOffset, maximumValue, 64, ...
    "Marker", "x", ...
    "LineWidth", 1.8, ...
    "MarkerEdgeColor", [0.85, 0.10, 0.10], ...
    "Tag", "DiagnosticCorrelationMaximum", ...
    "DisplayName", "Global numerical maximum");
text(axesHandle, maximumSampleOffset, maximumValue, ...
    sprintf("  max sample=%g, NID2=%g (%.4f)", ...
    maximumSampleOffset, maximumNID2, maximumValue), ...
    "FontSize", 8, ...
    "Interpreter", "none", ...
    "VerticalAlignment", "bottom", ...
    "HorizontalAlignment", diagnosticPlotMaximumLabelAlignment( ...
    sampleOffsets, maximumSampleOffset), ...
    "Tag", "DiagnosticCorrelationMaximumLabel");
hold(axesHandle, "off");

receiverNID2 = diagnosticPlotNumericField(observation, "NID2");
if isscalar(receiverNID2) && isfinite(receiverNID2) && ...
        receiverNID2 == floor(receiverNID2) && receiverNID2 >= 0 && ...
        receiverNID2 <= 2
    if receiverNID2 == maximumNID2
        receiverText = "receiver NID2=" + string(receiverNID2) + " (matches)";
    else
        receiverText = "receiver NID2=" + string(receiverNID2) + " (differs)";
    end
else
    receiverText = "receiver NID2 unavailable";
end
title(axesHandle, [string(panelName); receiverText], ...
    "Interpreter", "none", "FontSize", 9);
xlabel(axesHandle, "PSS CP-start sample (0-based)", ...
    "Interpreter", "none");
tickSpacing = 5000;
lastTick = floor(sampleOffsets(end) / tickSpacing) * tickSpacing;
xticks(axesHandle, 0:tickSpacing:lastTick);
xtickformat(axesHandle, "%.0f");
axesHandle.XAxis.Exponent = 0;
ylabel(axesHandle, "Normalized matched correlation");
ylim(axesHandle, [0, 1.05]);
grid(axesHandle, "on");
box(axesHandle, "on");
legend(axesHandle, "show", "Location", "best", "Interpreter", "none");
end

function [sampleOffsets, nid2Hypotheses, values, isAvailable] = ...
        diagnosticPlotPSSTimeCorrelationData(trace)
sampleOffsets = [];
nid2Hypotheses = [];
values = [];
isAvailable = false;
if ~isstruct(trace) || ~isscalar(trace) || ~isfield(trace, "Status")
    return;
end
traceStatus = string(trace.Status);
if ~isscalar(traceStatus) || traceStatus ~= "available" || ...
        ~isfield(trace, "SampleOffsets") || ...
        ~isfield(trace, "NID2Hypotheses") || ~isfield(trace, "Values")
    return;
end

sampleOffsets = trace.SampleOffsets;
nid2Hypotheses = trace.NID2Hypotheses;
values = trace.Values;
if ~(isnumeric(sampleOffsets) && isvector(sampleOffsets) && ...
        isreal(sampleOffsets) && ~isempty(sampleOffsets) && ...
        all(isfinite(sampleOffsets(:))) && ...
        all(sampleOffsets(:) == floor(sampleOffsets(:))) && ...
        all(sampleOffsets(:) >= 0) && isnumeric(nid2Hypotheses) && ...
        isvector(nid2Hypotheses) && isreal(nid2Hypotheses) && ...
        isequal(double(nid2Hypotheses(:).'), 0:2) && ...
        isnumeric(values) && isreal(values) && ...
        isequal(size(values), [numel(sampleOffsets), 3]) && ...
        all(isfinite(values(:))) && ...
        all(values(:) >= -1e-8 & values(:) <= 1 + 1e-8))
    sampleOffsets = [];
    nid2Hypotheses = [];
    values = [];
    return;
end
sampleOffsets = sampleOffsets(:).';
nid2Hypotheses = nid2Hypotheses(:).';
if any(diff(sampleOffsets) ~= 1)
    sampleOffsets = [];
    nid2Hypotheses = [];
    values = [];
    return;
end
values = min(max(double(values), 0), 1);
isAvailable = true;
end

function [hypotheses, values, isAvailable] = diagnosticPlotCorrelationData( ...
        correlation, expectedCount)
hypotheses = [];
values = [];
isAvailable = false;
if ~isstruct(correlation) || ~isscalar(correlation) || ...
        ~isfield(correlation, "Hypotheses") || ...
        ~isfield(correlation, "Values")
    return;
end

hypotheses = correlation.Hypotheses;
values = correlation.Values;
if ~(isnumeric(hypotheses) && isvector(hypotheses) && ...
        isreal(hypotheses) && numel(hypotheses) == expectedCount && ...
        all(isfinite(hypotheses(:))) && isnumeric(values) && ...
        isvector(values) && isreal(values) && ...
        numel(values) == expectedCount && all(isfinite(values(:))))
    hypotheses = [];
    values = [];
    return;
end

expectedHypotheses = 0:(expectedCount - 1);
if ~isequal(double(hypotheses(:).'), expectedHypotheses) || ...
        any(values(:) < -1e-8 | values(:) > 1 + 1e-8)
    hypotheses = [];
    values = [];
    return;
end

hypotheses = hypotheses(:).';
values = values(:).';
isAvailable = true;
end

function selectionText = diagnosticPlotCorrelationSelection( ...
        hypothesisName, maximumHypothesis, selectedHypotheses, fieldName)
if fieldName == "PBCHDMRS"
    uniqueSelections = unique(selectedHypotheses(:).');
    if isscalar(uniqueSelections)
        selectionText = "decoder SSB index=" + ...
            string(uniqueSelections(1));
        if uniqueSelections(1) == maximumHypothesis
            selectionText = selectionText + " (matches)";
        else
            selectionText = selectionText + " (differs)";
        end
    elseif isempty(uniqueSelections)
        selectionText = "decoder selection unavailable";
    else
        selectionText = "decoder SSB choices vary by estimator";
    end
    return;
end

if numel(selectedHypotheses) ~= 1
    selectionText = "receiver selected hypotheses vary";
elseif selectedHypotheses(1) == maximumHypothesis
    selectionText = "receiver " + hypothesisName + "=" + ...
        string(selectedHypotheses(1)) + " (matches)";
else
    selectionText = "receiver " + hypothesisName + "=" + ...
        string(selectedHypotheses(1)) + " (differs)";
end
end

function [selectedIndices, hasSelection] = ...
        diagnosticPlotSelectedSsbIndices(estimatorNames, decodedValues)
selectedIndices = [];
for estimatorIndex = 1:max(numel(estimatorNames), numel(decodedValues))
    decoded = diagnosticPlotCellValue(decodedValues, estimatorIndex);
    selectedIndex = diagnosticPlotNumericField(decoded, "SSBIndex");
    if isscalar(selectedIndex) && isfinite(selectedIndex) && ...
            selectedIndex == floor(selectedIndex) && ...
            selectedIndex >= 0 && selectedIndex <= 7
        selectedIndices(end + 1) = selectedIndex; %#ok<AGROW>
    end
end
hasSelection = ~isempty(selectedIndices);
end

function selectionText = diagnosticPlotSelectionTitle(selectedIndices, hasSelection)
if ~hasSelection
    selectionText = "decoder SSB index unavailable";
else
    uniqueSelections = unique(selectedIndices);
    if isscalar(uniqueSelections)
        selectionText = "decoder SSB index " + string(uniqueSelections(1));
    else
        selectionText = "decoder SSB indices vary by estimator";
    end
end
end

function alignment = diagnosticPlotMaximumLabelAlignment(hypotheses, maximumHypothesis)
if maximumHypothesis > mean([min(hypotheses), max(hypotheses)])
    alignment = "right";
else
    alignment = "left";
end
end

function [estimatorNames, decodedValues] = diagnosticPlotDecodes(example)
estimatorNames = strings(0, 1);
decodedValues = {};
if isfield(example, "EstimatorNames")
    suppliedNames = string(example.EstimatorNames);
    if isvector(suppliedNames)
        estimatorNames = suppliedNames(:);
    end
end
if isfield(example, "Decodes") && iscell(example.Decodes)
    decodedValues = example.Decodes;
    decodedValues = reshape(decodedValues, 1, []);
end

numEstimators = max(numel(estimatorNames), numel(decodedValues));
if numel(estimatorNames) < numEstimators
    estimatorNames(numEstimators, 1) = "";
end
for estimatorIndex = 1:numEstimators
    if strlength(estimatorNames(estimatorIndex)) == 0
        estimatorNames(estimatorIndex) = ...
            "Estimator " + string(estimatorIndex) + " (name unavailable)";
    end
end
end

function receivedSymbols = diagnosticPlotReceivedSymbols(decodedValues)
receivedSymbols = [];
for decodedIndex = 1:numel(decodedValues)
    decoded = diagnosticPlotCellValue(decodedValues, decodedIndex);
    if isstruct(decoded) && isscalar(decoded) && ...
            isfield(decoded, "ReceivedPBCH")
        receivedSymbols = diagnosticPlotSymbolVector(decoded.ReceivedPBCH);
        if ~isempty(receivedSymbols)
            return;
        end
    end
end
end

function symbolVector = diagnosticPlotSymbolVector(value)
symbolVector = [];
if isnumeric(value) && isvector(value) && ~isempty(value) && ...
        all(isfinite(value(:)))
    symbolVector = value(:);
end
end

function sharedLimits = diagnosticPlotConstellationLimits( ...
        receivedSymbols, equalizedSymbols)
realImaginaryValues = [];
if ~isempty(receivedSymbols)
    realImaginaryValues = [real(receivedSymbols(:)); imag(receivedSymbols(:))];
end
for symbolIndex = 1:numel(equalizedSymbols)
    symbols = equalizedSymbols{symbolIndex};
    if ~isempty(symbols)
        realImaginaryValues = [realImaginaryValues; ...
            real(symbols(:)); imag(symbols(:))]; %#ok<AGROW>
    end
end

extent = max(abs(realImaginaryValues), [], "all");
if isempty(extent) || ~isfinite(extent) || extent == 0
    extent = 1;
else
    extent = 1.05 * extent;
end
sharedLimits = [-extent, extent];
end

function diagnosticPlotConstellation(axesHandle, symbols, symbolTag, ...
        panelName, detailText, sharedLimits)
if nargin < 6
    sharedLimits = [-1, 1];
end
if isempty(symbols)
    diagnosticPlotUnavailable(axesHandle, panelName, ...
        "Unavailable: PBCH symbol data is missing.", detailText);
    return;
end

scatter(axesHandle, real(symbols), imag(symbols), 16, ...
    "Marker", "o", ...
    "MarkerEdgeColor", [0.00, 0.35, 0.70], ...
    "MarkerFaceColor", "none", ...
    "Tag", symbolTag, ...
    "DisplayName", panelName);
xlabel(axesHandle, "In-phase (I)");
ylabel(axesHandle, "Quadrature (Q)");
xlim(axesHandle, sharedLimits);
ylim(axesHandle, sharedLimits);
axis(axesHandle, "equal");
grid(axesHandle, "on");
box(axesHandle, "on");
title(axesHandle, [string(panelName); string(detailText)], ...
    "Interpreter", "none", "FontSize", 9);
end

function diagnosticPlotUnavailable(axesHandle, panelName, messageText, detailText)
if nargin < 4
    detailText = "";
end
axis(axesHandle, "off");
if strlength(string(detailText)) > 0
    title(axesHandle, [string(panelName); string(detailText)], ...
        "Interpreter", "none", "FontSize", 9);
else
    title(axesHandle, string(panelName), ...
        "Interpreter", "none", "FontSize", 9);
end
text(axesHandle, 0.5, 0.5, messageText, ...
    "Units", "normalized", ...
    "HorizontalAlignment", "center", ...
    "VerticalAlignment", "middle", ...
    "FontWeight", "bold", ...
    "Interpreter", "none", ...
    "Tag", "DiagnosticUnavailableMessage");
end

function selectedIndex = diagnosticPlotDecodedIndex(decoded)
selectedIndex = "unavailable";
candidate = diagnosticPlotNumericField(decoded, "SSBIndex");
if isscalar(candidate) && isfinite(candidate) && ...
        candidate == floor(candidate) && candidate >= 0 && candidate <= 7
    selectedIndex = string(candidate);
end
end

function crcText = diagnosticPlotCrcStatus(decoded)
crcText = "CRC unavailable";
crcValue = diagnosticPlotNumericField(decoded, "CRC");
if isscalar(crcValue) && isfinite(crcValue)
    if crcValue == 0
        crcText = "CRC PASS";
    else
        crcText = "CRC FAIL";
    end
end
end

function statusText = diagnosticPlotSearchStatus(observation)
statusText = "search status unavailable";
if isstruct(observation) && isscalar(observation) && ...
        isfield(observation, "Success") && ...
        islogical(observation.Success) && isscalar(observation.Success)
    if observation.Success
        statusText = "search succeeded";
    else
        statusText = "search failed";
    end
end
end

function value = diagnosticPlotNumericField(inputStruct, fieldName)
value = [];
if isstruct(inputStruct) && isscalar(inputStruct) && ...
        isfield(inputStruct, fieldName)
    candidate = inputStruct.(fieldName);
    if isnumeric(candidate) && isreal(candidate) && ...
            isscalar(candidate) && isfinite(candidate)
        value = double(candidate);
    end
end
end

function textValue = diagnosticPlotTextField(inputStruct, fieldName, fallback)
textValue = fallback;
if ~isstruct(inputStruct) || ~isscalar(inputStruct) || ...
        ~isfield(inputStruct, fieldName)
    return;
end
candidate = string(inputStruct.(fieldName));
if isscalar(candidate) && ~ismissing(candidate) && strlength(candidate) > 0
    textValue = char(candidate);
end
end

function numberText = diagnosticPlotNumberField(inputStruct, fieldName, fallback)
numberText = fallback;
value = diagnosticPlotNumericField(inputStruct, fieldName);
if isscalar(value)
    numberText = char(compose("%.4g", value));
end
end

function outputStruct = diagnosticPlotStructField(inputStruct, fieldName)
outputStruct = struct();
if isstruct(inputStruct) && isscalar(inputStruct) && ...
        isfield(inputStruct, fieldName)
    candidate = inputStruct.(fieldName);
    if isstruct(candidate) && isscalar(candidate)
        outputStruct = candidate;
    end
end
end

function value = diagnosticPlotCellValue(values, index)
value = [];
if iscell(values) && index <= numel(values)
    value = values{index};
end
end
