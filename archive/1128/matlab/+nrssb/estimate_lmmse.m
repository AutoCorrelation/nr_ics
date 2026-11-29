function [channelEstimate, diagnostics] = estimate_lmmse(pilotData, ...
        frequencyNoiseVariance, config)
%ESTIMATE_LMMSE PBCH DM-RS LMMSE interpolation with an assumed channel model.
%   Frequency correlation uses a unit-power exponential PDP recentered at
%   zero mean delay. DM-RS-only frequency and time phase estimates remove
%   receiver timing ramps and common symbol rotations before prediction.

delaySpread = config_value(config, 'DelaySpread', 100e-9);
maximumDopplerShift = config_value(config, 'MaximumDopplerShift', 5);
subcarrierSpacingHz = config_scs_hz(config);
nfft = config_value(config, 'Nfft', 1024);
sampleRate = config_value(config, 'SampleRate', 30.72e6);
validateattributes(delaySpread, {'numeric'}, ...
    {'scalar','real','finite','nonnegative'}, mfilename, 'config.DelaySpread');
validateattributes(maximumDopplerShift, {'numeric'}, ...
    {'scalar','real','finite','nonnegative'}, mfilename, ...
    'config.MaximumDopplerShift');
validateattributes(nfft, {'numeric'}, ...
    {'scalar','real','finite','integer','positive'}, mfilename, 'config.Nfft');
validateattributes(sampleRate, {'numeric'}, ...
    {'scalar','real','finite','positive'}, mfilename, 'config.SampleRate');

[maximumTimingSamples, symbolPeriod] = timing_limits( ...
    subcarrierSpacingHz, nfft, sampleRate);
[frequencyPhaseSlope, frequencySlopeCoherence] = estimate_frequency_slope( ...
    pilotData, delaySpread, subcarrierSpacingHz, nfft, maximumTimingSamples);
[pilotPhaseAtPilots, targetPhase, temporalPhaseCoherence] = estimate_symbol_phase( ...
    pilotData);

frequencyCenter = 120.5;
pilotFrequency = pilotData.Subcarriers;
pilotTime = pilotData.Symbols;
pilotPhaseRamp = frequencyPhaseSlope .* (pilotFrequency - frequencyCenter);
pilotRotation = exp(-1i .* (pilotPhaseRamp + pilotPhaseAtPilots));
alignedPilotLS = pilotData.LS .* pilotRotation;

pilotCovariance = assumed_covariance(pilotFrequency, pilotTime, ...
    pilotFrequency, pilotTime, delaySpread, maximumDopplerShift, ...
    subcarrierSpacingHz, symbolPeriod);
pilotNoiseVariance = frequencyNoiseVariance ./ abs(pilotData.Reference).^2;
regularization = 1e-9 * max(real(trace(pilotCovariance)) / ...
    size(pilotCovariance,1), 1);
regularizedCovariance = pilotCovariance + ...
    diag(pilotNoiseVariance + regularization);
weights = regularizedCovariance \ alignedPilotLS;

channelEstimate = complex(zeros(240, 4));
targetFrequency = (1:240).';
targetFrequencyRamp = frequencyPhaseSlope .* (targetFrequency - frequencyCenter);
for symbol = 1:4
    targetTime = repmat(symbol, 240, 1);
    targetCovariance = assumed_covariance(targetFrequency, targetTime, ...
        pilotFrequency, pilotTime, delaySpread, maximumDopplerShift, ...
        subcarrierSpacingHz, symbolPeriod);
    alignedEstimate = targetCovariance * weights;
    channelEstimate(:,symbol) = alignedEstimate .* ...
        exp(1i .* (targetFrequencyRamp + targetPhase(symbol)));
end

diagnostics = struct( ...
    'FrequencyPhaseSlopeRadPerSubcarrier', frequencyPhaseSlope, ...
    'EquivalentTimingOffsetSamples', frequencyPhaseSlope * nfft / (2*pi), ...
    'FrequencySlopeCoherence', frequencySlopeCoherence, ...
    'TemporalPhaseRadBySymbol', targetPhase, ...
    'TemporalPhaseCoherence', temporalPhaseCoherence, ...
    'TimingMarginSamples', maximumTimingSamples);
end

function covariance = assumed_covariance(frequencyA, timeA, frequencyB, ...
        timeB, delaySpread, maximumDopplerShift, subcarrierSpacingHz, ...
        symbolPeriod)
frequencyDifferenceHz = (frequencyA(:) - frequencyB(:).') * ...
    subcarrierSpacingHz;
timeDifferenceSeconds = (timeA(:) - timeB(:).') * symbolPeriod;
angularFrequencyDelay = 2*pi*delaySpread .* frequencyDifferenceHz;
% Center the exponential PDP's mean delay. This keeps the configured delay
% spread while allowing the DM-RS phase estimate to locate its delay origin.
frequencyCorrelation = exp(1i .* angularFrequencyDelay) ./ ...
    (1 + 1i .* angularFrequencyDelay);
temporalCorrelation = besselj(0, 2*pi*maximumDopplerShift .* ...
    timeDifferenceSeconds);
covariance = frequencyCorrelation .* temporalCorrelation;
end

function [phaseSlope, coherence] = estimate_frequency_slope(pilotData, ...
        delaySpread, subcarrierSpacingHz, nfft, maximumTimingSamples)
pilotSymbols = unique(pilotData.Symbols(:)).';
pilotRows = pilotData.Subcarriers(:);
pilotValues = pilotData.LS(:);
allProducts = complex(zeros(0,1));
allSpacings = zeros(0,1);

for symbol = pilotSymbols
    positions = find(pilotData.Symbols(:) == symbol);
    [rows, order] = sort(pilotRows(positions));
    values = pilotValues(positions(order));
    spacing = diff(rows);
    positiveSpacing = spacing(spacing > 0);
    if isempty(positiveSpacing)
        continue;
    end
    nominalSpacing = min(positiveSpacing);
    adjacentPair = find(spacing == nominalSpacing);
    if isempty(adjacentPair)
        continue;
    end

    pairProducts = values(adjacentPair + 1) .* ...
        conj(values(adjacentPair));
    frequencyDifferenceHz = nominalSpacing * subcarrierSpacingHz;
    modelCorrelation = centered_exponential_correlation( ...
        frequencyDifferenceHz, delaySpread);
    allProducts = [allProducts; pairProducts .* conj(modelCorrelation)]; %#ok<AGROW>
    allSpacings = [allSpacings; repmat(nominalSpacing, ...
        numel(pairProducts), 1)]; %#ok<AGROW>
end

if isempty(allProducts)
    phaseSlope = 0;
    coherence = 0;
    return;
end
coherence = abs(sum(allProducts)) / (sum(abs(allProducts)) + eps);
if coherence < 0.1
    phaseSlope = 0;
    return;
end
nominalSpacing = median(allSpacings);
phaseSlope = angle(sum(allProducts)) / nominalSpacing;
maximumSlope = 2*pi*maximumTimingSamples / nfft;
phaseSlope = min(max(phaseSlope, -maximumSlope), maximumSlope);
end

function correlation = centered_exponential_correlation( ...
        frequencyDifferenceHz, delaySpread)
angularFrequencyDelay = 2*pi*delaySpread .* frequencyDifferenceHz;
correlation = exp(1i .* angularFrequencyDelay) ./ ...
    (1 + 1i .* angularFrequencyDelay);
end

function [pilotPhaseAtPilots, targetPhase, coherence] = estimate_symbol_phase(pilotData)
pilotSymbols = unique(pilotData.Symbols(:)).';
pilotRows = pilotData.Subcarriers(:);
pilotValues = pilotData.LS(:);
relativePhase = zeros(size(pilotSymbols));
coherence = zeros(size(pilotSymbols));
referenceSymbol = pilotSymbols(1);
referencePositions = find(pilotData.Symbols(:) == referenceSymbol);
[referenceRows, order] = sort(pilotRows(referencePositions));
referenceValues = pilotValues(referencePositions(order));

for symbolIndex = 2:numel(pilotSymbols)
    positions = find(pilotData.Symbols(:) == pilotSymbols(symbolIndex));
    [rows, order] = sort(pilotRows(positions));
    values = pilotValues(positions(order));
    [commonRows, referenceIndex, currentIndex] = intersect( ...
        referenceRows, rows, 'stable');
    if isempty(commonRows)
        relativePhase(symbolIndex) = NaN;
        continue;
    end
    products = values(currentIndex) .* conj(referenceValues(referenceIndex));
    coherence(symbolIndex) = abs(sum(products)) / (sum(abs(products)) + eps);
    if coherence(symbolIndex) < 0.1
        relativePhase(symbolIndex) = NaN;
    else
        relativePhase(symbolIndex) = angle(sum(products));
    end
end

usable = isfinite(relativePhase);
if nnz(usable) < 2
    relativePhase = zeros(size(relativePhase));
else
    relativePhase = unwrap(relativePhase(usable));
    usableSymbols = pilotSymbols(usable);
    relativePhase = interp1(usableSymbols, relativePhase, pilotSymbols, ...
        'linear', 'extrap');
end
[~, symbolIndex] = ismember(pilotData.Symbols(:), pilotSymbols);
pilotPhaseAtPilots = relativePhase(:);
pilotPhaseAtPilots = pilotPhaseAtPilots(symbolIndex(:));
targetPhase = interp1(pilotSymbols, relativePhase, 1:4, 'linear', 'extrap');
end

function [maximumTimingSamples, symbolPeriod] = timing_limits( ...
        subcarrierSpacingHz, nfft, sampleRate)
ofdmInfo = nrOFDMInfo(20, subcarrierSpacingHz / 1e3, ...
    'Nfft', nfft, 'SampleRate', sampleRate, 'CyclicPrefix', 'normal');
maximumTimingSamples = double(ofdmInfo.CyclicPrefixLengths(3));
symbolPeriod = 1 / subcarrierSpacingHz;
end

function value = config_value(config, fieldName, defaultValue)
if isfield(config, fieldName) && ~isempty(config.(fieldName))
    value = config.(fieldName);
else
    value = defaultValue;
end
end

function value = config_scs_hz(config)
if isfield(config, 'SCSkHz') && ~isempty(config.SCSkHz)
    value = double(config.SCSkHz) * 1e3;
else
    value = 30e3;
end
if ~isscalar(value) || ~isfinite(value) || value <= 0
    error('nrssb:estimate:InvalidSCS', ...
        'config.SCSkHz must be a positive finite scalar when provided.');
end
end
