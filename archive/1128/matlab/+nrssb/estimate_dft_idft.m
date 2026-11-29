function [channelEstimate, diagnostics] = estimate_dft_idft(pilotData, ...
        delaySpread, delayMultiplier, subcarrierSpacingHz, nfft, sampleRate, ...
        timingMarginSamples)
%ESTIMATE_DFT_IDFT DFT denoising with bounded two-sided delay support.
%   By default, one normal cyclic prefix bounds the receiver's sample-level
%   timing uncertainty. The nonnegative support includes that margin plus
%   the configured physical delay support.

[frequencyGrid, pilotSymbols] = nrssb.estimate_pilot_grid(pilotData, 1);
delaySupportSeconds = delaySpread * delayMultiplier;
delayBinResolutionSeconds = 1 / (240 * subcarrierSpacingHz);
if nargin < 5 || isempty(nfft)
    nfft = 1024;
end
if nargin < 6 || isempty(sampleRate)
    sampleRate = 30.72e6;
end
if nargin < 7
    timingMarginSamples = [];
end
validateattributes(nfft, {'numeric'}, ...
    {'scalar','real','finite','integer','>',127}, mfilename, 'Nfft');
validateattributes(sampleRate, {'numeric'}, ...
    {'scalar','real','finite','positive'}, mfilename, 'SampleRate');
if isempty(timingMarginSamples)
    ofdmInfo = nrOFDMInfo(20, subcarrierSpacingHz / 1e3, ...
        'Nfft', nfft, 'SampleRate', sampleRate, 'CyclicPrefix', 'normal');
    % search uses this same ordinary-CP length for its CP timing candidates.
    timingMarginSamples = ofdmInfo.CyclicPrefixLengths(3);
end
validateattributes(timingMarginSamples, {'numeric'}, ...
    {'scalar','real','finite','nonnegative'}, mfilename, ...
    'timingMarginSamples');

timingMarginBins = timingMarginSamples * 240 * subcarrierSpacingHz / sampleRate;
positiveDelayBins = min(240, ceil(delaySupportSeconds / ...
    delayBinResolutionSeconds + timingMarginBins) + 1);
negativeDelayBins = min(240 - positiveDelayBins, ceil(timingMarginBins));
zeroFirst = positiveDelayBins + 1;
zeroLast = 240 - negativeDelayBins;

for column = 1:size(frequencyGrid, 2)
    delayResponse = ifft(frequencyGrid(:,column), [], 1);
    if zeroFirst <= zeroLast
        delayResponse(zeroFirst:zeroLast) = 0;
    end
    frequencyGrid(:,column) = fft(delayResponse, [], 1);
end

channelEstimate = nrssb.estimate_extend_time(frequencyGrid, pilotSymbols);
diagnostics = struct( ...
    'DelaySupportSeconds', delaySupportSeconds, ...
    'DelayBinResolutionSeconds', delayBinResolutionSeconds, ...
    'ReceiverTimingMarginSamples', double(timingMarginSamples), ...
    'ReceiverTimingMarginBins', timingMarginBins, ...
    'RetainedNonnegativeDelayBins', positiveDelayBins, ...
    'RetainedNegativeDelayBins', negativeDelayBins, ...
    'ReceiverTimingMarginAssumption', ...
    "One ordinary cyclic prefix of sample-level timing uncertainty on each side");
end
