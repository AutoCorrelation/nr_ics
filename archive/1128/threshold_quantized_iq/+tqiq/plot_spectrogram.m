function figureHandle = plot_spectrogram(operator, options)
%PLOT_SPECTROGRAM Plot time-frequency spectrogram of a captured waveform.
%   tqiq.plot_spectrogram("lgu")
%   tqiq.plot_spectrogram("lgu", TimeRangeMs=[0 6], Threshold=0)
arguments
    operator (1,1) string {mustBeMember(operator,["kt","skt","lgu"])} = "lgu"
    options.TimeRangeMs (1,2) double {mustBeFinite,mustBeNonnegative} = [0 20]
    options.Threshold (1,1) double = NaN
    options.ThresholdType (1,1) string {mustBeMember(options.ThresholdType,["fixed","mad"])} = "fixed"
    options.ColorLimits (1,2) double = [-110 -40]
    options.CaptureDirectory (1,1) string = ""
    options.Visible (1,1) string {mustBeMember(options.Visible,["on","off"])} = "on"
end

if strlength(options.CaptureDirectory) > 0
    [iq, fs, nfft] = loadCaptureFromDir(options.CaptureDirectory, operator);
else
    capture = tqiq.load_capture(operator);
    iq = capture.IQ;
    fs = capture.Profile.SampleRate;
    nfft = capture.Profile.Nfft;
end

startSample = max(1, floor(options.TimeRangeMs(1) * 1e-3 * fs) + 1);
endSample = min(numel(iq), round(options.TimeRangeMs(2) * 1e-3 * fs));
if endSample <= startSample
    error('tqiq:InvalidTimeRange', 'TimeRangeMs must define a valid non-empty range.');
end

waveform = iq(startSample:endSample);
if ~isnan(options.Threshold)
    waveform = tqiq.quantize_iq(waveform, "hard_decision", ...
        options.Threshold, options.ThresholdType);
    modeLabel = sprintf("Quantized (%s=%g)", options.ThresholdType, options.Threshold);
else
    modeLabel = "Raw Received Waveform";
end

win = hann(nfft, 'periodic');
noverlap = round(0.75 * nfft);

figureHandle = figure('Visible', options.Visible, ...
    'Name', "Spectrogram: " + upper(operator), ...
    'Position', [100 100 960 480]);
spectrogram(waveform, win, noverlap, nfft, fs, 'centered', 'yaxis');
clim(options.ColorLimits);
xlabel(sprintf('Time from %.1f ms (ms)', options.TimeRangeMs(1)));
ylabel('Frequency (MHz)');
title(sprintf('Spectrogram of the Received Waveform (%s - %s)', ...
    upper(operator), modeLabel));
end

function [iq, fs, nfft] = loadCaptureFromDir(captureDir, operator)
jsonFile = fullfile(captureDir, operator + "_40ms.json");
dataFile = fullfile(captureDir, operator + "_40ms.dat");
meta = jsondecode(fileread(jsonFile));
fs = double(meta.sample_rate_hz);
nfft = double(meta.fft_size);
fileID = fopen(dataFile, 'rb', 'ieee-le');
if fileID < 0
    error('tqiq:CaptureOpenFailed', 'Cannot open %s.', dataFile);
end
cleanup = onCleanup(@() fclose(fileID));
raw = fread(fileID, [2 Inf], 'int16=>double');
iq = complex(raw(1,:), raw(2,:)).' / 32768;
end
