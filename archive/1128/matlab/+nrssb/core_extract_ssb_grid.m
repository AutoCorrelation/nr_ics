function ssbGrid = core_extract_ssb_grid(waveform, startSample, cfoHz, ...
        profile, ofdmInfo, cpLength)
%CORE_EXTRACT_SSB_GRID CFO-correct and demodulate four aligned SSB symbols.

nfft = double(profile.Nfft);
sampleRate = double(profile.SampleRate);
symbolLength = nfft + cpLength;
numSamples = 4 * symbolLength;
ssbSamples = waveform(startSample:(startSample + numSamples - 1));
sampleNumber = (0:(numSamples - 1)).';
ssbSamples = ssbSamples .* exp(-1i * 2 * pi * cfoHz * ...
    sampleNumber / sampleRate);

firstSymbolPrefix = ofdmInfo.CyclicPrefixLengths(1);
extensionLength = firstSymbolPrefix - cpLength;
if extensionLength < 0
    error('nrssb:OFDMConfiguration', ...
        'Unexpected normal cyclic prefix lengths for Case C SSB.');
end
if extensionLength > 0
    extensionStart = cpLength + nfft - firstSymbolPrefix + 1;
    extensionEnd = cpLength + nfft - cpLength;
    cyclicExtension = ssbSamples(extensionStart:extensionEnd);
    demodulationSamples = [cyclicExtension; ssbSamples];
else
    demodulationSamples = ssbSamples;
end

carrierGrid = nrOFDMDemodulate(demodulationSamples, ...
    double(profile.NumSSBPRB), double(profile.SCSkHz), 0, ...
    'Nfft', nfft, 'SampleRate', sampleRate, ...
    'CyclicPrefix', 'normal', 'CyclicPrefixFraction', 1);
ssbGrid = carrierGrid(1:240, 1:4);
end
