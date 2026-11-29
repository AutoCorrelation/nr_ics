function cfoHz = core_estimate_cfo(waveform, startSample, nfft, cpLength, ...
        symbolCount, sampleRate, coarseCFOHz)
%CORE_ESTIMATE_CFO Estimate residual CFO from OFDM cyclic-prefix pairs.

symbolLength = nfft + cpLength;
cpCorrelation = complex(0);
for symbolIndex = 0:(symbolCount - 1)
    cpStart = startSample + symbolIndex * symbolLength;
    cpEnd = cpStart + cpLength - 1;
    usefulStart = cpStart + nfft;
    usefulEnd = usefulStart + cpLength - 1;
    if cpEnd > numel(waveform) || usefulEnd > numel(waveform)
        break;
    end
    cp = waveform(cpStart:cpEnd);
    repeatedTail = waveform(usefulStart:usefulEnd);
    cpCorrelation = cpCorrelation + sum(repeatedTail .* conj(cp));
end

if abs(cpCorrelation) <= eps
    cfoHz = 0;
    return;
end

if isempty(coarseCFOHz)
    coarseCFOHz = 0;
end
coarseCFOHz = double(coarseCFOHz(:));
measuredPhaseHz = angle(cpCorrelation) * sampleRate / (2 * pi * nfft);
[~, nearestIndex] = min(abs(coarseCFOHz - measuredPhaseHz));
coarseHz = coarseCFOHz(nearestIndex);
residualCorrelation = cpCorrelation * exp(-1i * 2 * pi * coarseHz * ...
    nfft / sampleRate);
residualHz = angle(residualCorrelation) * sampleRate / (2 * pi * nfft);
cfoHz = coarseHz + residualHz;
end
