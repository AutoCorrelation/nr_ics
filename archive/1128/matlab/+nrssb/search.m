function observation = search(waveform, profile, config)
%SEARCH Find a blind PSS/SSS synchronization and rank SSB index hypotheses.

if nargin < 3 || isempty(config)
    config = nrssb.default_config();
end
if ~(isnumeric(waveform) && isvector(waveform))
    error('nrssb:InvalidWaveform', 'Waveform must be a numeric vector.');
end
validateattributes(profile, {'struct'}, {'scalar'}, mfilename, 'profile');
required = {'SCSkHz', 'SampleRate', 'Nfft', 'NumPRB', 'NumSSBPRB', ...
    'SSBCenterFrequencyHz', 'CarrierFrequencyHz', 'SSBPattern', 'Lmax'};
for fieldIndex = 1:numel(required)
    if ~isfield(profile, required{fieldIndex})
        error('nrssb:InvalidProfile', ...
            'Profile is missing required field "%s".', required{fieldIndex});
    end
end
if profile.SCSkHz ~= 30 || profile.SampleRate ~= 30.72e6 || ...
        profile.Nfft ~= 1024 || profile.Lmax ~= 8 || ...
        ~strcmpi(string(profile.SSBPattern), "Case C")
    error('nrssb:UnsupportedProfile', ...
        'Search supports only 30 kHz, 30.72 MHz, 1024-point Case C.');
end

observation = struct('Success', false, 'Grid', complex(zeros(0, 0)), ...
    'PCI', -1, 'SSBIndexCandidates', 0:7, ...
    'TimingOffsetSamples', -1, 'CFOHz', NaN, ...
    'Correlations', struct( ...
        'PSS', struct('Hypotheses', [], 'Values', []), ...
        'SSS', struct('Hypotheses', [], 'Values', []), ...
        'PBCHDMRS', struct('Hypotheses', [], 'Values', [])), ...
    'PSSTimeCorrelation', struct( ...
        'SampleOffsets', zeros(0, 1), ...
        'NID2Hypotheses', 0:2, ...
        'Values', zeros(0, 3), ...
        'ReferenceLengthSamples', 0, ...
        'CoordinateDefinition', ...
            "Zero-based input-waveform sample at the PSS OFDM-symbol CP start.", ...
        'Status', "unavailable", ...
        'Reason', "No representative-trial trace was captured."));
y = waveform(:);
nfft = double(profile.Nfft);
sampleRate = double(profile.SampleRate);
numSubcarriers = double(profile.NumSSBPRB) * 12;
ofdmInfo = nrOFDMInfo(double(profile.NumSSBPRB), double(profile.SCSkHz), ...
    'Nfft', nfft, 'SampleRate', sampleRate, 'CyclicPrefix', 'normal');
cpLength = ofdmInfo.CyclicPrefixLengths(3);
symbolLength = nfft + cpLength;
requiredSamples = 4 * symbolLength;
if numel(y) < requiredSamples || any(~isfinite(y))
    return;
end

% Move the metadata-known SSB band to zero frequency before blind search.
ssbFrequencyOffset = double(profile.SSBCenterFrequencyHz) - ...
    double(profile.CarrierFrequencyHz);
sampleNumber = (0:(numel(y) - 1)).';
y = y .* exp(-1i * 2 * pi * ssbFrequencyOffset * ...
    sampleNumber / sampleRate);

% CP correlation finds OFDM symbol boundaries without requiring a PCI guess.
pairProducts = y((nfft + 1):end) .* conj(y(1:(end - nfft)));
correlationPrefix = [complex(0); cumsum(pairProducts)];
cpCorrelation = correlationPrefix((cpLength + 1):end) - ...
    correlationPrefix(1:(end - cpLength));
earlyPower = abs(y(1:(end - nfft))).^2;
latePower = abs(y((nfft + 1):end)).^2;
earlyPrefix = [0; cumsum(earlyPower)];
latePrefix = [0; cumsum(latePower)];
earlyWindowPower = earlyPrefix((cpLength + 1):end) - ...
    earlyPrefix(1:(end - cpLength));
lateWindowPower = latePrefix((cpLength + 1):end) - ...
    latePrefix(1:(end - cpLength));
cpQuality = abs(cpCorrelation).^2 ./ ...
    max(earlyWindowPower .* lateWindowPower, eps);

localMaximum = false(size(cpQuality));
localMaximum(2:end-1) = ...
    cpQuality(2:end-1) >= cpQuality(1:end-2) & ...
    cpQuality(2:end-1) >= cpQuality(3:end);
candidateStarts = find(localMaximum & cpQuality >= 0.02);
lastCompleteStart = numel(y) - requiredSamples + 1;
candidateStarts = candidateStarts(candidateStarts <= lastCompleteStart);
if isempty(candidateStarts)
    return;
end
[~, qualityOrder] = sort(cpQuality(candidateStarts), 'descend');
candidateStarts = candidateStarts(qualityOrder(1:min(128, numel(qualityOrder))));

pssSubscripts = nrPSSIndices('IndexStyle', 'subscript');
pssRows = pssSubscripts(:, 1);
gridRowOffset = floor((nfft - numSubcarriers) / 2);
fftIndices = gridRowOffset + pssRows;
coarseCFOHz = [];
if isfield(config, 'CoarseCFOHz')
    coarseCFOHz = config.CoarseCFOHz;
end

candidatePSSScores = -Inf(numel(candidateStarts), 1);
candidateNID2 = zeros(numel(candidateStarts), 1);
candidateCFOHz = zeros(numel(candidateStarts), 1);
pssCodebook = [nrPSS(0), nrPSS(1), nrPSS(2)];
fineTimingRadius = min(32, cpLength);
for candidatePosition = 1:numel(candidateStarts)
    nominalStart = candidateStarts(candidatePosition);
    cfoHz = nrssb.core_estimate_cfo(y, nominalStart, nfft, cpLength, ...
        4, sampleRate, coarseCFOHz);
    bestScoreAtTiming = -Inf;
    bestStartAtTiming = nominalStart;
    for timingOffset = -fineTimingRadius:fineTimingRadius
        startSample = nominalStart + timingOffset;
        if startSample < 1 || startSample > lastCompleteStart
            continue;
        end
        usefulStart = startSample + cpLength;
        usefulSamples = y(usefulStart:(usefulStart + nfft - 1));
        sampleNumber = (0:(nfft - 1)).';
        usefulSamples = usefulSamples .* exp(-1i * 2 * pi * cfoHz * ...
            sampleNumber / sampleRate);
        spectrum = fftshift(fft(usefulSamples));
        pssTones = spectrum(fftIndices);
        pssEnergy = norm(pssTones);
        if pssEnergy <= eps
            continue;
        end

        for nid2 = 0:2
            reference = pssCodebook(:, nid2 + 1);
            pssScore = abs(reference' * pssTones) / ...
                (norm(reference) * pssEnergy);
            if pssScore > bestScoreAtTiming
                bestScoreAtTiming = pssScore;
                candidateNID2(candidatePosition) = nid2;
                bestStartAtTiming = startSample;
            end
        end
    end
    candidateStarts(candidatePosition) = bestStartAtTiming;
    candidatePSSScores(candidatePosition) = bestScoreAtTiming;
    candidateCFOHz(candidatePosition) = cfoHz;
end

% Adjacent CP peaks can refine to the same PSS boundary; keep its best score.
[~, pssOrder] = sort(candidatePSSScores, 'descend');
keepCandidate = false(size(candidateStarts));
for orderedPosition = 1:numel(pssOrder)
    candidatePosition = pssOrder(orderedPosition);
    if ~isfinite(candidatePSSScores(candidatePosition))
        continue;
    end
    if ~any(abs(candidateStarts(candidatePosition) - ...
            candidateStarts(keepCandidate)) <= 2)
        keepCandidate(candidatePosition) = true;
    end
end
candidateStarts = candidateStarts(keepCandidate);
candidatePSSScores = candidatePSSScores(keepCandidate);
candidateNID2 = candidateNID2(keepCandidate);
candidateCFOHz = candidateCFOHz(keepCandidate);
if isempty(candidatePSSScores) || max(candidatePSSScores) < 0.08
    return;
end

candidateOrder = find(candidatePSSScores >= 0.08);
[~, scoreOrder] = sort(candidatePSSScores(candidateOrder), 'descend');
candidateOrder = candidateOrder(scoreOrder(1:min(32, numel(scoreOrder))));
bestJointScore = -Inf;
bestSSSScore = -Inf;
bestPCI = -1;
bestNID2 = -1;
bestStart = -1;
bestCFOHz = 0;
bestPSSScore = -Inf;
ssbGrid = complex(zeros(240, 4));
for candidatePosition = candidateOrder(:).'
    startSample = candidateStarts(candidatePosition);
    nid2 = candidateNID2(candidatePosition);
    cfoHz = candidateCFOHz(candidatePosition);
    candidateGrid = nrssb.core_extract_ssb_grid(y, startSample, ...
        cfoHz, profile, ofdmInfo, cpLength);
    [pciHypothesis, sssScore] = nrssb.core_detect_pci(candidateGrid, nid2);
    jointScore = candidatePSSScores(candidatePosition) * sssScore;
    if jointScore > bestJointScore
        bestJointScore = jointScore;
        bestSSSScore = sssScore;
        bestPCI = pciHypothesis;
        bestNID2 = nid2;
        bestStart = startSample;
        bestCFOHz = cfoHz;
        bestPSSScore = candidatePSSScores(candidatePosition);
        ssbGrid = candidateGrid;
    end
end
if bestPCI < 0 || bestSSSScore < 0.08
    return;
end

[ssbCandidates, dmrsScores] = nrssb.core_rank_ssb_index(ssbGrid, bestPCI);
correlations = nrssb.core_compute_correlations(ssbGrid, bestPCI, bestNID2);
observation.Success = true;
observation.Grid = ssbGrid;
observation.PCI = bestPCI;
observation.SSBIndexCandidates = ssbCandidates;
observation.TimingOffsetSamples = bestStart - 1;
observation.CFOHz = bestCFOHz;
observation.PSSScore = bestPSSScore;
observation.SSSScore = bestSSSScore;
observation.DMRSScores = dmrsScores;
observation.Correlations = correlations;
observation.NID2 = bestNID2;
observation.NID1 = floor(bestPCI / 3);
observation.SSBStartSample = bestStart;
[candidateScoresSorted, candidateScoreOrder] = ...
    sort(candidatePSSScores, 'descend');
observation.PSSCandidateTimingOffsets = ...
    candidateStarts(candidateScoreOrder) - 1;
observation.PSSCandidateScores = candidateScoresSorted;
observation.PSSCandidateNID2 = candidateNID2(candidateScoreOrder);
end
