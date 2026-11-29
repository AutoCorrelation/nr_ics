function correlations = core_compute_correlations(ssbGrid, pci, nid2)
%CORE_COMPUTE_CORRELATIONS Measure normalized PSS, SSS, and PBCH DM-RS matches.
%   PBCH DM-RS correlation is the noncoherent mean of normalized magnitude
%   matched correlations over its DM-RS-bearing OFDM symbols. This limits
%   sensitivity to a common phase rotation between OFDM symbols.

validateattributes(ssbGrid, {'numeric'}, ...
    {'size', [240 4], 'finite'}, mfilename, 'ssbGrid');
validateattributes(pci, {'numeric'}, ...
    {'real', 'finite', 'scalar', 'integer', '>=', 0, '<=', 1007}, ...
    mfilename, 'pci');
validateattributes(nid2, {'numeric'}, ...
    {'real', 'finite', 'scalar', 'integer', '>=', 0, '<=', 2}, ...
    mfilename, 'nid2');

correlations = struct( ...
    'PSS', struct('Hypotheses', 0:2, 'Values', zeros(1, 3)), ...
    'SSS', struct('Hypotheses', 0:335, 'Values', zeros(1, 336)), ...
    'PBCHDMRS', struct('Hypotheses', 0:7, 'Values', zeros(1, 8)));

pssIndices = nrPSSIndices();
receivedPSS = ssbGrid(pssIndices(:));
for nid2Hypothesis = 0:2
    reference = nrPSS(nid2Hypothesis);
    correlations.PSS.Values(nid2Hypothesis + 1) = ...
        normalized_magnitude_correlation(receivedPSS, reference);
end

sssIndices = nrSSSIndices();
receivedSSS = ssbGrid(sssIndices(:));
for nid1 = 0:335
    reference = nrSSS(3 * nid1 + nid2);
    correlations.SSS.Values(nid1 + 1) = ...
        normalized_magnitude_correlation(receivedSSS, reference);
end

dmrsIndices = nrPBCHDMRSIndices(pci);
dmrsSubscripts = nrPBCHDMRSIndices(pci, 'IndexStyle', 'subscript');
receivedDMRS = ssbGrid(dmrsIndices(:));
dmrsSymbols = double(dmrsSubscripts(:, 2));
symbolHypotheses = unique(dmrsSymbols, 'stable');
for ssbIndex = 0:7
    reference = nrPBCHDMRS(pci, ssbIndex);
    symbolCorrelations = zeros(numel(symbolHypotheses), 1);
    for symbolPosition = 1:numel(symbolHypotheses)
        inSymbol = dmrsSymbols == symbolHypotheses(symbolPosition);
        symbolCorrelations(symbolPosition) = ...
            normalized_magnitude_correlation( ...
                receivedDMRS(inSymbol), reference(inSymbol));
    end
    correlations.PBCHDMRS.Values(ssbIndex + 1) = ...
        mean(symbolCorrelations);
end
end

function value = normalized_magnitude_correlation(received, reference)
received = received(:);
reference = reference(:);
denominator = norm(received) * norm(reference);
if denominator == 0
    value = 0;
    return;
end

value = abs(reference' * received) / denominator;
value = min(max(real(value), 0), 1);
end
