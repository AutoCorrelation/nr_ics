function [candidateIndices, roughnessScores] = core_rank_ssb_index(ssbGrid, pci)
%CORE_RANK_SSB_INDEX Rank Case C index hypotheses by DM-RS channel smoothness.

dmrsSubscripts = nrPBCHDMRSIndices(pci, 'IndexStyle', 'subscript');
dmrsRows = double(dmrsSubscripts(:, 1));
dmrsSymbols = double(dmrsSubscripts(:, 2));
symbolValues = unique(dmrsSymbols, 'stable');
roughnessScores = zeros(8, 1);

for ssbIndex = 0:7
    reference = nrPBCHDMRS(pci, ssbIndex);
    received = ssbGrid(sub2ind([240 4], dmrsRows, dmrsSymbols));
    channelSamples = received ./ reference;
    symbolRoughness = zeros(numel(symbolValues), 1);

    for symbolPosition = 1:numel(symbolValues)
        selected = dmrsSymbols == symbolValues(symbolPosition);
        subcarrier = dmrsRows(selected);
        channel = channelSamples(selected);
        [subcarrier, order] = sort(subcarrier);
        channel = channel(order);

        if numel(channel) >= 2
            adjacentSpacing = diff(subcarrier);
            channelDifference = diff(channel);
            normalizedDifference = abs(channelDifference).^2 ./ adjacentSpacing;
            symbolRoughness(symbolPosition) = ...
                mean(normalizedDifference) / ...
                max(mean(abs(channel).^2), eps);
        end
    end
    roughnessScores(ssbIndex + 1) = mean(symbolRoughness);
end

[~, order] = sort(roughnessScores, 'ascend');
candidateIndices = order(:).' - 1;
end
