function [frequencyGrid, pilotSymbols] = estimate_pilot_grid(pilotData, firLength)
%ESTIMATE_PILOT_GRID Interpolate pilot LS values over each DM-RS symbol.
%   Missing center subcarriers are linearly bridged. Frequency edges hold the
%   nearest observed pilot value. Set firLength to one to skip smoothing.

if nargin < 2 || isempty(firLength)
    firLength = 1;
end
pilotSymbols = unique(pilotData.Symbols(:)).';
frequencyGrid = complex(zeros(240, numel(pilotSymbols)));
query = (1:240).';

for column = 1:numel(pilotSymbols)
    inSymbol = pilotData.Symbols == pilotSymbols(column);
    [pilotRows, order] = sort(pilotData.Subcarriers(inSymbol));
    pilotValues = pilotData.LS(inSymbol);
    pilotValues = pilotValues(order);

    [pilotRows, uniquePositions] = unique(pilotRows, 'stable');
    pilotValues = pilotValues(uniquePositions);

    if firLength > 1
        pilotValues = apply_segmented_fir(pilotRows, pilotValues, firLength);
    end

    if isscalar(pilotRows)
        frequencyGrid(:, column) = pilotValues(1);
    else
        clippedQuery = min(max(query, pilotRows(1)), pilotRows(end));
        frequencyGrid(:, column) = interp1(pilotRows, pilotValues, ...
            clippedQuery, 'linear');
    end
end
end

function smoothed = apply_segmented_fir(pilotRows, values, filterLength)
% Split the FIR at physically wide gaps in the frequency pilot support.
pilotRows = pilotRows(:);
values = values(:);
smoothed = values;
if numel(pilotRows) < 2
    return;
end
pilotSpacing = median(diff(pilotRows));
breakAfter = find(diff(pilotRows) > 1.5 * pilotSpacing);
segmentStarts = [1; breakAfter(:) + 1];
segmentEnds = [breakAfter(:); numel(pilotRows)];
for segment = 1:numel(segmentStarts)
    first = segmentStarts(segment);
    last = segmentEnds(segment);
    smoothed(first:last) = apply_replicated_fir(values(first:last), filterLength);
end
end

function smoothed = apply_replicated_fir(values, filterLength)
% A centered moving-average FIR on the ordered DM-RS pilot sequence.
values = values(:);
filterLength = min(filterLength, numel(values));
if filterLength <= 1
    smoothed = values;
    return;
end
leftPadding = floor((filterLength - 1) / 2);
rightPadding = filterLength - 1 - leftPadding;
padded = [repmat(values(1), leftPadding, 1); values; ...
    repmat(values(end), rightPadding, 1)];
weights = ones(filterLength, 1) / filterLength;
smoothed = conv(padded, weights, 'valid');
end
