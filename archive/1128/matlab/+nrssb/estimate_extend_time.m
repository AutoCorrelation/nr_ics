function channelEstimate = estimate_extend_time(frequencyGrid, pilotSymbols)
%ESTIMATE_EXTEND_TIME Interpolate or extrapolate over the four SSB symbols.

channelEstimate = complex(zeros(240, 4));
targetSymbols = 1:4;
if isscalar(pilotSymbols)
    channelEstimate(:,:) = frequencyGrid(:,1);
    return;
end

for subcarrier = 1:240
    channelEstimate(subcarrier,:) = interp1(pilotSymbols, ...
        frequencyGrid(subcarrier,:), targetSymbols, 'linear', 'extrap');
end
end
