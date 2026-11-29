function channelEstimate = estimate_ls_interpolation(pilotData)
%ESTIMATE_LS_INTERPOLATION PBCH DM-RS least squares with linear interpolation.

[frequencyGrid, pilotSymbols] = nrssb.estimate_pilot_grid(pilotData, 1);
channelEstimate = nrssb.estimate_extend_time(frequencyGrid, pilotSymbols);
end
