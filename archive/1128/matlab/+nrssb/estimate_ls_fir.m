function channelEstimate = estimate_ls_fir(pilotData, firLength)
%ESTIMATE_LS_FIR Smooth PBCH DM-RS LS values with a finite impulse response.

[frequencyGrid, pilotSymbols] = nrssb.estimate_pilot_grid(pilotData, firLength);
channelEstimate = nrssb.estimate_extend_time(frequencyGrid, pilotSymbols);
end
