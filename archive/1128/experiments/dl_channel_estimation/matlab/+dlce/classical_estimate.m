function H = classical_estimate(grid, pci, ibar, name, nv, cfg)
%CLASSICAL_ESTIMATE Wrap nrssb.estimate; LMMSE is run on RMS-normalized pilots.
%   LS/FIR/DFT are linear and scale-equivariant. LMMSE adds a noise variance
%   to a unit-power covariance, so grid and noise are normalized by the
%   per-SSB pilot RMS and the estimate is scaled back.
if name == "LMMSE"
    pilotIdx = nrPBCHDMRSIndices(pci);
    pls = grid(pilotIdx) ./ nrPBCHDMRS(pci, ibar);
    s = max(sqrt(mean(abs(pls).^2)), 1e-9);
    H = s * nrssb.estimate(grid / s, pci, ibar, name, nv / s^2, cfg);
else
    H = nrssb.estimate(grid, pci, ibar, name, nv, cfg);
end
end
