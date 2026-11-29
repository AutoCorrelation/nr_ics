function nv = blind_noise_variance(grid, pci, ibar)
%BLIND_NOISE_VARIANCE DM-RS-only noise variance estimate (same as repo receivers).
reference = complex(zeros(240, 4));
reference(nrPBCHDMRSIndices(pci)) = nrPBCHDMRS(pci, ibar);
[~, nv] = nrChannelEstimate(grid, reference, 'AveragingWindow', [0 1]);
nv = max(double(nv), 1e-10);
end
