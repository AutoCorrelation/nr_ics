function w = analyze_window(iq, profile, cfg)
%ANALYZE_WINDOW Sync one 20 ms IQ window, lock the SSB index and profile it.
%   ibar is locked to the first ranked candidate that passes CRC for any of
%   the four classical estimators; otherwise to the top-ranked candidate.
estimators = ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"];
w = struct('Success', false, 'Grid', complex(zeros(240, 4)), 'PCI', -1, ...
    'IBar', -1, 'IBarLockedByCRC', false, 'MIB', zeros(24, 1), 'NV', NaN, ...
    'CFOHz', NaN, 'StartSample', -1, 'RMSH', NaN, 'EstSNRdB', NaN, ...
    'DelaySlopeSamples', NaN, 'Phase23', NaN, 'Phase34', NaN, ...
    'SymPhaseStep', NaN, 'DelaySpreadNs', NaN, 'PeakClip', NaN, 'NID2', -1);
w.PeakClip = mean(abs(real(iq)) >= 32767/32768 | abs(imag(iq)) >= 32767/32768);
obs = nrssb.search(iq, profile, cfg);
if ~obs.Success, return; end
w.Success = true; w.Grid = obs.Grid; w.PCI = obs.PCI; w.CFOHz = obs.CFOHz;
w.StartSample = obs.SSBStartSample; w.NID2 = obs.NID2;
cands = obs.SSBIndexCandidates(:).';
w.IBar = cands(1);
for cand = cands
    nv = dlce.blind_noise_variance(obs.Grid, obs.PCI, cand);
    candObs = obs; candObs.SSBIndexCandidates = cand;
    for est = estimators
        dec = nrssb.decode(candObs, est, nv, profile, cfg);
        if dec.Success
            w.IBar = cand; w.IBarLockedByCRC = true; w.MIB = dec.MIB; break;
        end
    end
    if w.IBarLockedByCRC, break; end
end
pci = obs.PCI; ibar = w.IBar;
w.NV = dlce.blind_noise_variance(obs.Grid, pci, ibar);
idx = nrPBCHDMRSIndices(pci);
[sc, sy] = ind2sub([240 4], idx);
pls = obs.Grid(idx) ./ nrPBCHDMRS(pci, ibar);
w.RMSH = sqrt(mean(abs(pls).^2));
sigPow = max(mean(abs(pls).^2) - w.NV, eps);
w.EstSNRdB = 10*log10(sigPow / max(w.NV, 1e-12));
s2 = pls(sy==2); s3 = pls(sy==3); s4 = pls(sy==4);
sc2 = sc(sy==2); sc4 = sc(sy==4); sc3 = sc(sy==3);
slopeRad = angle(sum(s2(2:end).*conj(s2(1:end-1)) + s4(2:end).*conj(s4(1:end-1)))) / 4;
w.DelaySlopeSamples = slopeRad * 1024 / (2*pi);
[~, a2, a3] = intersect(sc2, sc3); [~, b3, b4] = intersect(sc3, sc4);
c23 = sum(s3(a3).*conj(s2(a2))); c34 = sum(s4(b4).*conj(s3(b3)));
w.Phase23 = angle(c23); w.Phase34 = angle(c34); w.SymPhaseStep = angle(c23 + c34);
d2 = s2 .* exp(-1j*slopeRad*(sc2-120.5)); d4 = s4 .* exp(-1j*slopeRad*(sc4-120.5));
cir = (abs(ifft(d2)).^2 + abs(ifft(d4)).^2) / 2;
df = 4*30e3; tau = (0:numel(cir)-1).' / (numel(cir)*df);
tau(tau > 0.5/df) = tau(tau > 0.5/df) - 1/df;
p = max(cir - median(cir), 0); p(cir < 3*median(cir)) = 0;
if sum(p) > 0
    tm = sum(p.*tau)/sum(p);
    w.DelaySpreadNs = sqrt(sum(p.*(tau-tm).^2)/sum(p)) * 1e9;
else
    w.DelaySpreadNs = 0;
end
end
