function H = ideal_mmse(grid, pci, ibar, params, bank)
%IDEAL_MMSE Oracle/Matched MMSE channel estimator for 240x4 SSB grid.
%   Modes:
%     "awgn"       - Rank-1 flat channel covariance (ds=0, dop=0)
%     "tdlb"       - Precomputed 3GPP TDL-B 960x960 covariance
%     "cdlb"       - Precomputed 3GPP CDL-B 960x960 covariance
%     "parametric" - Matched (DelaySpread, Doppler, tau, dphi, gain, nv)
pilotIdx = nrPBCHDMRSIndices(pci);
pls = double(grid(pilotIdx)) ./ double(nrPBCHDMRS(pci, ibar));
nv = max(double(params.nv), 1e-12);
mode = string(params.mode);

if mode == "awgn"
    Np = numel(pls);
    val = sum(pls) / (Np + nv);
    H = repmat(val, 240, 4);
    return;
end

if mode == "tdlb" || mode == "cdlb"
    if mode == "tdlb", R = bank.R_tdlb; else, R = bank.R_cdlb; end
    R_pp = R(pilotIdx, pilotIdx);
    R_hp = R(:, pilotIdx);
    reg = 1e-9 * max(real(trace(R_pp)) / numel(pilotIdx), 1);
    w = (R_pp + (nv + reg) * eye(numel(pilotIdx))) \ pls;
    H = reshape(R_hp * w, [240, 4]);
    return;
end

% Parametric oracle LMMSE (Dump-Like offline or profile-matched real dump)
[pk, ps] = ind2sub([240, 4], pilotIdx);
pk = double(pk(:));
ps = double(ps(:));
kCenter = double(params.kCenter);
tau = double(params.tau);
dphi = double(params.dphi);
ds = max(double(params.ds), 0);
dop = max(double(params.dop), 0);
g = max(double(params.gain), 1e-9);
centered = logical(params.centered);

phP = 2 * pi * (pk - kCenter) * tau / 1024 + dphi * (ps - 1);
yAl = pls .* exp(-1i * phP);

scs = 30e3;
symPeriod = 1 / scs;
df_pp = (pk - pk.') * scs;
dt_pp = (ps - ps.') * symPeriod;
w_pp = 2 * pi * ds * df_pp;
if centered
    rf_pp = exp(1i * w_pp) ./ (1 + 1i * w_pp);
else
    rf_pp = 1 ./ (1 + 1i * w_pp);
end
R_pp = rf_pp .* besselj(0, 2 * pi * dop * dt_pp);

nvNorm = nv / (g^2);
reg = 1e-9 * max(real(trace(R_pp)) / numel(pilotIdx), 1);
weights = (R_pp + (nvNorm + reg) * eye(numel(pilotIdx))) \ yAl;

fAll = (1:240).';
df_hp = (fAll - pk.') * scs;
w_hp = 2 * pi * ds * df_hp;
if centered
    rf_hp = exp(1i * w_hp) ./ (1 + 1i * w_hp);
else
    rf_hp = 1 ./ (1 + 1i * w_hp);
end

hAl = complex(zeros(240, 4));
for sym = 1:4
    dt_hp = (sym - ps.') * symPeriod;
    R_hp = rf_hp .* besselj(0, 2 * pi * dop * dt_hp);
    hAl(:, sym) = R_hp * weights;
end

phFull = 2 * pi * (fAll - kCenter) * tau / 1024 + dphi * (0:3);
H = hAl .* exp(1i * phFull);
end
