function bank = ideal_mmse_cov_bank(datasetH5)
%IDEAL_MMSE_COV_BANK Precompute TDL-B and CDL-B 960x960 channel covariances.
%   Uses independent training channels from train_channels_unaware.h5 in the
%   same run directory when available; otherwise simulates 500 independent
%   realizations per model via dlce.make_channel + nrPerfectChannelEstimate.
bank = struct('R_tdlb', [], 'R_cdlb', []);
runDir = fileparts(char(datasetH5));
trainFile = fullfile(runDir, 'train_channels_unaware.h5');
if isfile(trainFile)
    H = double(complex(h5read(trainFile, '/h_real'), h5read(trainFile, '/h_imag')));
    mid = double(h5read(trainFile, '/model_id'));
    H1 = reshape(H(:, :, mid == 1), 960, []);
    H2 = reshape(H(:, :, mid == 2), 960, []);
    bank.R_tdlb = (H1 * H1') / size(H1, 2);
    bank.R_cdlb = (H2 * H2') / size(H2, 2);
    return;
end

M = 500;
carrier = nrCarrierConfig;
carrier.SubcarrierSpacing = 30;
carrier.NSizeGrid = 51;
carrier.NSlot = 0;
s = RandStream('mt19937ar', 'Seed', 20261124);
for idx = 1:2
    if idx == 1, name = "TDL-B"; else, name = "CDL-B"; end
    Hacc = complex(zeros(960, M));
    startSym = randi(s, 11, M, 1);
    scOff = randi(s, 373, M, 1) - 1;
    for i = 1:M
        [ch, ci, tail] = dlce.make_channel(name, 100e-9, 5, 900000 + idx * 10000 + i, 3.5e9);
        [~, pg, st] = ch(zeros(15360 + tail, 1));
        pf = getPathFilters(ch);
        Hg = nrPerfectChannelEstimate(carrier, pg, pf, double(ci.ChannelFilterDelay), st);
        sub = Hg(scOff(i) + (1:240), startSym(i) + (0:3));
        Hacc(:, i) = sub(:);
    end
    R = (Hacc * Hacc') / M;
    if idx == 1, bank.R_tdlb = R; else, bank.R_cdlb = R; end
end
end
