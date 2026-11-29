function build_training_channels(outPath, opts)
%BUILD_TRAINING_CHANNELS Export 240x4 3GPP channel responses for training.
%   Mode "aware": TDL-A/B/C/D + CDL-B/C, delay spread 30-800 ns, Doppler
%   0-80 Hz. Mode "unaware": TDL-B/CDL-B at 100 ns / 5 Hz only.
arguments
    outPath (1,1) string
    opts.Mode (1,1) string = "aware"
    opts.NumTrain (1,1) double = 24000
    opts.NumVal (1,1) double = 3000
    opts.Seed (1,1) double = 20261123
end
root = fileparts(fileparts(mfilename('fullpath')));
projectRoot = fileparts(fileparts(root));
addpath(fullfile(projectRoot, 'matlab')); addpath(fullfile(root, 'matlab'));
N = opts.NumTrain + opts.NumVal;
s = RandStream('mt19937ar', 'Seed', opts.Seed + double(opts.Mode == "unaware"));
if opts.Mode == "aware"
    models = ["TDL-A","TDL-B","TDL-C","TDL-D","CDL-B","CDL-C"];
    probs = [0.20 0.25 0.20 0.10 0.15 0.10];
    modelIdx = 1 + sum(rand(s, N, 1) > cumsum(probs), 2);
    ds = exp(log(30e-9) + rand(s, N, 1) * (log(800e-9) - log(30e-9)));
    dop = 80 * rand(s, N, 1);
else
    models = ["TDL-B","CDL-B"];
    modelIdx = 1 + (rand(s, N, 1) > 0.5);
    ds = 100e-9 * ones(N, 1);
    dop = 5 * ones(N, 1);
end
startSym = randi(s, 11, N, 1);
scOff = randi(s, 373, N, 1) - 1;   % 240-subcarrier window inside the 612-subcarrier carrier
seeds = double(opts.Seed) * 1000 + (1:N).';
pool = gcp; %#ok<NASGU>
pctRunOnAll(sprintf("addpath('%s'); addpath('%s');", strrep(fullfile(projectRoot,'matlab'),'\','/'), strrep(fullfile(root,'matlab'),'\','/')));
H = complex(zeros(240, 4, N, 'single'));
carrier = nrCarrierConfig; carrier.SubcarrierSpacing = 30; carrier.NSizeGrid = 51; carrier.NSlot = 0;   % 51 PRB -> Nfft 1024 / 30.72 MHz, matching the path filters
tic;
parfor i = 1:N
    [ch, ci, tail] = dlce.make_channel(models(modelIdx(i)), ds(i), dop(i), seeds(i), 3.5e9);
    [~, pg, st] = ch(zeros(15360 + tail, 1));
    pf = getPathFilters(ch);
    Hg = nrPerfectChannelEstimate(carrier, pg, pf, double(ci.ChannelFilterDelay), st);
    H(:,:,i) = single(Hg(scOff(i) + (1:240), startSym(i) + (0:3)));
end
fprintf('build_training_channels(%s): %d channels in %.1f s\n', opts.Mode, N, toc);
if isfile(outPath), delete(outPath); end
if ~isfolder(fileparts(outPath)), mkdir(fileparts(outPath)); end
dlce.h5_put(outPath, '/h', H);
dlce.h5_put(outPath, '/delay_spread', ds);
dlce.h5_put(outPath, '/doppler', dop);
dlce.h5_put(outPath, '/model_id', modelIdx);
dlce.h5_put(outPath, '/num_train', opts.NumTrain);
end


