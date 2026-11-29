function build_offline_test_dataset(outPath, opts)
%BUILD_OFFLINE_TEST_DATASET Waveform-level SSB test set with exact channel truth.
%   Channels: AWGN, TDL-B, CDL-B (repo settings) and Dump-Like (broad delay
%   spread/Doppler, timing offset, operator-like inter-symbol phase, RX gain
%   and ADC clipping). rx = h_true .* tx + noise with variance nv_true.
arguments
    outPath (1,1) string
    opts.SNRdB (1,:) double = -15:3:15
    opts.TrialsPerSNR (1,1) double = 200
    opts.Seed (1,1) double = 20261201
end
root = fileparts(fileparts(mfilename('fullpath')));
projectRoot = fileparts(fileparts(root));
addpath(fullfile(projectRoot, 'matlab')); addpath(fullfile(root, 'matlab'));
channels = ["AWGN","TDL-B","CDL-B","Dump-Like"];
snr = opts.SNRdB(:).'; nS = numel(snr); K = opts.TrialsPerSNR;
[cc, ss, kk] = ndgrid(1:numel(channels), 1:nS, 1:K);
N = numel(cc);
cc = cc(:); ss = ss(:); kk = kk(:);
snrVec = snr(ss).'; snrVec = snrVec(:);
pciList = [960 508 325 718 429 457 848 270 1003 323 7 1006];
profile0 = nrssb.load_profile('lgu');
pool = gcp; %#ok<NASGU>
pctRunOnAll(sprintf("addpath('%s'); addpath('%s');", strrep(fullfile(projectRoot,'matlab'),'\','/'), strrep(fullfile(root,'matlab'),'\','/')));
Rx = complex(zeros(240,4,N,'single')); Ht = Rx; Mib = zeros(24,N); Pci = zeros(N,1); IBar = zeros(N,1);
NvTrue = zeros(N,1); NvBlind = zeros(N,1); Gain = zeros(N,1); Dphi = zeros(N,1); Tau = zeros(N,1);
Clip = zeros(N,1); DS = zeros(N,1); Dop = zeros(N,1);
dumpModels = ["TDL-A","TDL-B","TDL-C","TDL-D","CDL-B"];
tic;
parfor i = 1:N
    st = RandStream('mt19937ar', 'Seed', double(opts.Seed) + i);
    pci = pciList(1 + mod(i + randi(st, 12) , 12)); ibar = randi(st, 8) - 1;
    prof = profile0; prof.PCI = pci; prof.SSBIndex = ibar;
    mib = randi(st, [0 1], 24, 1); sfn = randi(st, 1024) - 1;
    tx = nrssb.generate(prof, mib, sfn);
    pre = tx.PrefixSamples; slot = tx.Waveform(pre+1:end-tx.SuffixSamples);
    carrier = nrCarrierConfig; carrier.SubcarrierSpacing = 30; carrier.NSizeGrid = prof.NumPRB;
    carrier.NSlot = tx.InitialSlot;
    isDump = channels(cc(i)) == "Dump-Like";
    tau = 0; dphi = 0; g = 1; clipRatio = 0; theta0 = 0; dsI = 100e-9; dopI = 5;
    if isDump
        dsI = exp(log(50e-9) + rand(st)*(log(600e-9)-log(50e-9))); dopI = 5 + 45*rand(st);
        tau = round(10*rand(st) - 5);
        u = rand(st);
        if u < 0.25, dphi = 0.1*randn(st);
        elseif u < 0.50, dphi = -pi/4 + 0.1*randn(st);
        elseif u < 0.75, dphi = 3*pi/4 + 0.1*randn(st);
        else, dphi = -pi + 0.15*randn(st); end
        theta0 = pi*(2*rand(st)-1);
        g = exp(log(2) + rand(st)*(log(55)-log(2)));
        if rand(st) < 0.25, clipRatio = exp(log(5e-4) + rand(st)*(log(1e-2)-log(5e-4))); end
        chName = dumpModels(1 + floor(5*rand(st)));
    else
        chName = channels(cc(i));
    end
    if channels(cc(i)) == "AWGN"
        y = slot; off = 0; Hp = ones(612, 14);
    else
        [ch, ci, tail] = dlce.make_channel(chName, dsI, dopI, double(opts.Seed)*7 + i, prof.CarrierFrequencyHz);
        [y, pg, stt] = ch([slot; zeros(tail,1)]);
        pf = getPathFilters(ch); off = double(ci.ChannelFilterDelay);
        Hp0 = nrPerfectChannelEstimate(carrier, pg, pf, off, stt);
        kBin = (0:611).' - 306;
        Hp = Hp0 .* exp(1j * 2 * pi * kBin * tau / 1024);
    end
    snrLin = 10^(snrVec(i)/10);
    sig = sqrt(1/(snrLin*1024));
    y = y + sig*complex(randn(st,size(y)), randn(st,size(y)))/sqrt(2);
    y = g*y;
    if clipRatio > 0
        a = sort(abs([real(y); imag(y)])); c = a(max(1, ceil((1-clipRatio)*numel(a))));
        y = max(min(real(y), c), -c) + 1j*max(min(imag(y), c), -c);
    end
    ypad = [zeros(16,1); y];
    seg = ypad(16 + off + tau + (1:numel(slot)));
    grid = nrOFDMDemodulate(seg, prof.NumPRB, 30, tx.InitialSlot, 'Nfft', 1024, ...
        'SampleRate', 30.72e6, 'CyclicPrefixFraction', 0.5);
    sc = prof.SSBSubcarrierOffset + (1:240); cols = tx.SSBStartSymbolInSlot + (1:4);
    rot = exp(1j*(theta0 + dphi*(0:3)));
    rxSSB = grid(sc, cols) .* rot;
    hTrue = g * Hp(sc, cols) .* rot;
    Rx(:,:,i) = single(rxSSB); Ht(:,:,i) = single(hTrue);
    Mib(:,i) = mib; Pci(i) = pci; IBar(i) = ibar; NvTrue(i) = g^2/snrLin;
    NvBlind(i) = dlce.blind_noise_variance(rxSSB, pci, ibar);
    Gain(i) = g; Dphi(i) = dphi; Tau(i) = tau; Clip(i) = clipRatio; DS(i) = dsI; Dop(i) = dopI;
end
fprintf('build_offline_test_dataset: %d trials in %.1f s\n', N, toc);
if isfile(outPath), delete(outPath); end
if ~isfolder(fileparts(outPath)), mkdir(fileparts(outPath)); end
dlce.h5_put(outPath, '/rx', Rx); dlce.h5_put(outPath, '/h_true', Ht);
dlce.h5_put(outPath, '/mib', Mib); dlce.h5_put(outPath, '/pci', Pci); dlce.h5_put(outPath, '/ibar', IBar);
dlce.h5_put(outPath, '/snr_db', snrVec); dlce.h5_put(outPath, '/channel_id', cc);
dlce.h5_put(outPath, '/nv_true', NvTrue); dlce.h5_put(outPath, '/nv_blind', NvBlind);
dlce.h5_put(outPath, '/gain', Gain); dlce.h5_put(outPath, '/dphi', Dphi); dlce.h5_put(outPath, '/tau', Tau);
dlce.h5_put(outPath, '/clip_ratio', Clip); dlce.h5_put(outPath, '/delay_spread', DS); dlce.h5_put(outPath, '/doppler', Dop);
fid = fopen(strrep(outPath, '.h5', '_meta.json'), 'w');
fwrite(fid, jsonencode(struct('channels', channels, 'snr_db', snr, 'trials_per_snr', K), 'PrettyPrint', true)); fclose(fid);
end
