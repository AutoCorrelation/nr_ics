function build_real_dump_snr_dataset(outPath, opts)
%BUILD_REAL_DUMP_SNR_DATASET AWGN noise-loading sweep on clean real captures.
%   Synchronization (start sample, CFO, PCI, SSB index) is locked on the raw
%   window; extra white noise is added to the 4 SSB symbols in the time domain
%   so the DM-RS SNR reaches each target. Receiver-side noise variance is
%   re-estimated blindly from the noisy grid.
arguments
    outPath (1,1) string
    opts.SNRdB (1,:) double = -15:3:15
    opts.MinNativeSNRdB (1,1) double = 9
    opts.TargetTrials (1,1) double = 100
    opts.MaxRepeats (1,1) double = 30
    opts.Seed (1,1) double = 20261202
end
root = fileparts(fileparts(mfilename('fullpath')));
projectRoot = fileparts(fileparts(root));
addpath(fullfile(projectRoot, 'matlab')); addpath(fullfile(projectRoot, 'experiments', 'threshold_quantized_iq'));
addpath(fullfile(root, 'matlab'));
folders = ["dump_00","field_dump_01","field_dump_02b1","field_dump_02parking","field_dump_02stairs"];
operators = ["lgu","skt","kt"]; cfg = nrssb.default_config();
wins = struct('Folder', {}, 'Op', {}, 'Win', {}, 'Seg', {}, 'W', {}, 'Profile', {});
for folder = folders
    for op = operators
        capDir = fullfile(projectRoot, 'NRdump', folder);
        if ~isfile(fullfile(capDir, op + "_40ms.dat")), continue; end
        cap = tqiq.load_capture(op, capDir);
        nWin = round(0.020*cap.Profile.SampleRate);
        for win = 1:floor(numel(cap.IQ)/nWin)
            iq = cap.IQ((win-1)*nWin + (1:nWin));
            w = dlce.analyze_window(iq, cap.Profile, cfg);
            if ~(w.Success && w.IBarLockedByCRC && w.EstSNRdB >= opts.MinNativeSNRdB), continue; end
            p = cap.Profile; fs = p.SampleRate; nfft = p.Nfft;
            ofdmInfo = nrOFDMInfo(p.NumSSBPRB, p.SCSkHz, 'Nfft', nfft, 'SampleRate', fs, 'CyclicPrefix', 'normal');
            cp = ofdmInfo.CyclicPrefixLengths(3); L = 4*(nfft+cp);
            n0 = (w.StartSample-1) + (0:L-1).';
            seg = iq(w.StartSample:(w.StartSample+L-1)) .* exp(-1i*2*pi*(p.SSBCenterFrequencyHz-p.CarrierFrequencyHz)*n0/fs);
            g0 = nrssb.core_extract_ssb_grid(seg, 1, w.CFOHz, p, ofdmInfo, cp);
            rel = norm(g0(:) - w.Grid(:))/norm(w.Grid(:));
            assert(rel < 1e-9, 'Segment extraction mismatch (%.2e) for %s/%s', rel, folder, op);
            k = numel(wins)+1;
            wins(k) = struct('Folder', folder, 'Op', op, 'Win', win, 'Seg', seg, 'W', w, 'Profile', p); %#ok<AGROW>
            fprintf('window %-22s %-3s W%d native SNR %.1f dB pci=%d ibar=%d\n', folder, op, win, w.EstSNRdB, w.PCI, w.IBar);
        end
    end
end
snr = opts.SNRdB(:).'; nW = numel(wins);
rx = {}; meta = struct('pci',[],'ibar',[],'nvb',[],'snr',[],'op',[],'fold',[],'win',[],'mib',[],'snrEmp',[]);
rs = RandStream('mt19937ar', 'Seed', opts.Seed);
opId = containers.Map({'lgu','skt','kt'}, {1,2,3});
for sIdx = 1:numel(snr)
    eligible = find(arrayfun(@(w) snr(sIdx) <= w.W.EstSNRdB - 1.0, wins));
    if isempty(eligible), continue; end
    reps = min(opts.MaxRepeats, ceil(opts.TargetTrials/numel(eligible)));
    for wi = eligible
        w = wins(wi).W; p = wins(wi).Profile;
        ofdmInfo = nrOFDMInfo(p.NumSSBPRB, p.SCSkHz, 'Nfft', p.Nfft, 'SampleRate', p.SampleRate, 'CyclicPrefix', 'normal');
        cp = ofdmInfo.CyclicPrefixLengths(3);
        idx = nrPBCHDMRSIndices(w.PCI); pls = w.Grid(idx)./nrPBCHDMRS(w.PCI, w.IBar);
        psig = max(mean(abs(pls).^2) - w.NV, eps);
        nadd = psig/10^(snr(sIdx)/10) - w.NV;
        if nadd <= 0, continue; end
        for r = 1:reps
            noise = sqrt(nadd/p.Nfft) * complex(randn(rs, numel(wins(wi).Seg), 1), randn(rs, numel(wins(wi).Seg), 1))/sqrt(2);
            grid = nrssb.core_extract_ssb_grid(wins(wi).Seg + noise, 1, w.CFOHz, p, ofdmInfo, cp);
            nvb = dlce.blind_noise_variance(grid, w.PCI, w.IBar);
            pl2 = grid(idx)./nrPBCHDMRS(w.PCI, w.IBar);
            rx{end+1} = single(grid); %#ok<AGROW>
            meta.pci(end+1,1) = w.PCI; meta.ibar(end+1,1) = w.IBar; meta.nvb(end+1,1) = nvb;
            meta.snr(end+1,1) = snr(sIdx); meta.op(end+1,1) = opId(char(wins(wi).Op));
            meta.fold(end+1,1) = find(folders == wins(wi).Folder); meta.win(end+1,1) = wins(wi).Win;
            meta.mib(:,end+1) = w.MIB(:);
            meta.snrEmp(end+1,1) = 10*log10(max(mean(abs(pl2).^2) - nvb, eps)/nvb);
        end
    end
end
N = numel(rx);
fprintf('build_real_dump_snr_dataset: %d noisy windows from %d clean windows\n', N, nW);
for sIdx = 1:numel(snr)
    m = meta.snr == snr(sIdx);
    fprintf('  target %+3d dB: %3d trials, empirical DM-RS SNR mean %.2f dB (offset %+.2f)\n', ...
        snr(sIdx), nnz(m), mean(meta.snrEmp(m)), mean(meta.snrEmp(m)) - snr(sIdx));
end
if isfile(outPath), delete(outPath); end
if ~isfolder(fileparts(outPath)), mkdir(fileparts(outPath)); end
dlce.h5_put(outPath, '/rx', cat(3, rx{:}));
dlce.h5_put(outPath, '/pci', meta.pci); dlce.h5_put(outPath, '/ibar', meta.ibar);
dlce.h5_put(outPath, '/nv_blind', meta.nvb); dlce.h5_put(outPath, '/snr_db', meta.snr);
dlce.h5_put(outPath, '/snr_emp_db', meta.snrEmp); dlce.h5_put(outPath, '/operator_id', meta.op);
dlce.h5_put(outPath, '/folder_id', meta.fold); dlce.h5_put(outPath, '/window_id', meta.win);
dlce.h5_put(outPath, '/mib', meta.mib);
end
