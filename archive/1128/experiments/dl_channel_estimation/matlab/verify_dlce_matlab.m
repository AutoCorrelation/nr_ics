function ok = verify_dlce_matlab()
%VERIFY_DLCE_MATLAB Self-checks for the exact-channel and noise-loading tools.
root = fileparts(fileparts(mfilename('fullpath')));
projectRoot = fileparts(fileparts(root));
addpath(fullfile(projectRoot, 'matlab')); addpath(fullfile(root, 'matlab'));
ok = true;
prof = nrssb.load_profile('lgu'); rng(3);
tx = nrssb.generate(prof, randi([0 1],24,1), 5);
slot = tx.Waveform(tx.PrefixSamples+1:end-tx.SuffixSamples);
carrier = nrCarrierConfig; carrier.SubcarrierSpacing = 30; carrier.NSizeGrid = prof.NumPRB; carrier.NSlot = tx.InitialSlot;
sc = prof.SSBSubcarrierOffset + (1:240); cols = tx.SSBStartSymbolInSlot + (1:4); act = abs(tx.SSBGrid) > 0;
for name = ["TDL-B","CDL-B"]
    for tau = [0 4 -4]
        [ch, ci, tail] = dlce.make_channel(name, 200e-9, 20, 11, prof.CarrierFrequencyHz);
        [y, pg, st] = ch([slot; zeros(tail,1)]); pf = getPathFilters(ch); off = double(ci.ChannelFilterDelay);
        Hp = nrPerfectChannelEstimate(carrier, pg, pf, off + tau, st);
        seg = [zeros(16,1); y]; seg = seg(16 + off + tau + (1:numel(slot)));
        g = nrOFDMDemodulate(seg, prof.NumPRB, 30, tx.InitialSlot, 'Nfft',1024,'SampleRate',30.72e6,'CyclicPrefixFraction',1);
        Y = g(sc, cols); H = Hp(sc, cols);
        rel = norm(Y(act) - H(act).*tx.SSBGrid(act)) / norm(Y(act));
        fprintf('perfect-channel check %s tau=%+d: relErr=%.3e\n', name, tau, rel);
        % tau>0 starts the FFT window inside the next CP (ISI-limited floor).
        ok = ok && rel < (2e-2 + 2e-2*(tau>0));
    end
end
% Noise variance calibration through the real-dump extraction path
nfft = 1024; nadd = 2.5; ofdmInfo = nrOFDMInfo(20, 30, 'Nfft', nfft, 'SampleRate', 30.72e6, 'CyclicPrefix', 'normal');
cp = ofdmInfo.CyclicPrefixLengths(3); L = 4*(nfft+cp); acc = 0; trials = 200;
rs = RandStream('mt19937ar','Seed',1);
for t = 1:trials
    nz = sqrt(nadd/nfft)*complex(randn(rs,L,1), randn(rs,L,1))/sqrt(2);
    gg = nrssb.core_extract_ssb_grid(nz, 1, 0, prof, ofdmInfo, cp); acc = acc + mean(abs(gg(:)).^2);
end
emp = acc/trials; fprintf('noise-loading grid variance: target %.3f empirical %.3f (%.1f%%)\n', nadd, emp, 100*(emp/nadd-1));
ok = ok && abs(emp/nadd - 1) < 0.1;
% Scale-normalised LMMSE vs raw at unit scale
cfg = nrssb.default_config(); pci = 508; ibar = 1;
Hs = repmat(0.8*exp(1j*(0:239).'*0.02), 1, 4); X = zeros(240,4); X(nrPBCHDMRSIndices(pci)) = nrPBCHDMRS(pci, ibar);
grid = Hs .* X; nv = 1e-3;
a = nrssb.estimate(grid, pci, ibar, "LMMSE", nv, cfg); b = dlce.classical_estimate(grid, pci, ibar, "LMMSE", nv, cfg);
fprintf('LMMSE raw vs normalised at g=1: relDiff=%.3e\n', norm(a(:)-b(:))/norm(a(:)));
ok = ok && norm(a(:)-b(:))/norm(a(:)) < 5e-3;
big = dlce.classical_estimate(50*grid, pci, ibar, "LMMSE", nv*2500, cfg);
e50 = norm(big(:) - 50*Hs(:))/norm(50*Hs(:)); fprintf('LMMSE normalised at g=50: relErr=%.3e\n', e50);
ok = ok && e50 < 0.05;
% Ideal MMSE checks (AWGN closed-form & parametric scale/phase equivariance)
H_awgn = complex(ones(240, 4)); X_awgn = zeros(240, 4); X_awgn(nrPBCHDMRSIndices(pci)) = nrPBCHDMRS(pci, ibar);
pAwgn = struct('mode',"awgn",'nv',0.1,'ds',0,'dop',0,'tau',0,'dphi',0,'gain',1,'kCenter',121,'centered',false);
H_est_awgn = dlce.ideal_mmse(H_awgn .* X_awgn, pci, ibar, pAwgn, struct());
expectedAwgn = 144 / (144 + 0.1);
ok = ok && max(abs(H_est_awgn(:) - expectedAwgn)) < 1e-12;
pParam1 = struct('mode',"parametric",'nv',nv,'ds',200e-9,'dop',20,'tau',3,'dphi',-0.8,'gain',1,'kCenter',121,'centered',false);
pParam50 = struct('mode',"parametric",'nv',nv*2500,'ds',200e-9,'dop',20,'tau',3,'dphi',-0.8,'gain',50,'kCenter',121,'centered',false);
kBin = (1:240).' - 121; ramp = exp(1i*(2*pi*kBin*3/1024 - 0.8*(0:3)));
g1 = (Hs .* ramp) .* X_awgn;
h1 = dlce.ideal_mmse(g1, pci, ibar, pParam1, struct());
h50 = dlce.ideal_mmse(50*g1, pci, ibar, pParam50, struct());
ok = ok && norm(h50(:) - 50*h1(:))/norm(50*h1(:)) < 1e-10;
fprintf('verify_dlce_matlab: %s\n', string(ok));
end

