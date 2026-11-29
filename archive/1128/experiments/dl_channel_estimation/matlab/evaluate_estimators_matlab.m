function T = evaluate_estimators_matlab(datasetH5, dlPredH5, outCsv, opts)
%EVALUATE_ESTIMATORS_MATLAB Exact 5G Toolbox PBCH decoding of every estimator.
%   Classical: LS + interpolation, LS + FIR, LMMSE (RMS-normalized), DFT/IDFT.
%   Perfect CSI is added when /h_true exists. DL estimates come from dlPredH5
%   (datasets <model>_real/_imag, [240 4 N]). Writes a long per-trial CSV.
arguments
    datasetH5 (1,1) string
    dlPredH5 (1,1) string = ""
    outCsv (1,1) string = "eval_trials.csv"
    opts.NoiseSource (1,1) string = "blind"   % "blind" or "true"
    opts.MetaNames (1,:) string = ["snr_db","channel_id","operator_id","folder_id","window_id","snr_emp_db"]
    opts.MaxTrials (1,1) double = Inf
end
root = fileparts(fileparts(mfilename('fullpath')));
projectRoot = fileparts(fileparts(root));
addpath(fullfile(projectRoot, 'matlab')); addpath(fullfile(root, 'matlab'));
rd = @(n) double(h5read(datasetH5, n));
names = h5names(datasetH5);
Rx = complex(rd('/rx_real'), rd('/rx_imag'));
N = min(size(Rx,3), opts.MaxTrials); Rx = Rx(:,:,1:N);
pci = rd('/pci'); pci = pci(1:N); ibar = rd('/ibar'); ibar = ibar(1:N);
if opts.NoiseSource == "true" && any(names == "nv_true"), nvv = rd('/nv_true'); else, nvv = rd('/nv_blind'); end
nvv = nvv(1:N);
hasTruth = any(names == "h_true_real");
if hasTruth, Ht = complex(rd('/h_true_real'), rd('/h_true_imag')); Ht = Ht(:,:,1:N); else, Ht = complex(zeros(240,4,N,'single')); end
hasMib = any(names == "mib"); if hasMib, Mib = rd('/mib'); Mib = Mib(:,1:N); else, Mib = zeros(24,N); end
classical = ["LS + interpolation","LS + FIR","LMMSE","DFT/IDFT"];
est = classical;
hasOracleOffline = hasTruth && all(ismember(["channel_id","delay_spread","doppler","tau","dphi","gain","nv_true"], names));
profCsv = fullfile(fileparts(char(datasetH5)), 'dump_profile.csv');
hasRealProfile = ~hasTruth && isfile(profCsv) && (any(names == "window_id") || any(names == "window_row"));
hasIdealMmse = hasOracleOffline || hasRealProfile;
if hasIdealMmse, est = [est "Ideal MMSE"]; end
if hasTruth, est = [est "Perfect CSI"]; end
dl = struct('name', {}, 'H', {});
if strlength(dlPredH5) > 0 && isfile(dlPredH5)
    pn = h5names(dlPredH5); pn = pn(endsWith(pn, "_real"));
    for k = 1:numel(pn)
        base = extractBefore(pn(k), strlength(pn(k)) - 4);
        H = complex(double(h5read(dlPredH5, "/" + base + "_real")), double(h5read(dlPredH5, "/" + base + "_imag")));
        dl(end+1) = struct('name', display_name(base), 'H', H(:,:,1:N)); %#ok<AGROW>
        est = [est dl(end).name]; %#ok<AGROW>
    end
end
E = numel(est); nC = numel(classical);
idealIdx = find(est == "Ideal MMSE", 1);
perfIdx = find(est == "Perfect CSI", 1);
covBank = struct('R_tdlb', [], 'R_cdlb', []);
mmseParams = repmat(struct('mode',"awgn",'nv',1,'ds',0,'dop',0,'tau',0,'dphi',0,'gain',1,'kCenter',121,'centered',false), N, 1);
if hasOracleOffline
    covBank = dlce.ideal_mmse_cov_bank(datasetH5);
    chV = rd('/channel_id'); dsV = rd('/delay_spread'); dopV = rd('/doppler');
    tauV = rd('/tau'); dphiV = rd('/dphi'); gainV = rd('/gain'); nvTrueV = rd('/nv_true');
    for i = 1:N
        c = chV(i);
        if c == 1, m = "awgn";
        elseif c == 2, m = "tdlb";
        elseif c == 3, m = "cdlb";
        else, m = "parametric";
        end
        mmseParams(i) = struct('mode',m,'nv',nvTrueV(i),'ds',dsV(i),'dop',dopV(i), ...
            'tau',tauV(i),'dphi',dphiV(i),'gain',gainV(i),'kCenter',121,'centered',false);
    end
elseif hasRealProfile
    pt = readtable(profCsv, 'TextType', 'string');
    foldersList = ["dump_00","field_dump_01","field_dump_02b1","field_dump_02parking","field_dump_02stairs"];
    opsList = ["lgu","skt","kt"];
    if any(names == "window_row")
        wRows = round(rd('/window_row'));
    else
        fIds = round(rd('/folder_id')); oIds = round(rd('/operator_id')); wIds = round(rd('/window_id'));
        wRows = zeros(N, 1);
        for i = 1:N
            hit = find(pt.Folder == foldersList(fIds(i)) & pt.Operator == opsList(oIds(i)) & pt.Window == wIds(i), 1);
            wRows(i) = hit;
        end
    end
    for i = 1:N
        row = pt(wRows(i), :);
        pIdx = nrPBCHDMRSIndices(pci(i));
        grid_i = Rx(:,:,i);
        s_i = max(sqrt(mean(abs(grid_i(pIdx) ./ nrPBCHDMRS(pci(i), ibar(i))).^2)), 1e-9);
        dsNs = row.DelaySpreadNs;
        if ~isfinite(dsNs) || dsNs <= 0, dsNs = 100; end
        tauEst = row.DelaySlopeSamples; if ~isfinite(tauEst), tauEst = 0; end
        dphiEst = row.SymPhaseStep; if ~isfinite(dphiEst), dphiEst = 0; end
        mmseParams(i) = struct('mode',"parametric",'nv',nvv(i),'ds',dsNs*1e-9,'dop',5, ...
            'tau',tauEst,'dphi',dphiEst,'gain',s_i,'kCenter',120.5,'centered',true);
    end
end
cfg = nrssb.default_config();
NmsePb = nan(N,E); NmseFull = nan(N,E); Crc = nan(N,E); Evm = nan(N,E); MibOk = nan(N,E);
pool = gcp; %#ok<NASGU>
pctRunOnAll(sprintf("addpath('%s'); addpath('%s');", strrep(fullfile(projectRoot,'matlab'),'\','/'), strrep(fullfile(root,'matlab'),'\','/')));
dlH = cell(1, numel(dl)); for k = 1:numel(dl), dlH{k} = dl(k).H; end
dlStart = nC + double(hasIdealMmse) + double(hasTruth);
tic;
parfor i = 1:N
    grid = Rx(:,:,i); p = pci(i); v = ibar(i); nv = nvv(i);
    pbch = nrPBCHIndices(p);
    rNmsePb = nan(1,E); rNmseFull = nan(1,E); rCrc = nan(1,E); rEvm = nan(1,E); rMib = nan(1,E);
    for e = 1:E
        if e <= nC
            Hh = dlce.classical_estimate(grid, p, v, est(e), nv, cfg);
        elseif hasIdealMmse && e == idealIdx
            Hh = dlce.ideal_mmse(grid, p, v, mmseParams(i), covBank);
        elseif hasTruth && e == perfIdx
            Hh = Ht(:,:,i);
        else
            k = e - dlStart;
            Hh = dlH{k}(:,:,i);
        end
        if hasTruth
            Htr = Ht(:,:,i);
            rNmsePb(e) = sum(abs(Hh(pbch) - Htr(pbch)).^2) / sum(abs(Htr(pbch)).^2);
            rNmseFull(e) = sum(abs(Hh(:) - Htr(:)).^2) / sum(abs(Htr(:)).^2);
        end
        [eq, csi] = nrEqualizeMMSE(reshape(grid(pbch),[],1), reshape(Hh(pbch),[],1), nv);
        llr = nrPBCHDecode(eq(:), p, v, nv);
        soft = llr(:) .* repelem(double(csi(:)), 2);
        [~, crc, mib] = nrBCHDecode(soft, 8, 8, p);
        rCrc(e) = double(crc ~= 0);   % 1 = block error
        ideal = complex(2*double(real(eq)>=0)-1, 2*double(imag(eq)>=0)-1)/sqrt(2);
        rEvm(e) = 100*sqrt(mean(abs(eq - ideal).^2));
        if hasMib, rMib(e) = double(crc == 0 && isequal(double(mib(:)), Mib(:,i))); end
    end
    NmsePb(i,:) = rNmsePb; NmseFull(i,:) = rNmseFull; Crc(i,:) = rCrc; Evm(i,:) = rEvm; MibOk(i,:) = rMib;
end
fprintf('evaluate_estimators_matlab: %d trials x %d estimators in %.1f s\n', N, E, toc);
meta = table;
for m = opts.MetaNames
    if any(names == m), v = rd("/" + m); meta.(m) = v(1:N); end
end
rows = cell(E,1);
for e = 1:E
    t = meta; t.Index = (1:N).'; t.Estimator = repmat(est(e), N, 1);
    t.NMSE_PBCH = NmsePb(:,e); t.NMSE_Full = NmseFull(:,e); t.BlockError = Crc(:,e);
    t.EVM = Evm(:,e); t.MIBMatch = MibOk(:,e); rows{e} = t;
end
T = vertcat(rows{:});
if ~isfolder(fileparts(outCsv)) && strlength(fileparts(outCsv)) > 0, mkdir(fileparts(outCsv)); end
writetable(T, outCsv, 'Encoding', 'UTF-8');
end

function n = h5names(file)
info = h5info(file); n = string({info.Datasets.Name});
end

function d = display_name(base)
switch string(base)
    case "reesnet_aware", d = "ReEsNet (Dump-Aware)";
    case "dnn_aware", d = "DNN (Dump-Aware)";
    case "lightdncnn_aware", d = "LightDnCNN (Dump-Aware)";
    case "reesnet_unaware", d = "ReEsNet (Dump-Unaware)";
    otherwise, d = string(base);
end
end
