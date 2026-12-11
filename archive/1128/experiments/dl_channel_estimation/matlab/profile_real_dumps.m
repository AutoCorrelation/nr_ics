function summary = profile_real_dumps(outDir)
%PROFILE_REAL_DUMPS Profile all NRdump windows and export the raw real-dump set.
%   Writes dump_profile.csv/json and real_dump_raw_dataset.h5 (26 windows).
if nargin < 1, outDir = fullfile(dlce_root(), '..', '..', 'results', 'dl_channel_estimation'); end
if ~isfolder(outDir), mkdir(outDir); end
projectRoot = project_root();
addpath(fullfile(projectRoot, 'matlab'));
addpath(fullfile(projectRoot, 'experiments', 'threshold_quantized_iq'));
addpath(fullfile(dlce_root(), 'matlab'));
folders = ["dump_00","field_dump_01","field_dump_02b1","field_dump_02parking","field_dump_02stairs"];
operators = ["lgu","skt","kt"];
cfg = nrssb.default_config();
rows = {}; grids = {}; refs = {};
for folder = folders
    for op = operators
        capDir = fullfile(projectRoot, 'NRdump', folder);
        if ~isfile(fullfile(capDir, op + "_40ms.dat")), continue; end
        cap = tqiq.load_capture(op, capDir);
        nWin = round(0.020 * cap.Profile.SampleRate);
        for win = 1:floor(numel(cap.IQ)/nWin)
            iq = cap.IQ((win-1)*nWin + (1:nWin));
            w = dlce.analyze_window(iq, cap.Profile, cfg);
            fprintf('%-22s %-3s W%d success=%d pci=%4d ibar=%d lockedCRC=%d snr=%6.2f rms=%7.2f\n', ...
                folder, op, win, w.Success, w.PCI, w.IBar, w.IBarLockedByCRC, w.EstSNRdB, w.RMSH);
            r = w;
            r.Folder = folder; r.Operator = op; r.Window = win;
            r.TargetPCI = cap.Profile.PCI; r.TargetSSB = cap.Profile.SSBIndex;
            rows{end+1,1} = r; %#ok<AGROW>
            if w.Success
                grids{end+1} = w.Grid; %#ok<AGROW>
                ref = zeros(144,1);
                ref(:) = nrPBCHDMRS(w.PCI, w.IBar);
                refs{end+1} = ref; %#ok<AGROW>
            end
        end
    end
end
% Table
n = numel(rows);
T = table;
T.Folder = strings(n,1); T.Operator = strings(n,1); T.Window = zeros(n,1);
fieldsNum = {'Success','PCI','IBar','IBarLockedByCRC','NV','CFOHz','StartSample','RMSH','EstSNRdB', ...
    'DelaySlopeSamples','Phase23','Phase34','SymPhaseStep','DelaySpreadNs','PeakClip','TargetPCI','TargetSSB'};
for i = 1:n
    T.Folder(i) = rows{i}.Folder; T.Operator(i) = rows{i}.Operator; T.Window(i) = rows{i}.Window;
end
for f = fieldsNum
    T.(f{1}) = cellfun(@(r) double(r.(f{1})), rows);
end
T.V = mod(T.PCI, 4);
writetable(T, fullfile(outDir, 'dump_profile.csv'), 'Encoding', 'UTF-8');
% Raw dataset (successful searches only)
ok = T.Success == 1;
H5 = fullfile(outDir, 'real_dump_raw_dataset.h5');
if isfile(H5), delete(H5); end
G = cat(3, grids{:});
dlce.h5_put(H5, '/rx', G);
dlce.h5_put(H5, '/dmrs_ref', cat(2, refs{:}));
dlce.h5_put(H5, '/pci', T.PCI(ok));
dlce.h5_put(H5, '/ibar', T.IBar(ok));
dlce.h5_put(H5, '/nv_blind', T.NV(ok));
dlce.h5_put(H5, '/ibar_locked', T.IBarLockedByCRC(ok));
dlce.h5_put(H5, '/window_row', find(ok));
opId = zeros(n,1); opId(T.Operator=="lgu")=1; opId(T.Operator=="skt")=2; opId(T.Operator=="kt")=3;
dlce.h5_put(H5, '/operator_id', opId(ok));
folderId = zeros(n,1);
for k = 1:numel(folders), folderId(T.Folder==folders(k)) = k; end
dlce.h5_put(H5, '/folder_id', folderId(ok));
dlce.h5_put(H5, '/mib_ref', cell2mat(cellfun(@(r) r.MIB(:), rows(ok).', 'UniformOutput', false)));
% Distribution summary for dump-aware training
good = ok & T.EstSNRdB > -20;
pct = @(x) struct('min', min(x), 'p10', prctile_(x,10), 'median', prctile_(x,50), 'p90', prctile_(x,90), 'max', max(x));
summary = struct();
summary.NumWindows = n; summary.NumSuccess = nnz(ok); summary.NumLockedByCRC = nnz(T.IBarLockedByCRC==1);
summary.RMSH = pct(T.RMSH(good));
summary.EstSNRdB = pct(T.EstSNRdB(good));
summary.DelaySlopeSamples = pct(T.DelaySlopeSamples(good));
summary.SymPhaseStep = pct(T.SymPhaseStep(good));
summary.DelaySpreadNs = pct(T.DelaySpreadNs(good));
summary.PeakClip = pct(T.PeakClip);
summary.SymPhaseStepByOperator = struct( ...
    'lgu', T.SymPhaseStep(good & T.Operator=="lgu").', 'skt', T.SymPhaseStep(good & T.Operator=="skt").', ...
    'kt', T.SymPhaseStep(good & T.Operator=="kt").');
fid = fopen(fullfile(outDir, 'dump_profile.json'), 'w');
fwrite(fid, jsonencode(summary, 'PrettyPrint', true)); fclose(fid);
disp(T(:, {'Folder','Operator','Window','PCI','V','IBar','IBarLockedByCRC','EstSNRdB','RMSH'}));
end

function p = prctile_(x, q)
x = sort(x(:)); n = numel(x);
if n == 0, p = NaN; return; end
pos = 1 + (n-1)*q/100; lo = floor(pos); hi = ceil(pos);
p = x(lo) + (pos - lo)*(x(hi) - x(lo));
end

function r = dlce_root()
r = fileparts(fileparts(mfilename('fullpath')));
end

function r = project_root()
r = fileparts(fileparts(dlce_root()));
end
