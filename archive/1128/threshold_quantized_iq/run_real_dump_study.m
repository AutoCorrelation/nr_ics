function results = run_real_dump_study()
%RUN_REAL_DUMP_STUDY Evaluate 4 estimators on raw and threshold-quantized field dumps.
experimentRoot = fileparts(mfilename('fullpath'));
projectRoot = fileparts(fileparts(experimentRoot));
addpath(experimentRoot);
addpath(fullfile(projectRoot,'matlab'));

folders = ["dump_00","field_dump_01","field_dump_02b1", ...
    "field_dump_02parking","field_dump_02stairs"];
operators = ["kt","skt","lgu"];
estimators = ["LS + interpolation","LS + FIR","LMMSE","DFT/IDFT"];
thresholds = (-10:2:10) / 1000; % -0.010 : 0.002 : +0.010

receiverConfig = nrssb.default_config();
receiverConfig.FigureVisible = "off";

rows = cell(0,1);
stamp = string(datetime('now','TimeZone','UTC','Format','yyyyMMdd_HHmmss'));
outDir = fullfile(projectRoot,'results','threshold_quantized_iq', ...
    char("real_dump_4est_" + stamp));
mkdir(outDir);

for fIdx = 1:numel(folders)
    folderName = folders(fIdx);
    capDir = fullfile(projectRoot,'NRdump',folderName);
    for op = operators
        if ~isfile(fullfile(capDir,op + "_40ms.dat")) || ...
                ~isfile(fullfile(capDir,op + "_40ms.json"))
            continue;
        end
        cap = tqiq.load_capture(op, capDir);
        samplesPerWin = round(0.020 * cap.Profile.SampleRate);
        numWin = floor(numel(cap.IQ) / samplesPerWin);

        for winIdx = 1:numWin
            offset = (winIdx - 1) * samplesPerWin;
            iq = cap.IQ(offset + (1:samplesPerWin));

            % Case 0: Raw (none), plus quantized thresholds
            caseModes = ["none", repmat("hard_decision",1,numel(thresholds))];
            caseVals  = [0, thresholds];

            for cIdx = 1:numel(caseModes)
                mode = caseModes(cIdx);
                tVal = caseVals(cIdx);
                if mode == "none"
                    caseID = "raw";
                    encoded = iq;
                    posFrac = NaN;
                else
                    caseID = string(sprintf('q_t%+.4f',tVal));
                    [encoded, stats] = tqiq.quantize_iq(iq, mode, tVal, "fixed");
                    posFrac = (stats.PositiveFractionI + stats.PositiveFractionQ) / 2;
                end

                obs = nrssb.search(encoded, cap.Profile, receiverConfig);
                if obs.Success
                    nv = estimateNoiseVar(obs.Grid, obs.PCI, obs.SSBIndexCandidates(1));
                    pssScore = obs.PSSScore;
                    sssScore = obs.SSSScore;
                else
                    nv = NaN;
                    pssScore = NaN;
                    sssScore = NaN;
                end

                for est = estimators
                    if ~obs.Success
                        crc = NaN; crcPass = false; targetMatch = false;
                        ssbIdx = -1; evm = NaN;
                    else
                        dec = nrssb.decode(obs, est, nv, cap.Profile, receiverConfig);
                        crc = dec.CRC;
                        crcPass = dec.Success;
                        ssbIdx = dec.SSBIndex;
                        targetMatch = (obs.PCI == cap.Profile.PCI) && ...
                            (ssbIdx == cap.Profile.SSBIndex);
                        sym = dec.EqualizedPBCH;
                        ideal = complex(2*double(real(sym)>=0)-1, ...
                            2*double(imag(sym)>=0)-1) / sqrt(2);
                        evm = 100 * sqrt(mean(abs(sym - ideal).^2));
                    end
                    rows{end+1,1} = struct( ...
                        'Folder',folderName,'Operator',op,'Window',winIdx, ...
                        'CaseID',caseID,'Mode',mode,'Threshold',tVal, ...
                        'Estimator',est,'SearchSuccess',obs.Success, ...
                        'PCI',obs.PCI,'SSBIndex',ssbIdx, ...
                        'TargetPCI',cap.Profile.PCI,'TargetSSB',cap.Profile.SSBIndex, ...
                        'TargetCellMatch',targetMatch,'CRC',crc,'CRCPass',crcPass, ...
                        'CFOHz',obs.CFOHz,'PSSScore',pssScore,'SSSScore',sssScore, ...
                        'NoiseVariance',nv,'EVMPercent',evm, ...
                        'MeanPositiveFraction',posFrac); %#ok<AGROW>
                end
            end
        end
        fprintf('Completed %s / %s\n', folderName, op);
    end
end

trials = struct2table(vertcat(rows{:}));
writetable(trials, fullfile(outDir, 'trials_by_estimator.csv'));

[g, keys] = findgroups(trials(:,{'CaseID','Mode','Threshold','Estimator'}));
summaryOverall = keys;
summaryOverall.Attempts = splitapply(@numel, trials.CRCPass, g);
summaryOverall.SearchSuccessCount = splitapply(@sum, trials.SearchSuccess, g);
summaryOverall.CRCPassCount = splitapply(@sum, trials.CRCPass, g);
summaryOverall.TargetCRCPassCount = splitapply(@sum, ...
    trials.CRCPass & trials.TargetCellMatch, g);
summaryOverall.CRCPassPercent = 100 * summaryOverall.CRCPassCount ./ summaryOverall.Attempts;
summaryOverall.TargetCRCPassPercent = 100 * summaryOverall.TargetCRCPassCount ./ summaryOverall.Attempts;
summaryOverall.MeanEVMPercent = splitapply(@(x) mean(x,'omitnan'), trials.EVMPercent, g);
writetable(summaryOverall, fullfile(outDir, 'summary_overall.csv'));

[gf, keysF] = findgroups(trials(:,{'Folder','CaseID','Mode','Threshold','Estimator'}));
summaryByFolder = keysF;
summaryByFolder.Attempts = splitapply(@numel, trials.CRCPass, gf);
summaryByFolder.CRCPassCount = splitapply(@sum, trials.CRCPass, gf);
summaryByFolder.CRCPassPercent = 100 * summaryByFolder.CRCPassCount ./ summaryByFolder.Attempts;
summaryByFolder.MeanEVMPercent = splitapply(@(x) mean(x,'omitnan'), trials.EVMPercent, gf);
writetable(summaryByFolder, fullfile(outDir, 'summary_by_folder.csv'));

% Plot 1: Overall + per-folder CRC PASS (%) vs Threshold across 4 estimators
plotEstimatorComparison(summaryOverall, summaryByFolder, estimators, outDir);

% Plot 2: 8-panel diagnostics (matching results/matlab_ssb style) for key captures
diagTargets = { ...
    'dump_00', 'lgu', [NaN 0 0.006]; ...
    'field_dump_02stairs', 'kt', [NaN 0 0.004]; ...
    'field_dump_02stairs', 'lgu', [NaN 0 0.004]; ...
    'field_dump_02parking', 'lgu', [NaN 0 0.006]};
for dIdx = 1:size(diagTargets, 1)
    fName = string(diagTargets{dIdx,1});
    opName = string(diagTargets{dIdx,2});
    tList = diagTargets{dIdx,3};
    saveCaptureDiagnostics(projectRoot, fName, opName, tList, estimators, receiverConfig, outDir);
end

results = struct('Trials',trials,'SummaryOverall',summaryOverall, ...
    'SummaryByFolder',summaryByFolder,'OutputDirectory',string(outDir));
save(fullfile(outDir, 'results.mat'), 'results');
fprintf('All real-dump study artifacts saved to: %s\n', outDir);
end

function nv = estimateNoiseVar(grid, pci, ssbCandidate)
reference = complex(zeros(240,4));
reference(nrPBCHDMRSIndices(pci)) = nrPBCHDMRS(pci, ssbCandidate);
[~, nv] = nrChannelEstimate(grid, reference, 'AveragingWindow', [0 1]);
nv = max(double(nv), 1e-10);
end

function plotEstimatorComparison(summaryOverall, summaryByFolder, estimators, outDir)
fig = figure('Visible','off','Color','white','Position',[100 100 1400 800]);
folders = unique(summaryByFolder.Folder,'stable');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

styles = {'-o','--s',':^','-.d'};
% Tile 1: Overall across all 26 windows
nexttile; hold on;
rawRow = summaryOverall(summaryOverall.Mode=="none",:);
for eIdx = 1:numel(estimators)
    est = estimators(eIdx);
    sub = summaryOverall(summaryOverall.Mode=="hard_decision" & summaryOverall.Estimator==est,:);
    [~,ord] = sort(sub.Threshold); sub = sub(ord,:);
    plot(sub.Threshold, sub.CRCPassPercent, styles{eIdx}, 'LineWidth', 1.5, 'DisplayName', est);
end
rawEst = rawRow(rawRow.Estimator==estimators(1),:);
yline(rawEst.CRCPassPercent, '--k', sprintf('Raw (%.1f%%)', rawEst.CRCPassPercent), 'HandleVisibility','off');
xline(0, ':k', 'HandleVisibility','off');
title('All Dumps Combined (26 windows)');
xlabel('Threshold T'); ylabel('CRC PASS (%)');
ylim([-5 105]); grid on; legend('Location','best');

for fIdx = 1:numel(folders)
    nexttile; hold on;
    fName = folders(fIdx);
    fRaw = summaryByFolder(summaryByFolder.Folder==fName & summaryByFolder.Mode=="none",:);
    for eIdx = 1:numel(estimators)
        est = estimators(eIdx);
        sub = summaryByFolder(summaryByFolder.Folder==fName & ...
            summaryByFolder.Mode=="hard_decision" & summaryByFolder.Estimator==est,:);
        [~,ord] = sort(sub.Threshold); sub = sub(ord,:);
        plot(sub.Threshold, sub.CRCPassPercent, styles{eIdx}, 'LineWidth', 1.5, 'DisplayName', est);
    end
    yline(fRaw.CRCPassPercent(1), '--k', sprintf('Raw (%.1f%%)', fRaw.CRCPassPercent(1)), 'HandleVisibility','off');
    xline(0, ':k', 'HandleVisibility','off');
    title(fName + sprintf(' (%d windows)', fRaw.Attempts(1)), 'Interpreter','none');
    xlabel('Threshold T'); ylabel('CRC PASS (%)');
    ylim([-5 105]); grid on;
end
exportgraphics(fig, fullfile(outDir, 'real_dump_crc_vs_threshold_by_estimator.png'), 'Resolution', 150);
close(fig);
end

function saveCaptureDiagnostics(projectRoot, folderName, opName, tList, estimators, receiverConfig, outDir)
capDir = fullfile(projectRoot,'NRdump',folderName);
cap = tqiq.load_capture(opName, capDir);
samplesPerWin = round(0.020 * cap.Profile.SampleRate);
iq = cap.IQ(1:samplesPerWin);

for tVal = tList
    if isnan(tVal)
        wf = iq;
        tag = "raw";
        label = "Real Raw IQ";
        snrVal = Inf;
    else
        wf = tqiq.quantize_iq(iq, "hard_decision", tVal, "fixed");
        tag = string(sprintf("q_t%+.4f", tVal));
        label = sprintf("Quantized (+1/-1, T=%+.4f)", tVal);
        snrVal = tVal;
    end
    obs = nrssb.search(wf, cap.Profile, receiverConfig);
    if obs.Success
        obs.PSSTimeCorrelation = nrssb.core_compute_pss_time_correlation(wf, cap.Profile, obs.CFOHz);
        nv = estimateNoiseVar(obs.Grid, obs.PCI, obs.SSBIndexCandidates(1));
    else
        obs.PSSTimeCorrelation = nrssb.core_compute_pss_time_correlation(wf, cap.Profile, 0);
        nv = 1;
    end
    [decodedCell, ~] = nrssb.experiment_decode_snapshot(obs, estimators, nv, cap.Profile, receiverConfig);

    diagRes = struct();
    diagRes.Config = struct('Operator', folderName + "_" + opName, 'FigureVisible', "off");
    diagRes.Diagnostics.Examples = struct( ...
        'Channel', string(label), ...
        'SNRdB', snrVal, ...
        'TrialIndex', 1, ...
        'Observation', obs, ...
        'EstimatorNames', estimators, ...
        'Decodes', {decodedCell}, ...
        'FrequencyNoiseVariance', nv);
    figs = nrssb.plot_diagnostics(diagRes);
    if ~isempty(figs)
        formatCaptureDiagnosticsAxes(figs(1), decodedCell);
        pngPath = fullfile(outDir, sprintf('diag_%s_%s_%s.png', folderName, opName, tag));
        exportgraphics(figs(1), pngPath, 'Resolution', 150);
        close(figs(1));
    end
end
end

function formatCaptureDiagnosticsAxes(fig, decodedCell)
% Scale equalized QPSK constellation axes independently and clean PSS ticks.
axAll = findall(fig, 'Type', 'axes');
for a = axAll(:).'
    if string(a.Tag) == "DiagnosticPSSCorrelation"
        xticks(a, linspace(0, 600000, 7));
        xtickangle(a, 0);
    elseif any(contains(string(a.Title.String), "Equalized PBCH"))
        xlim(a, [-1.8 1.8]);
        ylim(a, [-1.8 1.8]);
    end
end
% Expand slightly if an equalized constellation has outliers beyond 1.8
eqMax = 1.8;
for k = 1:numel(decodedCell)
    if isfield(decodedCell{k},'Success') && decodedCell{k}.Success
        sym = decodedCell{k}.EqualizedPBCH;
        if ~isempty(sym)
            p95 = prctile(abs(sym), 95);
            eqMax = max(eqMax, min(4.0, 1.35 * p95));
        end
    end
end
for a = axAll(:).'
    if any(contains(string(a.Title.String), "Equalized PBCH"))
        xlim(a, [-eqMax eqMax]);
        ylim(a, [-eqMax eqMax]);
    end
end
end
