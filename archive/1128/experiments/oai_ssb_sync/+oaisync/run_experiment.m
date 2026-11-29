function results = run_experiment(config)
%RUN_EXPERIMENT Run OAI-sync SSB simulation and report BLER & PSS/SSS MDR separately.

if nargin < 1 || isempty(config)
    config = oaisync.default_config();
end

callerRng = rng;
rngCleanup = onCleanup(@() rng(callerRng));

profile = nrssb.load_profile(config.Operator);
channels = string(config.ChannelModels);
estimators = string(config.Estimators);
snrs = double(config.SNRdB);
nCh = numel(channels);
nEst = numel(estimators);
nSnr = numel(snrs);
nTrials = double(config.TrialsPerSNR);

% Reuse identical transmit waveforms across channels & SNRs
trialWaveforms = cell(nTrials, 1);
for t = 1:nTrials
    wSeed = nrssb.experiment_seed(config.Seed, t, 0, 0, nTrials, nSnr);
    rng(double(wSeed), 'twister');
    mib = randi([0 1], 24, 1);
    sfn = mod(t - 1, 1024);
    trialWaveforms{t} = nrssb.generate(profile, mib, sfn);
end

trialsMat = zeros(nCh, nEst, nSnr);
searchDetectedMat = zeros(nCh, nSnr);
correctPCIMat = zeros(nCh, nSnr);
wrongPCIMat = zeros(nCh, nSnr);
missNoDetectMat = zeros(nCh, nSnr);
decodeAttemptMat = zeros(nCh, nEst, nSnr);
passMat = zeros(nCh, nEst, nSnr);
passCorrectPCIMat = zeros(nCh, nEst, nSnr);

for cIdx = 1:nCh
    chName = channels(cIdx);
    for sIdx = 1:nSnr
        snrDb = snrs(sIdx);
        fprintf("OAI SSB sync: %s at %.3g dB (%d trials)...\n", chName, snrDb, nTrials);
        for t = 1:nTrials
            cSeed = nrssb.experiment_seed(config.Seed, t, cIdx, sIdx, nTrials, nSnr);
            rx = nrssb.apply_channel(trialWaveforms{t}, chName, snrDb, config, double(cSeed));
            [obs, ~] = oaisync.search(rx.Waveform, profile, config);

            trialsMat(cIdx, :, sIdx) = trialsMat(cIdx, :, sIdx) + 1;
            if ~obs.Success
                missNoDetectMat(cIdx, sIdx) = missNoDetectMat(cIdx, sIdx) + 1;
                continue;
            end

            searchDetectedMat(cIdx, sIdx) = searchDetectedMat(cIdx, sIdx) + 1;
            pciMatch = (obs.PCI == profile.PCI);
            if pciMatch
                correctPCIMat(cIdx, sIdx) = correctPCIMat(cIdx, sIdx) + 1;
            else
                wrongPCIMat(cIdx, sIdx) = wrongPCIMat(cIdx, sIdx) + 1;
            end

            for eIdx = 1:nEst
                dec = nrssb.decode(obs, estimators(eIdx), rx.FrequencyNoiseVariance, profile, config);
                decodeAttemptMat(cIdx, eIdx, sIdx) = decodeAttemptMat(cIdx, eIdx, sIdx) + 1;
                if dec.CRC == 0
                    passMat(cIdx, eIdx, sIdx) = passMat(cIdx, eIdx, sIdx) + 1;
                    if pciMatch
                        passCorrectPCIMat(cIdx, eIdx, sIdx) = passCorrectPCIMat(cIdx, eIdx, sIdx) + 1;
                    end
                end
            end
        end
    end
end

% Build summary table separating PSS/SSS MDR and PBCH BLER
nRows = nCh * nEst * nSnr;
colCh = strings(nRows, 1); colEst = strings(nRows, 1); colSnr = zeros(nRows, 1);
colTrials = zeros(nRows, 1); colDet = zeros(nRows, 1); colCorrectPCI = zeros(nRows, 1);
colWrongPCI = zeros(nRows, 1); colMissNoDet = zeros(nRows, 1);
colMdrStrict = zeros(nRows, 1); colMdrNoDet = zeros(nRows, 1);
colPass = zeros(nRows, 1); colCondBler = zeros(nRows, 1); colOverallBler = zeros(nRows, 1);

r = 0;
for cIdx = 1:nCh
    for eIdx = 1:nEst
        for sIdx = 1:nSnr
            r = r + 1;
            N = trialsMat(cIdx, eIdx, sIdx);
            nDet = searchDetectedMat(cIdx, sIdx);
            nOkPci = correctPCIMat(cIdx, sIdx);
            nWrongPci = wrongPCIMat(cIdx, sIdx);
            nNoDet = missNoDetectMat(cIdx, sIdx);
            nPass = passMat(cIdx, eIdx, sIdx);

            colCh(r) = channels(cIdx);
            colEst(r) = estimators(eIdx);
            colSnr(r) = snrs(sIdx);
            colTrials(r) = N;
            colDet(r) = nDet;
            colCorrectPCI(r) = nOkPci;
            colWrongPCI(r) = nWrongPci;
            colMissNoDet(r) = nNoDet;
            % Strict MDR includes both undetected SSB and wrong-PCI false detection
            colMdrStrict(r) = 100 * (1 - nOkPci / N);
            colMdrNoDet(r) = 100 * (nNoDet / N);
            colPass(r) = nPass;
            if nDet > 0
                colCondBler(r) = 100 * (1 - nPass / nDet);
            else
                colCondBler(r) = NaN;
            end
            colOverallBler(r) = 100 * (1 - nPass / N);
        end
    end
end

summary = table(colCh, colEst, colSnr, colTrials, colDet, colCorrectPCI, ...
    colWrongPCI, colMissNoDet, colMdrStrict, colMdrNoDet, colPass, ...
    colCondBler, colOverallBler, ...
    'VariableNames', {'Channel', 'Estimator', 'SNRdB', 'Trials', ...
    'SearchDetectedCount', 'CorrectPCICount', 'WrongPCICount', ...
    'MissNoDetectCount', 'PSS_SSS_MDR_Percent', 'PSS_SSS_NoDetect_Percent', ...
    'PassCount', 'Conditional_BLER_Percent', 'Overall_BLER_Percent'});

results = struct( ...
    'Config', config, ...
    'Profile', profile, ...
    'Summary', summary, ...
    'ArtifactPaths', struct('MAT', "", 'CSV', "", 'PNG', ""));

if config.MakePlots
    fig = oaisync.plot_results(results);
else
    fig = gobjects(0);
end

if config.SaveResults
    outDir = string(config.OutputDirectory);
    if ~isfolder(outDir), mkdir(outDir); end
    stamp = string(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    base = fullfile(outDir, "oai_ssb_sync_" + config.Operator + "_" + stamp);
    results.ArtifactPaths.CSV = base + ".csv";
    results.ArtifactPaths.MAT = base + ".mat";
    writetable(summary, results.ArtifactPaths.CSV, 'Encoding', 'UTF-8');
    if config.MakePlots && ~isempty(fig) && isgraphics(fig)
        results.ArtifactPaths.PNG = base + ".png";
        exportgraphics(fig, results.ArtifactPaths.PNG, 'Resolution', 180, 'BackgroundColor', 'white');
        if strcmpi(string(config.FigureVisible), "off")
            close(fig);
        end
    end
    save(results.ArtifactPaths.MAT, 'results', '-v7');
    fprintf("OAI SSB sync: saved artifacts to %s\n", outDir);
end
end
