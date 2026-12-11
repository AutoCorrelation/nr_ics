function results = run(config)
%RUN Compare deterministic receiver attempts on the same capture windows.
validateConfig(config);
cases = tqiq.make_cases(config);
rows = cell(0,1);
payloads = cell(0,1);
sources = cell(0,1);
for operator = config.Operators(:).'
    capture = tqiq.load_capture(operator);
    samplesPerWindow = round(config.WindowDurationMs*1e-3*capture.Profile.SampleRate);
    numberOfWindows = floor(numel(capture.IQ)/samplesPerWindow);
    if numberOfWindows < 1
        error('tqiq:WindowTooLong','The configured window exceeds the capture duration.');
    end
    source = rmfield(capture,{'IQ','Profile'});
    source.Operator = capture.Profile.Operator;
    source.Metadata = capture.Profile.Metadata;
    source.DroppedTailSamples = numel(capture.IQ)-numberOfWindows*samplesPerWindow;
    sources{end+1,1} = source; %#ok<AGROW>
    for windowIndex = 1:numberOfWindows
        offset = (windowIndex-1)*samplesPerWindow;
        iq = capture.IQ(offset+(1:samplesPerWindow));
        for caseIndex = 1:numel(cases)
            item = cases(caseIndex);
            [encoded,stats] = tqiq.quantize_iq( ...
                iq,item.Mode,item.ThresholdValue,item.ThresholdType);
            decoded = tqiq.receive(encoded,capture.Profile,config.Estimator);
            row = struct('Operator',operator,'Window',windowIndex, ...
                'WindowStartSample',offset,'WindowSampleCount',samplesPerWindow, ...
                'CaseID',item.CaseID,'Mode',item.Mode, ...
                'ThresholdType',item.ThresholdType, ...
                'ThresholdValue',item.ThresholdValue, ...
                'SearchSuccess',decoded.SearchSuccess,'PCI',decoded.PCI, ...
                'SSBIndex',decoded.SSBIndex,'CRC',decoded.CRC, ...
                'CRCPass',decoded.CRCPass,'TargetCellMatch',decoded.TargetCellMatch, ...
                'TimingOffsetSamples',decoded.TimingOffsetSamples, ...
                'AbsoluteTimingSample',offset+decoded.TimingOffsetSamples, ...
                'CFOHz',decoded.CFOHz,'PSSScore',decoded.PSSScore, ...
                'SSSScore',decoded.SSSScore,'NoiseVariance',decoded.NoiseVariance, ...
                'DecisionDirectedEVMPercent',decoded.DecisionDirectedEVMPercent, ...
                'MeanI',stats.MeanI,'MeanQ',stats.MeanQ, ...
                'RMSI',stats.RMSI,'RMSQ',stats.RMSQ, ...
                'MADI',stats.MADI,'MADQ',stats.MADQ, ...
                'ThresholdI',stats.ThresholdI,'ThresholdQ',stats.ThresholdQ, ...
                'PositiveFractionI',stats.PositiveFractionI, ...
                'PositiveFractionQ',stats.PositiveFractionQ, ...
                'ZeroFractionI',stats.ZeroFractionI, ...
                'ZeroFractionQ',stats.ZeroFractionQ);
            rows{end+1,1} = row; %#ok<AGROW>
            payloads{end+1,1} = decoded.MIB; %#ok<AGROW>
            fprintf('%s window %d/%d %s: search=%d PCI=%d CRC=%g\n', ...
                operator,windowIndex,numberOfWindows,item.CaseID, ...
                decoded.SearchSuccess,decoded.PCI,decoded.CRC);
        end
    end
end
trials = struct2table(vertcat(rows{:}));
summary = summarize(trials);
results = struct('Config',config,'Sources',{sources},'Trials',trials, ...
    'Summary',summary,'MIB',{payloads},'MATLABVersion',version, ...
    'CreatedUTC',string(datetime('now','TimeZone','UTC')), ...
    'ArtifactDirectory',"");
if config.SaveResults
    if ~isfolder(config.OutputDirectory)
        mkdir(config.OutputDirectory);
    end
    artifactDirectory = makeArtifactDirectory(config);
    results.ArtifactDirectory = artifactDirectory;
    save(fullfile(artifactDirectory,'results.mat'),'results');
    writetable(trials,fullfile(artifactDirectory,'trials.csv'));
    writetable(summary,fullfile(artifactDirectory,'summary.csv'));
    writeText(fullfile(artifactDirectory,'config.json'), ...
        jsonencode(config,PrettyPrint=true));
    writeText(fullfile(artifactDirectory,'sources.json'), ...
        jsonencode(sources,PrettyPrint=true));
end
if config.MakePlots
    figureHandle = tqiq.plot_results(results);
    if config.SaveResults
        exportgraphics(figureHandle, ...
            fullfile(results.ArtifactDirectory,'crc_summary.png'),'Resolution',150);
    end
    if config.FigureVisible == "off"
        close(figureHandle);
    end
    if all(ismember(["fixed","mad"],string(config.ThresholdTypes))) && ...
            config.Mode ~= "baseline"
        cmpFigure = tqiq.plot_comparison(results);
        if config.SaveResults
            exportgraphics(cmpFigure, ...
                fullfile(results.ArtifactDirectory,'comparison_summary.png'),'Resolution',150);
        end
        if config.FigureVisible == "off"
            close(cmpFigure);
        end
    end
end
end

function artifactDirectory = makeArtifactDirectory(config)
runStamp = string(datetime('now','TimeZone','UTC', ...
    'Format','yyyyMMdd_HHmmss_SSS'));
operatorTag = join(config.Operators,'-');
baseName = runStamp + "_" + operatorTag + "_" + string(config.Mode);
artifactDirectory = fullfile(config.OutputDirectory,char(baseName));
suffix = 1;
while isfolder(artifactDirectory)
    artifactDirectory = fullfile(config.OutputDirectory, ...
        sprintf('%s_%02d',char(baseName),suffix));
    suffix = suffix + 1;
end
mkdir(artifactDirectory);
artifactDirectory = string(artifactDirectory);
end

function summary = summarize(trials)
[groups,keys] = findgroups(trials(:, ...
    {'Operator','CaseID','Mode','ThresholdType','ThresholdValue'}));
summary = keys;
summary.Attempts = splitapply(@numel,trials.CRCPass,groups);
summary.SearchSuccessCount = splitapply(@sum,trials.SearchSuccess,groups);
summary.CRCPassCount = splitapply(@sum,trials.CRCPass,groups);
summary.TargetCRCPassCount = splitapply(@sum, ...
    trials.CRCPass & trials.TargetCellMatch,groups);
summary.CRCPassPercent = 100*summary.CRCPassCount./summary.Attempts;
summary.MeanThresholdI = splitapply(@mean,trials.ThresholdI,groups);
summary.MeanThresholdQ = splitapply(@mean,trials.ThresholdQ,groups);
summary.MeanPositiveFraction = splitapply(@mean, ...
    (trials.PositiveFractionI+trials.PositiveFractionQ)/2,groups);
end

function writeText(fileName,contents)
fileID = fopen(fileName,'w','n','UTF-8');
if fileID < 0
    error('tqiq:ArtifactOpenFailed','Cannot write %s.',fileName);
end
cleanup = onCleanup(@() fclose(fileID));
fprintf(fileID,'%s\n',contents);
end

function validateConfig(config)
base = tqiq.default_config();
if ~isstruct(config) || ~isscalar(config) || ...
        ~all(isfield(config,fieldnames(base)))
    error('tqiq:InvalidConfig','Use tqiq.default_config() to construct the configuration.');
end
if ~any(string(config.Mode) == ["baseline","quick","sweep","compare"])
    error('tqiq:InvalidConfig','Mode must be baseline, quick, sweep, or compare.');
end
if ~isstring(config.Operators) || isempty(config.Operators) || ...
        any(~ismember(config.Operators,["kt","skt","lgu"])) || ...
        numel(unique(config.Operators)) ~= numel(config.Operators)
    error('tqiq:InvalidConfig','Operators must be unique strings: kt, skt, lgu.');
end
validateattributes(config.WindowDurationMs,{'numeric'}, ...
    {'scalar','real','finite','positive','>=',1});
types = string(config.ThresholdTypes(:));
if isempty(types) || any(~ismember(types,["fixed","mad"])) || ...
        numel(unique(types)) ~= numel(types)
    error('tqiq:InvalidConfig','ThresholdTypes must be unique subset of fixed, mad.');
end
if any(types == "fixed")
    validateattributes(config.Thresholds,{'numeric'}, ...
        {'vector','nonempty','real','finite','>=',-1,'<=',1});
    if numel(unique(round(config.Thresholds,12))) ~= ...
            numel(config.Thresholds) || ...
            ~any(abs(config.Thresholds) <= 1e-12)
        error('tqiq:InvalidConfig', ...
            'Thresholds values must be unique and include zero.');
    end
end
if any(types == "mad")
    validateattributes(config.MADMultipliers,{'numeric'}, ...
        {'vector','nonempty','real','finite'});
    if numel(unique(round(config.MADMultipliers,12))) ~= ...
            numel(config.MADMultipliers) || ...
            ~any(abs(config.MADMultipliers) <= 1e-12)
        error('tqiq:InvalidConfig', ...
            'MADMultipliers values must be unique and include zero.');
    end
end
if ~isscalar(string(config.Estimator)) || ...
        ~ismember(string(config.Estimator),baseEstimatorNames())
    error('tqiq:InvalidConfig','Unsupported estimator.');
end
validateattributes(config.SaveResults,{'logical'},{'scalar'});
validateattributes(config.MakePlots,{'logical'},{'scalar'});
if ~isscalar(string(config.FigureVisible)) || ...
        ~ismember(string(config.FigureVisible),["on","off"])
    error('tqiq:InvalidConfig','FigureVisible must be on or off.');
end
end

function names = baseEstimatorNames()
names = ["LS + interpolation","LS + FIR","LMMSE","DFT/IDFT"];
end
