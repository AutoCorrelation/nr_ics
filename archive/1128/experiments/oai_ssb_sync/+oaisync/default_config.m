function config = default_config()
%DEFAULT_CONFIG Return default configuration for OAI-style SSB sync & eval.

oaiRoot = fileparts(fileparts(mfilename('fullpath')));
projectRoot = fileparts(fileparts(oaiRoot));

config = struct();
% Experiment & channel settings (compatible with nrssb.apply_channel / decode)
config.Operator = "lgu";
config.SNRdB = -15:3:15;
config.TrialsPerSNR = 100;
config.Seed = 20261128;
config.ChannelModels = ["AWGN", "TDL-B", "CDL-B"];
config.Estimators = ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"];
config.DelaySpread = 100e-9;
config.MaximumDopplerShift = 5;
config.ListLength = 8;
config.FIRLength = 9;
config.DFTDelaySpreadMultiplier = 5;

% OAI pre-CE sync parameters (matching OAI nr_ssb_search_params_t / NR_DL_FRAME_PARMS)
config.InitialFOHz = 0;
config.PSSStep = 4;
config.PSSThreshold = 5.0;          % OAI PSS_THRESHOLD = 5
config.SSSMetricFloor = 3.0;        % OAI SSS_METRIC_FLOOR_NR = 3
config.OFDMOffsetDivisor = 8;       % 1/8 CP back-off
config.EstimateFFO = true;          % fo_flag
config.ApplyFreqOffset = true;      % apply_freq_offset
config.CompensateSSSResidualFO = false; % OAI baseline does not re-compensate before PBCH
config.ApplySymbolRotation = false; % Enable only when waveform includes RF carrier phase rotation
config.TargetNIDCell = -1;          % -1 = blind full search

% Output settings
config.OutputDirectory = fullfile(projectRoot, 'results', 'oai_ssb_sync');
config.SaveResults = true;
config.MakePlots = true;
config.FigureVisible = "off";
end
