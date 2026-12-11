function config = default_config()
%DEFAULT_CONFIG Return the default isolated Case C SSB simulation settings.

packageDirectory = fileparts(mfilename('fullpath'));
matlabDirectory = fileparts(packageDirectory);
projectRoot = fileparts(matlabDirectory);

config = struct();
config.Operator = "lgu";
config.SNRdB = -15:5:15;
config.TrialsPerSNR = 100;
config.Seed = 20261112;
config.ChannelModels = ["AWGN", "TDL-B", "CDL-B"];
config.Estimators = ["LS + interpolation", "LS + FIR", ...
    "LMMSE", "DFT/IDFT"];
config.DelaySpread = 100e-9;
config.MaximumDopplerShift = 5;
config.ListLength = 8;
config.FIRLength = 9;
config.DFTDelaySpreadMultiplier = 5;
config.CoarseCFOHz = -15000:2500:15000;
config.OutputDirectory = fullfile(projectRoot, 'results', 'matlab_ssb');
config.SaveResults = true;
config.MakePlots = true;
config.MakeDiagnosticPlots = true;
config.FigureVisible = "on";
end
