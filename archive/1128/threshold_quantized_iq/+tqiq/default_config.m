function config = default_config(mode)
%DEFAULT_CONFIG Settings for quantization of recorded, unmodified RF IQ.
arguments
    mode (1,1) string {mustBeMember(mode,["baseline","quick","sweep","compare"])} = "quick"
end
experimentRoot = fileparts(fileparts(mfilename('fullpath')));
projectRoot = fileparts(fileparts(experimentRoot));
config = struct();
config.Mode = mode;
config.Operators = "kt";
config.WindowDurationMs = 20;
config.ThresholdTypes = "fixed";
config.Thresholds = [-0.02 -0.01 0 0.01 0.02];
config.MADMultipliers = [-2 -1 0 1 2];
config.Estimator = "LS + interpolation";
config.OutputDirectory = fullfile(projectRoot,'results','threshold_quantized_iq');
config.SaveResults = true;
config.MakePlots = true;
config.FigureVisible = "off";
if mode == "sweep"
    config.Thresholds = (-20:2:20) / 1000;
    config.MADMultipliers = (-12:1:12) / 4;
elseif mode == "compare"
    config.Operators = ["kt","skt","lgu"];
    config.ThresholdTypes = ["fixed","mad"];
    config.Thresholds = (-20:2:20) / 1000;
    config.MADMultipliers = (-12:1:12) / 4;
end
end
