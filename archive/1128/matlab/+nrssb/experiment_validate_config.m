function config = experiment_validate_config(config)
%EXPERIMENT_VALIDATE_CONFIG Merge defaults and validate experiment settings.

if ~isstruct(config) || ~isscalar(config)
    error("nrssb:experiment:InvalidConfig", ...
        "Configuration must be a scalar struct.");
end

defaults = nrssb.default_config();
knownFields = string(fieldnames(defaults));
providedFields = string(fieldnames(config));
unknownFields = setdiff(providedFields, knownFields);
if ~isempty(unknownFields)
    error("nrssb:experiment:UnknownConfigField", ...
        "Unknown configuration field(s): %s.", strjoin(unknownFields, ", "));
end
for fieldIndex = 1:numel(providedFields)
    fieldName = char(providedFields(fieldIndex));
    defaults.(fieldName) = config.(fieldName);
end
config = defaults;

config.Operator = experiment_string_scalar(config.Operator, "Operator");
config.Operator = lower(config.Operator);
if ~any(config.Operator == ["lgu", "skt", "kt"])
    error("nrssb:experiment:InvalidOperator", ...
        "Operator must be lgu, skt, or kt.");
end

if ~isnumeric(config.SNRdB) || ~isreal(config.SNRdB) || ...
        isempty(config.SNRdB) || any(~isfinite(config.SNRdB(:)))
    error("nrssb:experiment:InvalidSNR", ...
        "SNRdB must be a nonempty finite real numeric vector.");
end
config.SNRdB = double(config.SNRdB(:).');

config.TrialsPerSNR = experiment_positive_integer( ...
    config.TrialsPerSNR, "TrialsPerSNR");
config.Seed = experiment_nonnegative_integer( ...
    config.Seed, "Seed", double(intmax("uint32")));

validChannels = ["AWGN", "TDL-B", "CDL-B"];
config.ChannelModels = experiment_string_vector( ...
    config.ChannelModels, "ChannelModels");
if isempty(config.ChannelModels) || ...
        any(~ismember(config.ChannelModels, validChannels)) || ...
        numel(unique(config.ChannelModels)) ~= numel(config.ChannelModels)
    error("nrssb:experiment:InvalidChannels", ...
        "ChannelModels must be a nonempty, unique subset of AWGN, TDL-B, and CDL-B.");
end

validEstimators = ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"];
config.Estimators = experiment_string_vector( ...
    config.Estimators, "Estimators");
if isempty(config.Estimators) || ...
        any(~ismember(config.Estimators, validEstimators)) || ...
        numel(unique(config.Estimators)) ~= numel(config.Estimators)
    error("nrssb:experiment:InvalidEstimators", ...
        "Estimators must be a nonempty, unique subset of the supported names.");
end

if ~isnumeric(config.DelaySpread) || ~isscalar(config.DelaySpread) || ...
        ~isreal(config.DelaySpread) || ~isfinite(config.DelaySpread) || ...
        config.DelaySpread < 0
    error("nrssb:experiment:InvalidDelaySpread", ...
        "DelaySpread must be a nonnegative finite scalar.");
end
if ~isnumeric(config.MaximumDopplerShift) || ...
        ~isscalar(config.MaximumDopplerShift) || ...
        ~isreal(config.MaximumDopplerShift) || ...
        ~isfinite(config.MaximumDopplerShift) || config.MaximumDopplerShift < 0
    error("nrssb:experiment:InvalidDoppler", ...
        "MaximumDopplerShift must be a nonnegative finite scalar.");
end

config.ListLength = experiment_positive_integer(config.ListLength, "ListLength");
config.FIRLength = experiment_positive_integer(config.FIRLength, "FIRLength");
if ~isnumeric(config.DFTDelaySpreadMultiplier) || ...
        ~isscalar(config.DFTDelaySpreadMultiplier) || ...
        ~isreal(config.DFTDelaySpreadMultiplier) || ...
        ~isfinite(config.DFTDelaySpreadMultiplier) || ...
        config.DFTDelaySpreadMultiplier < 0
    error("nrssb:experiment:InvalidDFTDelaySpreadMultiplier", ...
        "DFTDelaySpreadMultiplier must be a nonnegative finite scalar.");
end
if ~isnumeric(config.CoarseCFOHz) || ~isreal(config.CoarseCFOHz) || ...
        isempty(config.CoarseCFOHz) || any(~isfinite(config.CoarseCFOHz(:)))
    error("nrssb:experiment:InvalidCoarseCFO", ...
        "CoarseCFOHz must be a nonempty finite real numeric vector.");
end
config.CoarseCFOHz = double(config.CoarseCFOHz(:).');

config.OutputDirectory = experiment_string_scalar( ...
    config.OutputDirectory, "OutputDirectory");
if strlength(config.OutputDirectory) == 0
    error("nrssb:experiment:InvalidOutputDirectory", ...
        "OutputDirectory must not be empty.");
end
config.SaveResults = experiment_logical_scalar(config.SaveResults, "SaveResults");
config.MakePlots = experiment_logical_scalar(config.MakePlots, "MakePlots");
config.MakeDiagnosticPlots = experiment_logical_scalar( ...
    config.MakeDiagnosticPlots, "MakeDiagnosticPlots");
config.FigureVisible = lower(experiment_string_scalar( ...
    config.FigureVisible, "FigureVisible"));
if ~any(config.FigureVisible == ["on", "off"])
    error("nrssb:experiment:InvalidFigureVisible", ...
        "FigureVisible must be on or off.");
end
end

function value = experiment_string_scalar(value, fieldName)
if ischar(value) && (isrow(value) || isempty(value))
    value = string(value);
elseif isstring(value) && isscalar(value)
else
    error("nrssb:experiment:InvalidString", ...
        "%s must be a character row vector or string scalar.", fieldName);
end
end

function value = experiment_string_vector(value, fieldName)
if ischar(value) && (isrow(value) || isempty(value))
    value = string(value);
elseif isstring(value) && (isvector(value) || isempty(value))
    value = value(:).';
else
    error("nrssb:experiment:InvalidStringVector", ...
        "%s must be a string array or character row vector.", fieldName);
end
end

function value = experiment_positive_integer(value, fieldName)
if ~isnumeric(value) || ~isscalar(value) || ~isreal(value) || ...
        ~isfinite(value) || value < 1 || fix(value) ~= value
    error("nrssb:experiment:InvalidPositiveInteger", ...
        "%s must be a positive integer scalar.", fieldName);
end
value = double(value);
end

function value = experiment_nonnegative_integer(value, fieldName, maximum)
if ~isnumeric(value) || ~isscalar(value) || ~isreal(value) || ...
        ~isfinite(value) || value < 0 || fix(value) ~= value || value > maximum
    error("nrssb:experiment:InvalidInteger", ...
        "%s must be an integer from 0 through %.0f.", fieldName, maximum);
end
value = double(value);
end

function value = experiment_logical_scalar(value, fieldName)
if islogical(value) && isscalar(value)
    return;
end
if isnumeric(value) && isreal(value) && isscalar(value) && ...
        isfinite(value) && any(value == [0 1])
    value = logical(value);
else
    error("nrssb:experiment:InvalidLogical", ...
        "%s must be a logical scalar.", fieldName);
end
end
