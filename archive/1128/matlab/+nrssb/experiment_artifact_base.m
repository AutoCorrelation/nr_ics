function [basePath, outputDirectory] = experiment_artifact_base(config)
%EXPERIMENT_ARTIFACT_BASE Create a collision-free, provenance-bearing file stem.

outputDirectory = string(config.OutputDirectory);
if ~isfolder(outputDirectory)
    mkdir(outputDirectory);
end
snrLabel = sprintf("snr%g_to_%g_n%d", ...
    config.SNRdB(1), config.SNRdB(end), numel(config.SNRdB));
snrLabel = regexprep(snrLabel, "[^A-Za-z0-9_-]", "_");
stamp = char(datetime("now", "Format", "yyyyMMdd_HHmmss_SSS"));
stem = sprintf("nrssb_%s_%s_t%d_seed%d_%s", ...
    char(config.Operator), snrLabel, config.TrialsPerSNR, config.Seed, stamp);
basePath = fullfile(outputDirectory, stem);
suffix = 1;
while isfile(basePath + ".mat") || isfile(basePath + ".csv") || ...
        isfile(basePath + ".png") || ...
        experiment_has_diagnostic_collision(basePath, config.ChannelModels)
    basePath = fullfile(outputDirectory, sprintf("%s_%03d", stem, suffix));
    suffix = suffix + 1;
end
end

function hasCollision = experiment_has_diagnostic_collision(basePath, channelNames)
hasCollision = false;
for channelIndex = 1:numel(channelNames)
    channelSuffix = regexprep(string(channelNames(channelIndex)), ...
        "[^A-Za-z0-9_-]", "_");
    diagnosticBase = basePath + "_diagnostics_" + channelSuffix;
    if isfile(diagnosticBase + ".png") || isfile(diagnosticBase + ".fig")
        hasCollision = true;
        return;
    end
end
end
