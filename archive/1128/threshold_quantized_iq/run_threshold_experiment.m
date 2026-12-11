function results = run_threshold_experiment(modeOrConfig)
%RUN_THRESHOLD_EXPERIMENT Evaluate recorded IQ without impairment injection.
%   results = run_threshold_experiment("quick")
%   config = tqiq.default_config("sweep");
%   results = run_threshold_experiment(config);
if nargin == 0
    modeOrConfig = "quick";
end
experimentRoot = fileparts(mfilename('fullpath'));
projectRoot = fileparts(fileparts(experimentRoot));
addpath(experimentRoot);
addpath(fullfile(projectRoot,'matlab'));
if isstruct(modeOrConfig)
    config = modeOrConfig;
else
    config = tqiq.default_config(string(modeOrConfig));
end
results = tqiq.run(config);
disp(results.Summary);
if config.SaveResults
    fprintf('Artifacts: %s\n',results.ArtifactDirectory);
end
end
