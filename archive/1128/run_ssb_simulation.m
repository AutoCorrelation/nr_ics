function results = run_ssb_simulation(mode)
%RUN_SSB_SIMULATION Run a quick smoke curve, a full run, or a custom config.

projectRoot = fileparts(mfilename("fullpath"));
addpath(fullfile(projectRoot, "matlab"));

if nargin < 1 || isempty(mode)
    mode = "quick";
end
if isstruct(mode)
    config = mode;
elseif (ischar(mode) && isrow(mode)) || (isstring(mode) && isscalar(mode))
    mode = lower(string(mode));
    switch mode
        case "quick"
            config = nrssb.default_config();
            config.SNRdB = [-10 0 10];
            config.TrialsPerSNR = 2;
        case "full"
            config = nrssb.default_config();
        otherwise
            error("nrssb:entry:InvalidMode", ...
                "Mode must be quick, full, or a configuration struct.");
    end
else
    error("nrssb:entry:InvalidMode", ...
        "Mode must be quick, full, or a configuration struct.");
end
results = nrssb.run(config);
end
