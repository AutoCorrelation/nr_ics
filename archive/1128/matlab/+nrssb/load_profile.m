function profile = load_profile(operator, captureDirectory)
%LOAD_PROFILE Load capture-derived parameters for one supported operator.

if nargin < 2
    captureDirectory = "";
end
if ~(ischar(operator) || (isstring(operator) && isscalar(operator)))
    error('nrssb:InvalidOperator', ...
        'Operator must be a character vector or string scalar.');
end

operatorKey = regexprep(lower(strtrim(char(string(operator)))), ...
    '[^a-z0-9]', '');
switch operatorKey
    case {'lgu', 'lguplus'}
        operatorName = 'lgu';
    case {'skt', 'sktelecom'}
        operatorName = 'skt';
    case 'kt'
        operatorName = 'kt';
    otherwise
        error('nrssb:UnsupportedOperator', ...
            'Supported operators are LG U+, SKT, and KT.');
end

packageDirectory = fileparts(mfilename('fullpath'));
matlabDirectory = fileparts(packageDirectory);
projectRoot = fileparts(matlabDirectory);
if strlength(string(captureDirectory)) > 0
    jsonPath = fullfile(char(string(captureDirectory)), [operatorName '_40ms.json']);
else
    jsonPath = fullfile(projectRoot, 'NRdump', [operatorName '_40ms.json']);
    if ~isfile(jsonPath)
        jsonPath = fullfile(projectRoot, 'NRdump', 'dump_00', [operatorName '_40ms.json']);
    end
end
if ~isfile(jsonPath)
    error('nrssb:MissingProfile', ...
        'Capture profile JSON was not found: %s', jsonPath);
end

metadata = jsondecode(fileread(jsonPath));
requiredRootFields = {'center_freq_hz', 'point_a_hz', 'sample_rate_hz', ...
    'num_prb', 'scs_khz', 'fft_size', 'sync_parameters'};
for fieldIndex = 1:numel(requiredRootFields)
    if ~isfield(metadata, requiredRootFields{fieldIndex})
        error('nrssb:InvalidProfile', ...
            'Profile JSON is missing required field "%s".', ...
            requiredRootFields{fieldIndex});
    end
end

sync = metadata.sync_parameters;
requiredSyncFields = {'target_pci', 'ssb_index', 'ssb_pattern', ...
    'detected_ssb_sc_offset', 'ssb_center_freq_hz', 'ssb_num_prb'};
for fieldIndex = 1:numel(requiredSyncFields)
    if ~isfield(sync, requiredSyncFields{fieldIndex})
        error('nrssb:InvalidProfile', ...
            'Profile JSON is missing synchronization field "%s".', ...
            requiredSyncFields{fieldIndex});
    end
end

profile = struct();
profile.Operator = string(operatorName);
profile.OperatorName = string(metadata.operator);
profile.PCI = double(sync.target_pci);
profile.SSBIndex = double(sync.ssb_index);
profile.SCSkHz = double(metadata.scs_khz);
profile.SampleRate = double(metadata.sample_rate_hz);
profile.Nfft = double(metadata.fft_size);
profile.SSBPattern = string(sync.ssb_pattern);
profile.Lmax = 8;
profile.CarrierFrequencyHz = double(metadata.center_freq_hz);
profile.PointAFrequencyHz = double(metadata.point_a_hz);
profile.SSBCenterFrequencyHz = double(sync.ssb_center_freq_hz);
profile.SSBSubcarrierOffset = double(sync.detected_ssb_sc_offset);
profile.NumPRB = double(metadata.num_prb);
profile.NumSSBPRB = double(sync.ssb_num_prb);
profile.CyclicPrefix = "normal";
profile.Metadata = metadata;

% For FR1 with 30 kHz common SCS, KSSB is expressed in 15 kHz units.
% Remove whole 360 kHz common resource blocks from the captured SSB offset.
ssbLowerEdgeOffsetHz = profile.SSBCenterFrequencyHz - ...
    profile.PointAFrequencyHz - (profile.NumSSBPRB * 12 / 2) * ...
    profile.SCSkHz * 1e3;
if abs(ssbLowerEdgeOffsetHz - profile.SSBSubcarrierOffset * ...
        profile.SCSkHz * 1e3) > 15e3
    error('nrssb:InvalidProfile', ...
        'The capture SSB frequency and subcarrier offset are inconsistent.');
end
profile.Kssb = round(mod(ssbLowerEdgeOffsetHz, 12 * 30e3) / 15e3);

if profile.SCSkHz ~= 30 || profile.SampleRate ~= 30.72e6 || ...
        profile.Nfft ~= 1024 || profile.Lmax ~= 8 || ...
        ~strcmpi(profile.SSBPattern, "Case C")
    error('nrssb:UnsupportedProfile', ...
        'Only 30 kHz, 30.72 MHz, 1024-point Case C profiles are supported.');
end
if profile.NumPRB * 12 > profile.Nfft || ...
        profile.SSBSubcarrierOffset < 0 || ...
        profile.SSBSubcarrierOffset + 240 > profile.NumPRB * 12
    error('nrssb:InvalidProfile', ...
        'The profile SSB frequency allocation does not fit the carrier grid.');
end
if profile.PCI < 0 || profile.PCI > 1007 || ...
        profile.PCI ~= floor(profile.PCI) || profile.SSBIndex < 0 || ...
        profile.SSBIndex >= profile.Lmax || ...
        profile.SSBIndex ~= floor(profile.SSBIndex)
    error('nrssb:InvalidProfile', ...
        'The profile PCI or SSB index is outside the supported range.');
end
end
