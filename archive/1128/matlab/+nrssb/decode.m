function decoded = decode(observation, estimator, frequencyNoiseVariance, ...
        profile, config)
%DECODE Estimate PBCH channels and perform soft PBCH/BCH decoding.

if nargin < 5 || isempty(config)
    config = nrssb.default_config();
end
if ~(ischar(estimator) || (isstring(estimator) && isscalar(estimator)))
    error('nrssb:InvalidEstimatorName', ...
        'Estimator must be a character vector or string scalar.');
end
estimator = strtrim(string(estimator));
validEstimators = ["LS + interpolation", "LS + FIR", ...
    "LMMSE", "DFT/IDFT"];
if ~any(estimator == validEstimators)
    error('nrssb:UnknownEstimator', ...
        'Unsupported estimator "%s".', estimator);
end
validateattributes(frequencyNoiseVariance, {'numeric'}, ...
    {'real', 'finite', 'scalar', 'nonnegative'}, ...
    mfilename, 'frequencyNoiseVariance');
validateattributes(profile, {'struct'}, {'scalar'}, mfilename, 'profile');
validateattributes(observation, {'struct'}, {'scalar'}, mfilename, 'observation');

decoded = struct('Success', false, 'CRC', 1, 'PCI', -1, ...
    'SSBIndex', -1, 'MIB', zeros(24, 1), ...
    'ReceivedPBCH', complex(zeros(0, 1)), ...
    'EqualizedPBCH', complex(zeros(0, 1)));
if ~isfield(observation, 'Success') || ~observation.Success
    return;
end
requiredObservation = {'Grid', 'PCI', 'SSBIndexCandidates'};
for fieldIndex = 1:numel(requiredObservation)
    if ~isfield(observation, requiredObservation{fieldIndex})
        error('nrssb:InvalidObservation', ...
            'Observation is missing required field "%s".', ...
            requiredObservation{fieldIndex});
    end
end
if ~isequal(size(observation.Grid), [240 4]) || ...
        any(~isfinite(observation.Grid(:)))
    error('nrssb:InvalidObservation', ...
        'A successful observation must contain a finite 240-by-4 grid.');
end
cellIdentity = double(observation.PCI);
if ~isscalar(cellIdentity) || ~isfinite(cellIdentity) || ...
        cellIdentity ~= floor(cellIdentity) || cellIdentity < 0 || ...
        cellIdentity > 1007
    error('nrssb:InvalidObservation', 'Observation PCI is invalid.');
end

candidates = double(observation.SSBIndexCandidates(:).');
if isempty(candidates) || any(~isfinite(candidates)) || ...
        any(candidates ~= floor(candidates)) || ...
        any(candidates < 0 | candidates > 7) || ...
        numel(unique(candidates)) ~= numel(candidates)
    error('nrssb:InvalidObservation', ...
        'SSB index hypotheses must be unique integers from 0 through 7.');
end

pbchIndices = nrPBCHIndices(cellIdentity);
receivedPBCH = observation.Grid(pbchIndices);
decoded.ReceivedPBCH = complex(double(receivedPBCH(:)));
listLength = 8;
if isfield(config, 'ListLength') && ~isempty(config.ListLength)
    listLength = double(config.ListLength);
end
validateattributes(listLength, {'numeric'}, ...
    {'real', 'finite', 'scalar', 'integer', 'positive'}, ...
    mfilename, 'config.ListLength');

decoded.PCI = cellIdentity;
decoded.SSBIndex = candidates(1);
for candidatePosition = 1:numel(candidates)
    ibar = candidates(candidatePosition);
    channelEstimate = nrssb.estimate(observation.Grid, cellIdentity, ...
        ibar, estimator, double(frequencyNoiseVariance), config);
    if ~isequal(size(channelEstimate), [240 4]) || ...
            any(~isfinite(channelEstimate(:)))
        error('nrssb:InvalidChannelEstimate', ...
            'The shared estimator must return a finite 240-by-4 grid.');
    end

    channelAtPBCH = channelEstimate(pbchIndices);
    [equalizedPBCH, csi] = nrEqualizeMMSE( ...
        reshape(receivedPBCH, [], 1, 1), ...
        reshape(channelAtPBCH, [], 1, 1), ...
        double(frequencyNoiseVariance));
    decoded.EqualizedPBCH = complex(double(equalizedPBCH(:)));
    scrambledSoftBits = nrPBCHDecode(equalizedPBCH(:), cellIdentity, ...
        ibar, double(frequencyNoiseVariance));

    % PBCH QPSK emits two consecutive LLRs per symbol; apply each symbol's
    % equalizer reliability to those two LLRs before BCH decoding.
    softBits = scrambledSoftBits(:) .* repelem(double(csi(:)), 2);
    [~, crcError, mib] = nrBCHDecode(softBits, listLength, ...
        double(profile.Lmax), cellIdentity);

    decoded.SSBIndex = ibar;
    decoded.MIB = double(mib(:));
    decoded.CRC = double(crcError);
    decoded.Success = (decoded.CRC == 0);
    if decoded.Success
        return;
    end
end
end
