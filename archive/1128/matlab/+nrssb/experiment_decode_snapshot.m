function [decodedCellArray, crcValues] = experiment_decode_snapshot( ...
    observation, estimatorNames, frequencyNoiseVariance, profile, config)
%EXPERIMENT_DECODE_SNAPSHOT Decode each estimator for one diagnostic example.

numEstimators = numel(estimatorNames);
decodedCellArray = cell(1, numEstimators);
isSuccessfulSearch = logical(observation.Success);
crcValues = nan(1, numEstimators);
if ~isSuccessfulSearch
    crcValues = [];
end

for estimatorIndex = 1:numEstimators
    decoded = nrssb.decode(observation, estimatorNames(estimatorIndex), ...
        frequencyNoiseVariance, profile, config);
    if ~isstruct(decoded) || ~isfield(decoded, "CRC") || ...
            ~isnumeric(decoded.CRC) || ~isscalar(decoded.CRC)
        error("nrssb:experiment:InvalidDecodeResult", ...
            "nrssb.decode must return a scalar numeric CRC field.");
    end
    decodedCellArray{estimatorIndex} = decoded;
    if isSuccessfulSearch
        crcValues(estimatorIndex) = double(decoded.CRC);
    end
end
end
