function [output, stats] = quantize_iq(iq, mode, thresholdValue, thresholdType)
%QUANTIZE_IQ Apply a binary threshold decision independently to I and Q.
arguments
    iq (:,1) double {mustBeFinite,mustBeNonempty}
    mode (1,1) string {mustBeMember(mode,["none","hard_decision"])}
    thresholdValue (1,1) double {mustBeFinite,mustBeReal} = 0
    thresholdType (1,1) string {mustBeMember(thresholdType,["none","fixed","mad"])} = "fixed"
end
components = [real(iq), imag(iq)];
madAxis = median(abs(components - median(components,1)),1);
switch thresholdType
    case "none"
        threshold = [0, 0];
    case "fixed"
        threshold = [thresholdValue, thresholdValue];
    case "mad"
        threshold = thresholdValue .* madAxis;
end
switch mode
    case "none"
        encoded = components;
        threshold = [0, 0];
    case "hard_decision"
        encoded = 2*double(components >= threshold) - 1;
end
output = complex(encoded(:,1),encoded(:,2));
stats = struct('ThresholdType',thresholdType, ...
    'ThresholdValue',thresholdValue, ...
    'ThresholdI',threshold(1),'ThresholdQ',threshold(2), ...
    'MeanI',mean(components(:,1)),'MeanQ',mean(components(:,2)), ...
    'RMSI',sqrt(mean(components(:,1).^2)),'RMSQ',sqrt(mean(components(:,2).^2)), ...
    'MADI',madAxis(1),'MADQ',madAxis(2), ...
    'PositiveFractionI',mean(encoded(:,1)==1), ...
    'PositiveFractionQ',mean(encoded(:,2)==1), ...
    'ZeroFractionI',mean(encoded(:,1)==0), ...
    'ZeroFractionQ',mean(encoded(:,2)==0));
end
