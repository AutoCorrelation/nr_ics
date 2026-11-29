function result = receive(iq, profile, estimator)
%RECEIVE Search independently and decode with DM-RS-derived noise estimates.
receiverConfig = nrssb.default_config();
result = struct('SearchSuccess',false,'PCI',-1,'SSBIndex',-1, ...
    'TimingOffsetSamples',NaN,'CFOHz',NaN,'CRC',NaN,'CRCPass',false, ...
    'TargetCellMatch',false,'PSSScore',NaN,'SSSScore',NaN, ...
    'NoiseVariance',NaN,'DecisionDirectedEVMPercent',NaN, ...
    'MIB',zeros(0,1));
observation = nrssb.search(iq,profile,receiverConfig);
result.SearchSuccess = observation.Success;
if ~observation.Success
    return;
end
result.PCI = observation.PCI;
result.TimingOffsetSamples = observation.TimingOffsetSamples;
result.CFOHz = observation.CFOHz;
result.PSSScore = observation.PSSScore;
result.SSSScore = observation.SSSScore;
for candidate = observation.SSBIndexCandidates(:).'
    reference = complex(zeros(240,4));
    reference(nrPBCHDMRSIndices(observation.PCI)) = ...
        nrPBCHDMRS(observation.PCI,candidate);
    [~,noiseVariance] = nrChannelEstimate(observation.Grid,reference, ...
        'AveragingWindow',[0 1]);
    noiseVariance = max(double(noiseVariance),1e-10);
    candidateObservation = observation;
    candidateObservation.SSBIndexCandidates = candidate;
    decoded = nrssb.decode(candidateObservation,estimator,noiseVariance, ...
        profile,receiverConfig);
    if isnan(result.CRC) || decoded.Success
        result.SSBIndex = decoded.SSBIndex;
        result.CRC = decoded.CRC;
        result.CRCPass = decoded.Success;
        result.NoiseVariance = noiseVariance;
        result.MIB = decoded.MIB;
        symbols = decoded.EqualizedPBCH;
        ideal = complex(2*double(real(symbols)>=0)-1, ...
            2*double(imag(symbols)>=0)-1)/sqrt(2);
        result.DecisionDirectedEVMPercent = ...
            100*sqrt(mean(abs(symbols-ideal).^2));
    end
    if decoded.Success
        break;
    end
end
% Metadata labels are used only after the receiver has made its decisions.
result.TargetCellMatch = result.PCI == profile.PCI && ...
    result.SSBIndex == profile.SSBIndex;
end
