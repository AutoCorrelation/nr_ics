function seed = experiment_seed(baseSeed, trialIndex, channelIndex, snrIndex, ...
    numTrials, numSnr)
%EXPERIMENT_SEED Derive reproducible, independent waveform or channel seeds.

seedSpan = double(intmax("uint32"));
if channelIndex == 0
    offset = trialIndex - 1;
else
    scenarioIndex = (channelIndex - 1) * numSnr + (snrIndex - 1);
    offset = numTrials + scenarioIndex * numTrials + trialIndex - 1;
end
seed = uint32(mod(double(baseSeed) + offset - 1, seedSpan) + 1);
end
