function summary = experiment_make_summary( ...
    channelNames, estimatorNames, snrValues, trials, passCounts)
%EXPERIMENT_MAKE_SUMMARY Convert accumulated counts to the contract table.

numRows = numel(channelNames) * numel(estimatorNames) * numel(snrValues);
channelColumn = strings(numRows, 1);
estimatorColumn = strings(numRows, 1);
snrColumn = zeros(numRows, 1);
trialColumn = zeros(numRows, 1);
passColumn = zeros(numRows, 1);
rateColumn = zeros(numRows, 1);
rowIndex = 0;
for channelIndex = 1:numel(channelNames)
    for estimatorIndex = 1:numel(estimatorNames)
        for snrIndex = 1:numel(snrValues)
            rowIndex = rowIndex + 1;
            attempts = trials(channelIndex, estimatorIndex, snrIndex);
            passes = passCounts(channelIndex, estimatorIndex, snrIndex);
            channelColumn(rowIndex) = channelNames(channelIndex);
            estimatorColumn(rowIndex) = estimatorNames(estimatorIndex);
            snrColumn(rowIndex) = snrValues(snrIndex);
            trialColumn(rowIndex) = attempts;
            passColumn(rowIndex) = passes;
            rateColumn(rowIndex) = 100 * passes / attempts;
        end
    end
end
summary = table(channelColumn, estimatorColumn, snrColumn, ...
    trialColumn, passColumn, rateColumn, ...
    'VariableNames', {'Channel', 'Estimator', 'SNRdB', 'Trials', ...
    'PassCount', 'SuccessRatePercent'});
end
