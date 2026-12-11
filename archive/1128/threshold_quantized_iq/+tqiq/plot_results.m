function figureHandle = plot_results(results)
%PLOT_RESULTS Plot baseline CRC count and binary threshold sweeps.
operators = unique(results.Summary.Operator,'stable');
types = string(results.Config.ThresholdTypes(:).');
if results.Config.Mode == "baseline"
    types = strings(1,0);
end
numCols = max(2,1 + numel(types));
figureHandle = figure('Visible',results.Config.FigureVisible, ...
    'Name','Recorded IQ binary threshold experiment', ...
    'Position',[100 100 450*numCols 320*numel(operators)]);
tiledlayout(numel(operators),numCols,'TileSpacing','compact');
for operator = operators(:).'
    data = results.Summary(results.Summary.Operator==operator,:);
    baseline = data(data.Mode=="none",:);
    nexttile;
    bar(categorical(baseline.CaseID,baseline.CaseID),baseline.CRCPassCount);
    ylabel('CRC PASS windows (count)');
    title(operator + ": unquantized baseline");
    ylim([0 max(data.Attempts)+0.5]);
    yticks(0:max(data.Attempts));
    grid on;

    if isempty(types)
        nexttile;
        axis off;
        continue;
    end
    for thresholdType = types
        nexttile;
        hold on;
        quantized = data(data.Mode=="hard_decision" & ...
            data.ThresholdType==thresholdType,:);
        if ~isempty(quantized)
            [~,order] = sort(quantized.ThresholdValue);
            quantized = quantized(order,:);
            plot(quantized.ThresholdValue,quantized.CRCPassCount,'-o', ...
                'LineWidth',1.5,'MarkerSize',5, ...
                'DisplayName','CRC PASS');
            plot(quantized.ThresholdValue,quantized.TargetCRCPassCount,'--s', ...
                'LineWidth',1.2,'MarkerSize',5, ...
                'DisplayName','Target cell CRC PASS');
            xline(0,':','0','HandleVisibility','off');
            minT = min(quantized.ThresholdValue);
            maxT = max(quantized.ThresholdValue);
            if minT == maxT
                xlim([minT-0.01 maxT+0.01]);
            else
                xlim([minT maxT]);
            end
        end
        if thresholdType == "fixed"
            xlabel('Amplitude threshold T');
            title(operator + ": fixed amplitude threshold");
        else
            xlabel('MAD multiplier k (T = k * MAD)');
            title(operator + ": MAD-scaled threshold");
        end
        ylabel('CRC PASS windows (count)');
        ylim([0 max(data.Attempts)+0.5]);
        yticks(0:max(data.Attempts));
        legend('Location','best');
        grid on;
    end
end
end
