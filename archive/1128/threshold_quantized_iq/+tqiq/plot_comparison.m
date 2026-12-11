function figureHandle = plot_comparison(results)
%PLOT_COMPARISON Overlay operators comparing fixed amplitude vs MAD multiplier.
figureHandle = figure('Visible',results.Config.FigureVisible, ...
    'Name','Fixed amplitude vs MAD-scaled threshold comparison', ...
    'Position',[100 100 1150 480]);
operators = unique(results.Summary.Operator,'stable');
tiledlayout(1,2,'TileSpacing','compact');

panels = ["fixed","mad"];
titles = ["Fixed amplitude threshold (T)", ...
    "Axis-specific MAD multiplier (T = k * MAD)"];
xlabels = ["Amplitude threshold T","MAD multiplier k"];

for idx = 1:2
    nexttile;
    hold on;
    for op = operators(:).'
        sub = results.Summary(results.Summary.Operator==op & ...
            results.Summary.Mode=="hard_decision" & ...
            results.Summary.ThresholdType==panels(idx),:);
        if isempty(sub)
            continue;
        end
        [~,order] = sort(sub.ThresholdValue);
        sub = sub(order,:);
        plot(sub.ThresholdValue,sub.CRCPassPercent,'-o', ...
            'LineWidth',1.5,'MarkerSize',5,'DisplayName',upper(op));
    end
    xline(0,':','0','HandleVisibility','off');
    xlabel(xlabels(idx));
    ylabel('CRC PASS rate across 20 ms windows (%)');
    ylim([-5 105]);
    yticks([0 50 100]);
    title(titles(idx));
    legend('Location','best');
    grid on;
end
end
