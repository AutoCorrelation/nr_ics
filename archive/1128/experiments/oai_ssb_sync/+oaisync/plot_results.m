function fig = plot_results(results)
%PLOT_RESULTS Plot PSS/SSS MDR, Conditional PBCH BLER, and Overall BLER per channel.

config = results.Config;
summary = results.Summary;
channels = string(config.ChannelModels);
estimators = string(config.Estimators);
nCh = numel(channels);

lineStyles = ["-", "--", ":", "-."];
markers = ["o", "s", "^", "d"];

fig = figure('Visible', char(config.FigureVisible), 'Color', 'white', ...
    'Position', [100 100 420 * nCh 900], ...
    'Name', sprintf('OAI SSB Sync | %s | seed %d', config.Operator, config.Seed));
tl = tiledlayout(fig, 3, nCh, 'TileSpacing', 'compact', 'Padding', 'compact');

% Row 1: PSS/SSS Miss Detection Rate (%)
for cIdx = 1:nCh
    ax = nexttile(tl, cIdx);
    mask = string(summary.Channel) == channels(cIdx) & ...
        string(summary.Estimator) == estimators(1);
    rows = summary(mask, :);
    [snrs, ord] = sort(rows.SNRdB);
    plot(ax, snrs, rows.PSS_SSS_MDR_Percent(ord), '-o', 'LineWidth', 1.5, ...
        'DisplayName', 'Strict MDR (NoDet + WrongPCI)');
    hold(ax, 'on');
    plot(ax, snrs, rows.PSS_SSS_NoDetect_Percent(ord), '--s', 'LineWidth', 1.3, ...
        'DisplayName', 'Undetected Only');
    hold(ax, 'off');
    title(ax, char(channels(cIdx) + " - PSS/SSS MDR"), 'Interpreter', 'none');
    ylabel(ax, 'Miss Detection Rate (%)');
    ylim(ax, [0 100]); grid(ax, 'on');
    legend(ax, 'show', 'Location', 'best', 'Interpreter', 'none');
end

% Row 2: Conditional PBCH BLER (%) given SearchDetected
for cIdx = 1:nCh
    ax = nexttile(tl, nCh + cIdx);
    hold(ax, 'on');
    for eIdx = 1:numel(estimators)
        mask = string(summary.Channel) == channels(cIdx) & ...
            string(summary.Estimator) == estimators(eIdx);
        rows = summary(mask, :);
        [snrs, ord] = sort(rows.SNRdB);
        plot(ax, snrs, rows.Conditional_BLER_Percent(ord), ...
            'LineStyle', char(lineStyles(1 + mod(eIdx - 1, numel(lineStyles)))), ...
            'Marker', char(markers(1 + mod(eIdx - 1, numel(markers)))), ...
            'LineWidth', 1.4, 'DisplayName', char(estimators(eIdx)));
    end
    hold(ax, 'off');
    title(ax, char(channels(cIdx) + " - Conditional PBCH BLER"), 'Interpreter', 'none');
    ylabel(ax, 'Conditional BLER (%)');
    ylim(ax, [0 100]); grid(ax, 'on');
    legend(ax, 'show', 'Location', 'best', 'Interpreter', 'none');
end

% Row 3: Overall End-to-End BLER (%)
for cIdx = 1:nCh
    ax = nexttile(tl, 2 * nCh + cIdx);
    hold(ax, 'on');
    for eIdx = 1:numel(estimators)
        mask = string(summary.Channel) == channels(cIdx) & ...
            string(summary.Estimator) == estimators(eIdx);
        rows = summary(mask, :);
        [snrs, ord] = sort(rows.SNRdB);
        plot(ax, snrs, rows.Overall_BLER_Percent(ord), ...
            'LineStyle', char(lineStyles(1 + mod(eIdx - 1, numel(lineStyles)))), ...
            'Marker', char(markers(1 + mod(eIdx - 1, numel(markers)))), ...
            'LineWidth', 1.4, 'DisplayName', char(estimators(eIdx)));
    end
    hold(ax, 'off');
    title(ax, char(channels(cIdx) + " - Overall End-to-End BLER"), 'Interpreter', 'none');
    xlabel(ax, 'SNR (dB)');
    ylabel(ax, 'Overall BLER (%)');
    ylim(ax, [0 100]); grid(ax, 'on');
    legend(ax, 'show', 'Location', 'best', 'Interpreter', 'none');
end

sgtitle(fig, sprintf("OAI Pre-CE Sync: MDR vs Conditional/Overall BLER | %s | trials/SNR=%d", ...
    config.Operator, config.TrialsPerSNR), 'Interpreter', 'none');
end
