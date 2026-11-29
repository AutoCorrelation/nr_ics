function candidates = pss_search_time(rxdata, pssTime, fp, config)
%PSS_SEARCH_TIME OAI time-domain PSS sliding correlation and FFO estimation.
%   rxdata: [N_rx x rxdata_size] or [rxdata_size x 1]
%   Returns struct array sorted by peak_val descending.

if isvector(rxdata)
    rx = reshape(rxdata, 1, []);
else
    rx = rxdata;
end
[nbAntRx, rxLen] = size(rx);
nfft = fp.N_FFT;
step = config.PSSStep;
if rxLen < nfft
    candidates = struct('nid2', {}, 'sync_pos', {}, 'peak_val', {}, ...
        'avg', {}, 'pss_found', {}, 'freq_offset_pss', {});
    return;
end

starts0 = 0:step:(rxLen - nfft); % 0-based
trials = numel(starts0);
halfN = nfft / 2;

if config.TargetNIDCell >= 0
    nid2List = mod(config.TargetNIDCell, 3);
else
    nid2List = 0:2;
end

candidates = repmat(struct('nid2', 0, 'sync_pos', 0, 'peak_val', 0, ...
    'avg', 0, 'pss_found', false, 'freq_offset_pss', 0), numel(nid2List), 1);

for idx = 1:numel(nid2List)
    nid2 = nid2List(idx);
    ref = pssTime(:, nid2 + 1); % [N_FFT x 1]
    corr = zeros(1, trials);
    for a = 1:nbAntRx
        % Sliding inner product at step = PSSStep
        xc = zeros(1, trials);
        rxA = rx(a, :);
        refConj = conj(ref.');
        for t = 1:trials
            s1 = starts0(t) + 1;
            xc(t) = refConj * rxA(s1:(s1 + nfft - 1)).';
        end
        corr = corr + abs(xc).^2;
    end

    avgVal = sum(corr) / (trials * nbAntRx);
    [maxCorr, bestIdx] = max(corr);
    peakVal = maxCorr / nbAntRx;
    peakPos0 = starts0(bestIdx);
    pssFound = (peakPos0 >= fp.nb_prefix_samples) && ...
        (peakVal > config.PSSThreshold * avgVal);

    foPss = 0;
    if config.EstimateFFO && pssFound
        seg = rx(1, (peakPos0 + 1):(peakPos0 + nfft)).';
        r1 = ref(1:halfN)' * seg(1:halfN);
        r2 = ref((halfN + 1):nfft)' * seg((halfN + 1):nfft);
        cross = conj(r1) * r2;
        foPss = fp.scs_hz * atan2(imag(cross), real(cross)) / pi;
    end

    candidates(idx).nid2 = nid2;
    candidates(idx).sync_pos = peakPos0;
    candidates(idx).peak_val = peakVal;
    candidates(idx).avg = avgVal;
    candidates(idx).pss_found = pssFound;
    candidates(idx).freq_offset_pss = foPss;
end

[~, order] = sort([candidates.peak_val], 'descend');
candidates = candidates(order);
end
