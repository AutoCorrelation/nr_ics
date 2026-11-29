function [success, nid1, nidCell, freqOffsetSSS, bestMetricNorm] = sss_detect( ...
    rxdataF_ssb, nid2, dPss, fp, config)
%SSS_DETECT OAI SSS detection with PSS channel equalization and 15-phase search.

persistent x0Seq x1Seq sssTables
if isempty(x0Seq)
    x0 = zeros(127, 1); x1 = zeros(127, 1);
    x0(1:7) = [1; 0; 0; 0; 0; 0; 0];
    x1(1:7) = [1; 0; 0; 0; 0; 0; 0];
    for idx = 1:120
        x0(idx + 7) = mod(x0(idx + 4) + x0(idx), 2);
        x1(idx + 7) = mod(x1(idx + 1) + x1(idx), 2);
    end
    x0Seq = x0; x1Seq = x1;
    sssTables = cell(3, 1);
end

cbIdx = nid2 + 1;
if isempty(sssTables{cbIdx})
    tbl = zeros(127, 336);
    n = (0:126).';
    for id1 = 0:335
        m0 = 15 * floor(id1 / 112) + 5 * nid2;
        m1 = mod(id1, 112);
        tbl(:, id1 + 1) = (1 - 2 * x0Seq(mod(n + m0, 127) + 1)) .* ...
            (1 - 2 * x1Seq(mod(n + m1, 127) + 1));
    end
    sssTables{cbIdx} = tbl;
end
dSssAll = sssTables{cbIdx}; % [127 x 336]

kStart = fp.ssb_start_subcarrier + 56 + 1; % 1-based
kIdx = kStart:(kStart + 126);
nbAntRx = size(rxdataF_ssb, 2);

% PSS channel estimation + MRC equalization of SSS
sssComp = complex(zeros(127, 1));
dPssCol = dPss(:, nid2 + 1);
for a = 1:nbAntRx
    pssExt = squeeze(rxdataF_ssb(1, a, kIdx));
    sssExt = squeeze(rxdataF_ssb(3, a, kIdx));
    hPssConj = conj(pssExt) .* dPssCol;
    sssComp = sssComp + sssExt .* hPssConj;
end

basePower = max(sqrt(sum(abs(sssComp).^2)), eps);
phaseToTry = [0, 2, -2, 4, -4, 6, -6, 8, -8, 10, -10, 12, -12, 14, -14];

bestMetricNorm = -Inf;
bestId1 = -1;
for p = phaseToTry
    ang = (pi / 3 / 15) * p;
    rot = exp(1j * ang);
    rotatedReal = real(rot * sssComp); % [127 x 1]
    metrics = (dSssAll.' * rotatedReal) / basePower; % [336 x 1]
    [mx, idx] = max(metrics);
    if mx > bestMetricNorm
        bestMetricNorm = mx;
        bestId1 = idx - 1;
    end
    if bestMetricNorm >= config.SSSMetricFloor
        break;
    end
end

success = (bestMetricNorm >= config.SSSMetricFloor) && (bestId1 >= 0);
if success
    nid1 = bestId1;
    nidCell = nid2 + 3 * nid1;
    sigSum = sum(dSssAll(:, nid1 + 1) .* sssComp);
    freqOffsetSSS = fp.scs_hz * atan2(imag(sigSum), real(sigSum)) / (4.3 * pi);
else
    nid1 = -1;
    nidCell = -1;
    freqOffsetSSS = 0;
end
end
