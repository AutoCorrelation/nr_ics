function [bestSsbTable, ssbCandidates] = rank_pbch_dmrs(rxdataF_ssb, nidCell, fp)
%RANK_PBCH_DMRS OAI nr_pbch_dmrs_correlation hypothesis ranking.
%   Computes |sum(rxF * conj(dmrs_tx))|^2 over 144 PBCH DM-RS REs and
%   returns hypotheses sorted by metric descending.

lmax = fp.Lmax;
if lmax == 4
    nL = 4; nHf = 2;
else
    nL = 8; nHf = 1;
end

nbAntRx = size(rxdataF_ssb, 2);
kShift = mod(nidCell, 4);
mSym13 = 0:59;
mSym2 = [0:11, 48:59];
scSym13 = fp.ssb_start_subcarrier + kShift + 4 * mSym13 + 1; % 1-based (60)
scSym2 = fp.ssb_start_subcarrier + kShift + 4 * mSym2 + 1;   % 1-based (24)

nHyp = nL * nHf;
rows = repmat(struct('i_ssb', 0, 'n_hf', 0, 'metric', 0), nHyp, 1);
idx = 0;
for hf = 0:(nHf - 1)
    for l = 0:(nL - 1)
        idx = idx + 1;
        iSsb = mod(l, lmax);
        iSsb2 = iSsb + 4 * hf;
        dmrsConj = conj(nrPBCHDMRS(nidCell, iSsb2)); % [144 x 1]

        cumul = complex(0);
        for a = 1:nbAntRx
            rx1 = reshape(rxdataF_ssb(2, a, scSym13), [], 1);
            rx2 = reshape(rxdataF_ssb(3, a, scSym2), [], 1);
            rx3 = reshape(rxdataF_ssb(4, a, scSym13), [], 1);
            cumul = cumul + sum([rx1; rx2; rx3] .* dmrsConj);
        end
        rows(idx).i_ssb = iSsb;
        rows(idx).n_hf = hf;
        rows(idx).metric = abs(cumul) ^ 2;
    end
end

[~, order] = sort([rows.metric], 'descend');
rows = rows(order);
bestSsbTable = struct2table(rows);
ssbCandidates = [rows.i_ssb];
end
