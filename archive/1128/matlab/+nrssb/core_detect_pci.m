function [pci, score] = core_detect_pci(ssbGrid, nid2)
%CORE_DETECT_PCI Search all NID1 SSS sequences for a known PSS identity.

persistent sssCodebooks
if isempty(sssCodebooks)
    sssCodebooks = cell(3, 1);
end

sssSubscripts = nrSSSIndices('IndexStyle', 'subscript');
sssRows = double(sssSubscripts(:, 1));
observedSSS = ssbGrid(sssRows, 3);

codebookIndex = nid2 + 1;
if isempty(sssCodebooks{codebookIndex})
    sssCodebook = complex(zeros(numel(sssRows), 336));
    for nid1 = 0:335
        sssCodebook(:, nid1 + 1) = nrSSS(3 * nid1 + nid2);
    end
    sssCodebooks{codebookIndex} = sssCodebook;
end
sssCodebook = sssCodebooks{codebookIndex};
matched = sssCodebook' * observedSSS;
denominator = max(sqrt(size(sssCodebook, 1)) * norm(observedSSS), eps);
[score, bestNID1] = max(abs(matched) / denominator);
pci = 3 * (bestNID1 - 1) + nid2;
end
