function startSymbol = core_case_c_start_symbol(ssbIndex)
%CORE_CASE_C_START_SYMBOL Return the zero-based Case C candidate symbol.

caseCStarts = [2 8 16 22 30 36 44 50];
if ~isnumeric(ssbIndex) || ~isscalar(ssbIndex) || ...
        ~isfinite(ssbIndex) || ssbIndex ~= floor(ssbIndex) || ...
        ssbIndex < 0 || ssbIndex >= numel(caseCStarts)
    error('nrssb:InvalidSSBIndex', ...
        'Case C SSB index must be an integer from 0 through 7.');
end
startSymbol = caseCStarts(ssbIndex + 1);
end
