function trace = core_compute_pss_time_correlation(waveform, profile, cfoHz)
%CORE_COMPUTE_PSS_TIME_CORRELATION Measure sliding PSS symbol matches.
%   TRACE contains one normalized matched-correlation value per valid
%   zero-based input-waveform sample offset and per NID2 hypothesis. Each
%   offset denotes the CP-start sample of the PSS OFDM symbol. The reference
%   includes the cyclic prefix and is generated with nrOFDMModulate.

coordinateDefinition = ...
    "Zero-based input-waveform sample at the PSS OFDM-symbol CP start.";
trace = struct( ...
    "SampleOffsets", zeros(0, 1), ...
    "NID2Hypotheses", 0:2, ...
    "Values", zeros(0, 3), ...
    "ReferenceLengthSamples", 0, ...
    "CoordinateDefinition", coordinateDefinition, ...
    "Status", "unavailable", ...
    "Reason", "A finite receiver CFO estimate and waveform are required.");

if ~(isnumeric(waveform) && isvector(waveform) && ~isempty(waveform))
    trace.Reason = "The received waveform is empty or is not a vector.";
    return;
end
y = double(waveform(:));
if any(~isfinite(real(y))) || any(~isfinite(imag(y)))
    trace.Reason = "The received waveform contains nonfinite samples.";
    return;
end
if ~(isnumeric(cfoHz) && isreal(cfoHz) && isscalar(cfoHz) && ...
        isfinite(cfoHz))
    trace.Reason = "The receiver CFO estimate is unavailable.";
    return;
end
requiredProfileFields = {'SCSkHz', 'SampleRate', 'Nfft', ...
    'NumSSBPRB', 'SSBCenterFrequencyHz', 'CarrierFrequencyHz'};
if ~(isstruct(profile) && isscalar(profile) && ...
        all(isfield(profile, requiredProfileFields)))
    trace.Reason = "The SSB OFDM profile is incomplete.";
    return;
end

sampleRate = double(profile.SampleRate);
scsKhz = double(profile.SCSkHz);
nfft = double(profile.Nfft);
numSsbPrb = double(profile.NumSSBPRB);
% The profile places the isolated SSB inside the carrier grid. Translate
% that configured band to baseband, then remove only the CFO estimated by
% the receiver. The absolute phase reference does not change magnitudes.
ssbFrequencyOffset = double(profile.SSBCenterFrequencyHz) - ...
    double(profile.CarrierFrequencyHz);
if ~(isscalar(sampleRate) && isfinite(sampleRate) && sampleRate > 0 && ...
        isscalar(scsKhz) && isfinite(scsKhz) && scsKhz > 0 && ...
        isscalar(nfft) && isfinite(nfft) && nfft > 0 && ...
        isscalar(numSsbPrb) && isfinite(numSsbPrb) && numSsbPrb > 0 && ...
        isscalar(ssbFrequencyOffset) && isfinite(ssbFrequencyOffset))
    trace.Reason = "The SSB OFDM profile contains invalid parameters.";
    return;
end

% Normalize before frequency translation to keep the energy calculation
% finite even when callers provide unusually large finite sample values.
componentScale = max([max(abs(real(y))), max(abs(imag(y)))]);
if componentScale > 0
    y = y ./ componentScale;
end
sampleNumber = (0:(numel(y) - 1)).';
totalFrequencyOffset = ssbFrequencyOffset + double(cfoHz);
y = y .* exp(-1i * 2 * pi * totalFrequencyOffset .* ...
    sampleNumber ./ sampleRate);

ofdmInfo = nrOFDMInfo(numSsbPrb, scsKhz, ...
    "Nfft", nfft, "SampleRate", sampleRate, "CyclicPrefix", "normal");
cpLengths = double(ofdmInfo.CyclicPrefixLengths(:));
shortCpLength = min(cpLengths);
% Case C places its PSS in a short normal-CP symbol (slot symbol 2 or 8).
% Pick the first such CP for the template rather than reading transmitter
% timing metadata; both positions have the same 5G normal-CP duration.
pssSymbolPosition = find(cpLengths == shortCpLength, 1, "first");
if isempty(pssSymbolPosition) || numel(cpLengths) < 3
    trace.Reason = "The OFDM information has no normal-CP PSS symbol.";
    return;
end

pssSubscripts = nrPSSIndices("IndexStyle", "subscript");
pssRows = double(pssSubscripts(:, 1));
numSsbSubcarriers = 12 * numSsbPrb;
referenceGrid = complex(zeros(numSsbSubcarriers, numel(cpLengths)));
referenceTemplates = complex(zeros(nfft + shortCpLength, 3));
for nid2 = 0:2
    referenceGrid(:) = 0;
    referenceGrid(pssRows, pssSymbolPosition) = nrPSS(nid2);
    [referenceSlot, referenceInfo] = nrOFDMModulate( ...
        referenceGrid, scsKhz, 0, ...
        "Nfft", nfft, ...
        "SampleRate", sampleRate, ...
        "CyclicPrefix", "normal", ...
        "Windowing", 0);
    symbolLengths = double(referenceInfo.SymbolLengths(:));
    firstSample = sum(symbolLengths(1:(pssSymbolPosition - 1))) + 1;
    symbolLength = symbolLengths(pssSymbolPosition);
    referenceTemplates(:, nid2 + 1) = referenceSlot( ...
        firstSample:(firstSample + symbolLength - 1));
end

referenceLength = size(referenceTemplates, 1);
trace.ReferenceLengthSamples = referenceLength;
if numel(y) < referenceLength
    trace.Reason = "The received waveform is shorter than the PSS reference.";
    return;
end

numOffsets = numel(y) - referenceLength + 1;
trace.SampleOffsets = (0:(numOffsets - 1)).';
trace.Values = zeros(numOffsets, 3);
windowPowerPrefix = [0; cumsum(abs(y).^2)];
windowPower = windowPowerPrefix((referenceLength + 1):end) - ...
    windowPowerPrefix(1:(numel(y) - referenceLength + 1));

for nid2 = 0:2
    reference = referenceTemplates(:, nid2 + 1);
    referencePower = sum(abs(reference).^2);
    if referencePower <= 0 || ~isfinite(referencePower)
        trace = markUnavailable(trace, ...
            "The generated PSS reference has no finite energy.");
        return;
    end
    matched = conv(y, conj(flipud(reference)), "valid");
    denominator = sqrt(max(windowPower, 0) .* referencePower);
    values = zeros(numOffsets, 1);
    nonzeroWindows = denominator > 0 & isfinite(denominator);
    values(nonzeroWindows) = abs(matched(nonzeroWindows)) ./ ...
        denominator(nonzeroWindows);
    values(~isfinite(values)) = 0;
    trace.Values(:, nid2 + 1) = min(max(real(values), 0), 1);
end
trace.Status = "available";
trace.Reason = "";
end

function trace = markUnavailable(trace, reason)
trace.SampleOffsets = zeros(0, 1);
trace.Values = zeros(0, 3);
trace.Status = "unavailable";
trace.Reason = reason;
end
