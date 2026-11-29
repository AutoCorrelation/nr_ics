function tx = generate(profile, mib, sfn)
%GENERATE Generate one standards-based, isolated Case C SS/PBCH block.
%   MIB is the caller-provided 24-bit BCCH-BCH-Message transport block.
%   nrBCH appends the SFN, half-frame, and capture-derived KSSB bits; this
%   function does not ASN.1-construct MIB fields from arbitrary payload bits.

validateattributes(mib, {'numeric', 'logical'}, ...
    {'real', 'finite', 'vector', 'numel', 24}, mfilename, 'mib');
if size(mib, 2) ~= 1
    error('nrssb:InvalidMIB', 'MIB must be a 24-by-1 binary column vector.');
end
if any(mib ~= 0 & mib ~= 1)
    error('nrssb:InvalidMIB', 'MIB entries must be binary values.');
end
validateattributes(sfn, {'numeric'}, ...
    {'real', 'finite', 'scalar', 'integer', '>=', 0, '<=', 1023}, ...
    mfilename, 'sfn');
validateattributes(profile, {'struct'}, {'scalar'}, mfilename, 'profile');
required = {'PCI', 'SSBIndex', 'Lmax', 'SCSkHz', 'SampleRate', ...
    'Nfft', 'NumPRB', 'SSBSubcarrierOffset', 'SSBPattern'};
for fieldIndex = 1:numel(required)
    if ~isfield(profile, required{fieldIndex})
        error('nrssb:InvalidProfile', ...
            'Profile is missing required field "%s".', required{fieldIndex});
    end
end
if profile.SCSkHz ~= 30 || profile.SampleRate ~= 30.72e6 || ...
        profile.Nfft ~= 1024 || profile.Lmax ~= 8 || ...
        ~strcmpi(string(profile.SSBPattern), "Case C")
    error('nrssb:UnsupportedProfile', ...
        'Generation supports only 30 kHz, 30.72 MHz, 1024-point Case C.');
end

mib = double(mib(:));
cellIdentity = double(profile.PCI);
ssbIndex = double(profile.SSBIndex);
ssbStartSymbol = nrssb.core_case_c_start_symbol(ssbIndex);
initialSlot = floor(ssbStartSymbol / 14);
localStartSymbol = mod(ssbStartSymbol, 14);
halfFrame = 0;
kssb = nrssb.core_kssb_from_profile(profile);

% Case C uses 8 candidates in a 5 ms half-frame. This isolated waveform
% places the selected block in the first half-frame, so hrf is zero. For
% Lmax=8, nrBCH takes k_SSB as idxOffset; the MIB carries its low 4 bits and
% nrBCH adds the high bit to the BCH payload.
bch = nrBCH(mib, double(sfn), halfFrame, double(profile.Lmax), ...
    kssb, cellIdentity);
pbchSymbols = nrPBCH(bch, cellIdentity, ssbIndex);

ssbGrid = complex(zeros(240, 4));
ssbGrid(nrPSSIndices(), 1) = nrPSS(mod(cellIdentity, 3));
ssbGrid(nrSSSIndices()) = nrSSS(cellIdentity);
ssbGrid(nrPBCHDMRSIndices(cellIdentity)) = ...
    nrPBCHDMRS(cellIdentity, ssbIndex);
ssbGrid(nrPBCHIndices(cellIdentity)) = pbchSymbols;

numCarrierSubcarriers = double(profile.NumPRB) * 12;
grid = complex(zeros(numCarrierSubcarriers, 14));
ssbFirstSubcarrier = double(profile.SSBSubcarrierOffset) + 1;
ssbColumns = localStartSymbol + (1:4);
grid(ssbFirstSubcarrier + (0:239), ssbColumns) = ssbGrid;

[slotWaveform, ofdmInfo] = nrOFDMModulate(grid, double(profile.SCSkHz), ...
    initialSlot, ...
    'Nfft', double(profile.Nfft), ...
    'SampleRate', double(profile.SampleRate), ...
    'CyclicPrefix', 'normal', 'Windowing', 0);

% Padding lets the receiver estimate timing without relying on frame edges.
guardSamples = 2 * max(ofdmInfo.SymbolLengths);
waveform = [complex(zeros(guardSamples, 1)); slotWaveform(:); ...
    complex(zeros(guardSamples, 1))];

tx = struct();
tx.Waveform = waveform;
tx.Grid = grid;
tx.SSBGrid = ssbGrid;
tx.MIB = mib;
tx.Profile = profile;
tx.OFDMInfo = ofdmInfo;
tx.SSBStartSymbol = ssbStartSymbol;
tx.SSBStartSymbolInSlot = localStartSymbol;
tx.InitialSlot = initialSlot;
tx.SSBSlot = initialSlot;
tx.HalfFrame = halfFrame;
tx.SFN = double(sfn);
tx.BCHIndexOffset = kssb;
tx.PrefixSamples = guardSamples;
tx.SuffixSamples = guardSamples;
end
