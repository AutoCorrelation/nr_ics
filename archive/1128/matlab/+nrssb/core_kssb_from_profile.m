function kssb = core_kssb_from_profile(profile)
%CORE_KSSB_FROM_PROFILE Derive k_SSB from captured Point A/SSB frequencies.

if isfield(profile, 'Kssb') && ~isempty(profile.Kssb)
    kssb = double(profile.Kssb);
elseif all(isfield(profile, {'PointAFrequencyHz', 'SSBCenterFrequencyHz', ...
        'NumSSBPRB', 'SCSkHz'}))
    ssbLowerEdgeOffsetHz = double(profile.SSBCenterFrequencyHz) - ...
        double(profile.PointAFrequencyHz) - ...
        (double(profile.NumSSBPRB) * 12 / 2) * ...
        double(profile.SCSkHz) * 1e3;
    if double(profile.SCSkHz) ~= 30
        error('nrssb:UnsupportedKssbSCS', ...
            'The capture-derived KSSB mapping supports 30 kHz common SCS.');
    end
    kssb = round(mod(ssbLowerEdgeOffsetHz, 12 * 30e3) / 15e3);
else
    error('nrssb:MissingKssbMetadata', ...
        'Profile must provide Kssb or Point A and SSB frequency metadata.');
end

if ~isscalar(kssb) || ~isfinite(kssb) || kssb ~= floor(kssb) || ...
        kssb < 0 || kssb > 23
    error('nrssb:InvalidKssb', ...
        'FR1 k_SSB for 30 kHz common SCS must be an integer from 0 through 23.');
end
end
