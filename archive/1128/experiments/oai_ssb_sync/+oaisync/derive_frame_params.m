function fp = derive_frame_params(profile)
%DERIVE_FRAME_PARAMS Derive OAI NR_DL_FRAME_PARMS fields from an nrssb profile.

nRbDl = double(profile.NumPRB);
mu = round(log2(double(profile.SCSkHz) / 15));
nfft = 512;
while nfft < nRbDl * 12
    nfft = nfft * 2;
end
if isfield(profile, 'Nfft') && ~isempty(profile.Nfft)
    nfft = double(profile.Nfft);
end

sampleRate = nfft * 15000 * (2 ^ mu);
if isfield(profile, 'SampleRate') && ~isempty(profile.SampleRate)
    sampleRate = double(profile.SampleRate);
end

fp = struct();
fp.mu = mu;
fp.scs_hz = 15000 * (2 ^ mu);
fp.N_RB_DL = nRbDl;
fp.N_FFT = nfft;
fp.sampling_rate = sampleRate;
fp.nbins = nRbDl * 12;
fp.first_carrier_offset = nfft - (nRbDl * 12 / 2);
fp.nb_prefix_samples = nfft * 9 / 128;
fp.nb_prefix_samples0 = nfft * (9 + 2 ^ mu) / 128;
fp.ssb_start_subcarrier = double(profile.SSBSubcarrierOffset);
fp.Lmax = double(profile.Lmax);
fp.dl_CarrierFreq = double(profile.CarrierFrequencyHz);
end
