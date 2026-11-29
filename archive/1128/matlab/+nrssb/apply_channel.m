function received = apply_channel(tx, channelName, snrDb, config, seed)
%APPLY_CHANNEL Apply AWGN, TDL-B, or CDL-B to an SSB waveform.
%   SNR is the transmit-reference per-subcarrier Es/N0 for unit-energy
%   resource-grid symbols. The same analytic noise variance is used for all
%   channel models; fading realizations are never power-normalized.

arguments
    tx
    channelName
    snrDb (1,1) double {mustBeReal,mustBeFinite}
    config (1,1) struct
    seed (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite}
end

name = normalize_channel_name(channelName);
[waveform, profile, ofdmInfo] = unpack_transmit(tx, config);
nfft = resolve_nfft(ofdmInfo, profile, config);
sampleRate = resolve_sample_rate(ofdmInfo, profile, config);

if nfft <= 0 || sampleRate <= 0
    error('nrssb:apply_channel:InvalidOFDMConfiguration', ...
        'The transmit input must provide a positive Nfft and sample rate.');
end

snrLinear = 10.^(double(snrDb) / 10);
frequencyNoiseVariance = 1 / snrLinear;
timeNoiseVariance = frequencyNoiseVariance / nfft;
if ~isfinite(frequencyNoiseVariance) || ~isfinite(timeNoiseVariance)
    error('nrssb:apply_channel:InvalidSNR', ...
        'SNR produces a nonfinite simulation noise variance.');
end

delaySpread = config_value(config, 'DelaySpread', 100e-9);
maximumDopplerShift = config_value(config, 'MaximumDopplerShift', 5);
validateattributes(delaySpread, {'numeric'}, ...
    {'scalar','real','finite','nonnegative'}, mfilename, 'config.DelaySpread');
validateattributes(maximumDopplerShift, {'numeric'}, ...
    {'scalar','real','finite','nonnegative'}, mfilename, ...
    'config.MaximumDopplerShift');

channelSeed = mod(double(seed), 2^32 - 1);
noiseSeed = mod(double(seed) + 104729, 2^32 - 1);
tailSamples = 0;

switch name
    case "AWGN"
        noiselessWaveform = waveform;
    case "TDL-B"
        channel = nrTDLChannel;
        channel.DelayProfile = 'TDL-B';
        channel.DelaySpread = double(delaySpread);
        channel.MaximumDopplerShift = double(maximumDopplerShift);
        channel.SampleRate = sampleRate;
        channel.NumTransmitAntennas = 1;
        channel.NumReceiveAntennas = 1;
        channel.NormalizePathGains = true;
        channel.NormalizeChannelOutputs = true;
        channel.RandomStream = 'mt19937ar with seed';
        channel.Seed = channelSeed;
        channelInfo = info(channel);
        tailSamples = channel_tail_samples(channelInfo);
        channelInput = [waveform; zeros(tailSamples, 1, 'like', waveform)];
        noiselessWaveform = channel(channelInput);
    case "CDL-B"
        channel = nrCDLChannel;
        channel.DelayProfile = 'CDL-B';
        channel.DelaySpread = double(delaySpread);
        channel.MaximumDopplerShift = double(maximumDopplerShift);
        channel.SampleRate = sampleRate;
        if isfield(profile, 'CarrierFrequencyHz') && ...
                ~isempty(profile.CarrierFrequencyHz)
            channel.CarrierFrequency = double(profile.CarrierFrequencyHz);
        end
        transmitArray = channel.TransmitAntennaArray;
        transmitArray.Size = [1 1 1 1 1];
        transmitArray.PolarizationAngles = 0;
        channel.TransmitAntennaArray = transmitArray;
        receiveArray = channel.ReceiveAntennaArray;
        receiveArray.Size = [1 1 1 1 1];
        receiveArray.PolarizationAngles = 0;
        channel.ReceiveAntennaArray = receiveArray;
        channel.NormalizePathGains = true;
        channel.NormalizeChannelOutputs = true;
        channel.RandomStream = 'mt19937ar with seed';
        channel.Seed = channelSeed;
        channelInfo = info(channel);
        if channelInfo.NumTransmitAntennas ~= 1 || ...
                channelInfo.NumReceiveAntennas ~= 1
            error('nrssb:apply_channel:CDLNotSISO', ...
                'CDL-B must be configured with one transmit and one receive antenna.');
        end
        tailSamples = channel_tail_samples(channelInfo);
        channelInput = [waveform; zeros(tailSamples, 1, 'like', waveform)];
        noiselessWaveform = channel(channelInput);
    otherwise
        error('nrssb:apply_channel:UnknownChannel', ...
            'Unsupported channel model "%s".', name);
end

noiseStream = RandStream('mt19937ar', 'Seed', noiseSeed);
complexUnitNoise = randn(noiseStream, size(noiselessWaveform), ...
    'like', noiselessWaveform);
noise = sqrt(timeNoiseVariance) .* complexUnitNoise;
received = struct;
received.Waveform = noiselessWaveform + noise;
received.FrequencyNoiseVariance = frequencyNoiseVariance;
received.TimeNoiseVariance = timeNoiseVariance;
received.Diagnostics = struct( ...
    'ChannelName', name, ...
    'SNRdB', double(snrDb), ...
    'Nfft', nfft, ...
    'SampleRate', sampleRate, ...
    'Seed', double(seed), ...
    'ChannelSeed', channelSeed, ...
    'NoiseSeed', noiseSeed, ...
    'TailSamples', tailSamples, ...
    'InputWaveformLength', numel(waveform), ...
    'OutputWaveformLength', numel(received.Waveform), ...
    'NormalizePathGains', true, ...
    'NormalizeChannelOutputs', true, ...
    'AntennaCount', 1);
end

function name = normalize_channel_name(channelName)
if ~(ischar(channelName) || (isstring(channelName) && isscalar(channelName)))
    error('nrssb:apply_channel:InvalidChannelName', ...
        'Channel name must be a character vector or string scalar.');
end
name = upper(strtrim(string(channelName)));
if ~any(name == ["AWGN", "TDL-B", "CDL-B"])
    error('nrssb:apply_channel:UnknownChannel', ...
        'Unsupported channel model "%s".', name);
end
end

function [waveform, profile, ofdmInfo] = unpack_transmit(tx, config)
if isstruct(tx)
    if ~isfield(tx, 'Waveform')
        error('nrssb:apply_channel:MissingWaveform', ...
            'The transmit structure must contain a Waveform field.');
    end
    waveform = tx.Waveform;
    if isfield(tx, 'Profile') && isstruct(tx.Profile)
        profile = tx.Profile;
    else
        profile = struct;
    end
    if isfield(tx, 'OFDMInfo') && isstruct(tx.OFDMInfo)
        ofdmInfo = tx.OFDMInfo;
    else
        ofdmInfo = struct;
    end
else
    waveform = tx;
    profile = struct;
    ofdmInfo = struct;
end
if ~(isnumeric(waveform) && isvector(waveform) && ~isempty(waveform) && ...
        all(isfinite(waveform(:))))
    error('nrssb:apply_channel:InvalidWaveform', ...
        'The transmit waveform must be a finite, nonempty numeric vector.');
end
waveform = waveform(:);
if isstruct(tx) && isfield(tx, 'Profile') && isstruct(tx.Profile)
    profile = tx.Profile;
elseif isfield(config, 'Profile') && isstruct(config.Profile)
    profile = config.Profile;
end
end

function nfft = resolve_nfft(ofdmInfo, profile, config)
nfft = first_numeric_field(ofdmInfo, 'Nfft');
if isempty(nfft), nfft = first_numeric_field(profile, 'Nfft'); end
if isempty(nfft), nfft = first_numeric_field(config, 'Nfft'); end
if isempty(nfft)
    error('nrssb:apply_channel:MissingNfft', ...
        'Nfft must be present in tx.OFDMInfo, tx.Profile, or config.');
end
nfft = double(nfft);
end

function sampleRate = resolve_sample_rate(ofdmInfo, profile, config)
sampleRate = first_numeric_field(profile, 'SampleRate');
if isempty(sampleRate), sampleRate = first_numeric_field(ofdmInfo, 'SampleRate'); end
if isempty(sampleRate), sampleRate = first_numeric_field(config, 'SampleRate'); end
if isempty(sampleRate)
    error('nrssb:apply_channel:MissingSampleRate', ...
        'SampleRate must be present in tx.Profile, tx.OFDMInfo, or config.');
end
sampleRate = double(sampleRate);
end

function value = first_numeric_field(source, fieldName)
value = [];
if isstruct(source) && isfield(source, fieldName) && ...
        isnumeric(source.(fieldName)) && isscalar(source.(fieldName))
    value = source.(fieldName);
end
end

function value = config_value(config, fieldName, defaultValue)
if isfield(config, fieldName) && ~isempty(config.(fieldName))
    value = config.(fieldName);
else
    value = defaultValue;
end
end

function tailSamples = channel_tail_samples(channelInfo)
maximumDelay = 0;
filterDelay = 0;
if isfield(channelInfo, 'MaximumChannelDelay')
    maximumDelay = double(channelInfo.MaximumChannelDelay);
end
if isfield(channelInfo, 'ChannelFilterDelay')
    filterDelay = double(channelInfo.ChannelFilterDelay);
end
tailSamples = ceil(maximumDelay + filterDelay) + 1;
end
