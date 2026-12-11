function [ch, chInfo, tailSamples] = make_channel(channelName, delaySpread, maxDoppler, seed, carrierFrequencyHz)
%MAKE_CHANNEL Configure a SISO 3GPP TDL/CDL channel at 30.72 MHz.
%   Normalized path gains and outputs follow nrssb.apply_channel.
if nargin < 5 || isempty(carrierFrequencyHz), carrierFrequencyHz = 3.5e9; end
name = upper(strtrim(string(channelName)));
if startsWith(name, "TDL")
    ch = nrTDLChannel;
    ch.DelayProfile = char(name);
    ch.NumTransmitAntennas = 1;
    ch.NumReceiveAntennas = 1;
elseif startsWith(name, "CDL")
    ch = nrCDLChannel;
    ch.DelayProfile = char(name);
    ch.CarrierFrequency = carrierFrequencyHz;
    a = ch.TransmitAntennaArray; a.Size = [1 1 1 1 1]; a.PolarizationAngles = 0;
    ch.TransmitAntennaArray = a;
    a = ch.ReceiveAntennaArray; a.Size = [1 1 1 1 1]; a.PolarizationAngles = 0;
    ch.ReceiveAntennaArray = a;
else
    error('dlce:make_channel:Unsupported', 'Unsupported channel "%s".', name);
end
ch.DelaySpread = double(delaySpread);
ch.MaximumDopplerShift = double(maxDoppler);
ch.SampleRate = 30.72e6;
ch.NormalizePathGains = true;
ch.NormalizeChannelOutputs = true;
ch.RandomStream = 'mt19937ar with seed';
ch.Seed = mod(double(seed), 2^32 - 1);
chInfo = info(ch);
tailSamples = ceil(double(chInfo.MaximumChannelDelay) + double(chInfo.ChannelFilterDelay)) + 1;
end
