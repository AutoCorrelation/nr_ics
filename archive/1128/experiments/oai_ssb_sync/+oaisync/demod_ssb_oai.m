function [rxdataF_ssb, ssbGrid] = demod_ssb_oai(rxdata, ssbTimeOffset0, fp, config)
%DEMOD_SSB_OAI OAI 4-symbol SSB OFDM demodulation with 1/8 CP back-off.
%   rxdata: [N_rx x rxLen]
%   ssbTimeOffset0: 0-based start of SSB (sync_pos - nb_prefix_samples)
%   Returns rxdataF_ssb [4 x N_rx x N_FFT] (OAI fftshifted) and ssbGrid [240 x 4] (ant 1).

if isvector(rxdata)
    rx = reshape(rxdata, 1, []);
else
    rx = rxdata;
end
[nbAntRx, ~] = size(rx);
nfft = fp.N_FFT;
nbins = fp.nbins;
half = nbins / 2;
cpLen = fp.nb_prefix_samples;
backOff = floor(cpLen / config.OFDMOffsetDivisor);

% OAI init_timeshift_rotation: exp(+1j * 2*pi * i * backOff / N_FFT), then fftshift_inplace
iIdx = (0:(nfft - 1)).';
tsRotRaw = exp(1j * 2 * pi * iIdx * backOff / nfft);
tsRotShifted = [tsRotRaw((nfft - half + 1):nfft); tsRotRaw(1:(nfft - half))];

% Optional OAI perform_symbol_rotation (when waveform has carrier phase rotation)
symRot = ones(4, 1);
if config.ApplySymbolRotation && fp.dl_CarrierFreq ~= 0
    tc = 1 / (480000 * 4096);
    nu = 2048 * 64 / (2 ^ fp.mu);
    ncp0 = 16 * 64 + 144 * 64 / (2 ^ fp.mu);
    ncp1 = 144 * 64 / (2 ^ fp.mu);
    tl = 0;
    for l = 0:3
        ncp = ncp1;
        if l == 0
            ncp = ncp0;
        end
        poff = 2 * pi * (tl + ncp * tc) * fp.dl_CarrierFreq;
        symRot(l + 1) = exp(1j * poff); % RX conjugate of exp(-j*poff)
        tl = tl + (nu + ncp) * tc;
    end
end

rxdataF_ssb = complex(zeros(4, nbAntRx, nfft));
for symb = 0:3
    sampleOff0 = ssbTimeOffset0 + cpLen + symb * (cpLen + nfft) - backOff;
    seg = rx(:, (sampleOff0 + 1):(sampleOff0 + nfft)).'; % [N_FFT x N_rx]
    rxF = fft(seg, [], 1) / sqrt(nfft);
    rxFShifted = [rxF((nfft - half + 1):nfft, :); rxF(1:(nfft - half), :)];
    rxFShifted(1:nbins, :) = rxFShifted(1:nbins, :) .* ...
        (tsRotShifted(1:nbins) * symRot(symb + 1));
    for a = 1:nbAntRx
        rxdataF_ssb(symb + 1, a, :) = rxFShifted(:, a);
    end
end

scStart = fp.ssb_start_subcarrier + 1; % 1-based in fftshifted valid nbins
ssbGrid = squeeze(rxdataF_ssb(:, 1, scStart:(scStart + 239))).'; % [240 x 4]
end
