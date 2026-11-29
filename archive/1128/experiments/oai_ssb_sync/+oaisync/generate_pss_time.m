function [pssTime, dPss] = generate_pss_time(fp)
%GENERATE_PSS_TIME Generate OAI time-domain PSS reference signals (nid2=0..2).
%   Follows 3GPP TS 38.211 Sec. 7.4.2.2 and OAI generate_pss_nr_time():
%   k0 = mod(first_carrier_offset + ssb_start_subcarrier + 56, N_FFT),
%   pssTime = ifft(synchroF) * sqrt(N_FFT).

persistent xSeq
if isempty(xSeq)
    x = zeros(127, 1);
    x(1:7) = [0; 1; 1; 0; 1; 1; 1];
    for idx = 1:120
        x(idx + 7) = mod(x(idx + 4) + x(idx), 2);
    end
    xSeq = x;
end

nfft = fp.N_FFT;
k0 = mod(fp.first_carrier_offset + fp.ssb_start_subcarrier + 56, nfft);
scIdx = mod(k0 + (0:126).', nfft) + 1; % 1-based MATLAB indices

dPss = zeros(127, 3);
pssTime = complex(zeros(nfft, 3));
for nid2 = 0:2
    n = (0:126).';
    seq = 1 - 2 * xSeq(mod(n + 43 * nid2, 127) + 1);
    dPss(:, nid2 + 1) = seq;
    synchroF = complex(zeros(nfft, 1));
    synchroF(scIdx) = seq;
    pssTime(:, nid2 + 1) = ifft(synchroF) * sqrt(nfft);
end
end
