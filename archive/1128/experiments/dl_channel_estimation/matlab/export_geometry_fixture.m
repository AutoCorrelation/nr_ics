function export_geometry_fixture()
% Export MATLAB reference DM-RS indices/sequences for the Python geometry test.
out = fullfile(fileparts(mfilename('fullpath')), '..', 'tests', 'geometry_fixture.h5');
if isfile(out), delete(out); end
pcis = [0 1 2 3 5 7 323 325 508 718 960 1007]; ibars = 0:7;
[P, I] = ndgrid(pcis, ibars); P = P(:); I = I(:); n = numel(P);
ref = zeros(144, n); idx = zeros(144, n); pb = zeros(432, n);
for k = 1:n
    ref(:,k) = nrPBCHDMRS(P(k), I(k)); idx(:,k) = nrPBCHDMRSIndices(P(k)); pb(:,k) = nrPBCHIndices(P(k));
end
h5create(out, '/ref_real', size(ref)); h5write(out, '/ref_real', real(ref));
h5create(out, '/ref_imag', size(ref)); h5write(out, '/ref_imag', imag(ref));
h5create(out, '/idx', size(idx)); h5write(out, '/idx', idx);
h5create(out, '/pbch_idx', size(pb)); h5write(out, '/pbch_idx', pb);
h5create(out, '/pci', [n 1]); h5write(out, '/pci', P);
h5create(out, '/ibar', [n 1]); h5write(out, '/ibar', I);
disp('fixture written');

end

