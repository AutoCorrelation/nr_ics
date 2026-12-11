function capture = load_capture(operator, captureDirectory)
%LOAD_CAPTURE Read the original little-endian interleaved int16 capture.
if nargin < 2
    captureDirectory = "";
end
profile = nrssb.load_profile(operator, captureDirectory);
experimentRoot = fileparts(fileparts(mfilename('fullpath')));
projectRoot = fileparts(fileparts(experimentRoot));
if strlength(string(captureDirectory)) > 0
    baseDir = char(string(captureDirectory));
else
    baseDir = fullfile(projectRoot,'NRdump');
    if ~isfile(fullfile(baseDir,profile.Operator + "_40ms.dat"))
        baseDir = fullfile(projectRoot,'NRdump','dump_00');
    end
end
dataFile = fullfile(baseDir,profile.Operator + "_40ms.dat");
jsonFile = fullfile(baseDir,profile.Operator + "_40ms.json");
fileInfo = dir(dataFile);
if isempty(fileInfo) || mod(fileInfo.bytes,4) ~= 0
    error('tqiq:InvalidCapture','Missing capture or incomplete IQ pair: %s',dataFile);
end
fileID = fopen(dataFile,'rb','ieee-le');
if fileID < 0
    error('tqiq:CaptureOpenFailed','Cannot open %s.',dataFile);
end
cleanup = onCleanup(@() fclose(fileID));
raw = fread(fileID,[2 Inf],'int16=>double');
iq = complex(raw(1,:),raw(2,:)).'/32768;
metadata = profile.Metadata;
if isfield(metadata,'total_samples') && numel(iq) ~= metadata.total_samples
    error('tqiq:CaptureLengthMismatch','IQ length differs from capture metadata.');
end
if isfield(metadata,'duration_ms') && ...
        abs(numel(iq)/profile.SampleRate*1e3 - metadata.duration_ms) > 1e-6
    error('tqiq:CaptureLengthMismatch','IQ duration differs from capture metadata.');
end
if isfield(metadata,'format') && string(metadata.format) ~= "int16_iq_interleaved"
    error('tqiq:UnsupportedFormat','Expected interleaved int16 IQ.');
end
capture = struct('IQ',iq,'Profile',profile,'DataFile',string(dataFile), ...
    'MetadataFile',string(jsonFile),'Bytes',fileInfo.bytes, ...
    'Modified',string(fileInfo.date),'SampleCount',numel(iq));
end
