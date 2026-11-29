function h5_put(file, name, data)
%H5_PUT Write a numeric array (complex arrays as _real/_imag singles).
if ~isreal(data)
    dlce.h5_put(file, [name '_real'], real(data));
    dlce.h5_put(file, [name '_imag'], imag(data));
    return;
end
if islogical(data), data = uint8(data); end
if isfloat(data), data = single(data); end
if isvector(data), data = data(:); end
if exist(file, 'file')
    info = h5info(file);
    if any(strcmp({info.Datasets.Name}, name(2:end)))
        error('dlce:h5_put:Exists', 'Dataset %s exists.', name);
    end
end
h5create(file, name, size(data), 'Datatype', class(data));
h5write(file, name, data);
end
