function cases = make_cases(config)
%MAKE_CASES Compare raw IQ against binary I/Q threshold decisions.
template = struct('CaseID',"",'Mode',"",'ThresholdType',"",'ThresholdValue',0);
cases = repmat(template,0,1);
baseline = template;
baseline.Mode = "none";
baseline.ThresholdType = "none";
baseline.CaseID = "none";
cases(end+1,1) = baseline;
if config.Mode == "baseline"
    return;
end
for thresholdType = string(config.ThresholdTypes(:)).'
    switch thresholdType
        case "fixed"
            values = config.Thresholds(:).';
            fmt = 'hard_fixed_t%+.4f';
        case "mad"
            values = config.MADMultipliers(:).';
            fmt = 'hard_mad_k%+.2f';
    end
    for val = values
        if abs(val) < 1e-12
            val = 0;
        end
        item = template;
        item.Mode = "hard_decision";
        item.ThresholdType = thresholdType;
        item.ThresholdValue = val;
        item.CaseID = string(sprintf(fmt,val));
        cases(end+1,1) = item; %#ok<AGROW>
    end
end
end
