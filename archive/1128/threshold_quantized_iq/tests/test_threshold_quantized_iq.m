function tests = test_threshold_quantized_iq
%TEST_THRESHOLD_QUANTIZED_IQ Binary threshold mapping and capture behavior.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
experimentRoot = fileparts(fileparts(mfilename('fullpath')));
projectRoot = fileparts(fileparts(experimentRoot));
addpath(experimentRoot);
addpath(fullfile(projectRoot,'matlab'));
end

function testZeroThresholdIsSignHardDecision(testCase)
iq = complex([-2;0;2],[-3;0;3]);
[encoded,stats] = tqiq.quantize_iq(iq,"hard_decision",0);
verifyEqual(testCase,encoded,complex([-1;1;1],[-1;1;1]));
verifyEqual(testCase,stats.ThresholdI,0);
verifyEqual(testCase,stats.ThresholdQ,0);
end

function testSignedAmplitudeThresholdAppliedIndependently(testCase)
iq = complex([-0.02;-0.005;0;0.005;0.02],[-0.01;-0.002;0;0.002;0.01]);
[encodedPos,statsPos] = tqiq.quantize_iq(iq,"hard_decision",0.002);
verifyEqual(testCase,statsPos.ThresholdI,0.002);
verifyEqual(testCase,statsPos.ThresholdQ,0.002);
verifyEqual(testCase,encodedPos,complex([-1;-1;-1;1;1],[-1;-1;-1;1;1]));

[encodedNeg,statsNeg] = tqiq.quantize_iq(iq,"hard_decision",-0.002);
verifyEqual(testCase,statsNeg.ThresholdI,-0.002);
verifyEqual(testCase,statsNeg.ThresholdQ,-0.002);
verifyEqual(testCase,encodedNeg,complex([-1;-1;1;1;1],[-1;1;1;1;1]));
end

function testThresholdEqualityProducesPositiveDecision(testCase)
iq = complex([-0.02;-0.004;0;0.004;0.02],[-0.04;-0.004;0;0.004;0.04]);
[encoded,stats] = tqiq.quantize_iq(iq,"hard_decision",0.004);
verifyEqual(testCase,[stats.ThresholdI stats.ThresholdQ],[0.004 0.004]);
verifyEqual(testCase,encoded,complex([-1;-1;-1;1;1],[-1;-1;-1;1;1]));
verifyEqual(testCase,stats.ZeroFractionI,0);
verifyEqual(testCase,stats.ZeroFractionQ,0);
end

function testSweepConfigMatchesMinusPoint02ToPlusPoint02StepPoint002(testCase)
cfg = tqiq.default_config("sweep");
verifyEqual(testCase,cfg.Thresholds,(-20:2:20)/1000,'AbsTol',1e-15);
verifyTrue(testCase,any(cfg.Thresholds == 0));
verifyEqual(testCase,cfg.ThresholdTypes,"fixed");
end

function testMADMultiplierAppliesAxisSpecificThreshold(testCase)
iq = complex([-2;-1;0;1;2],[-8;-4;0;4;8]);
% median(I)=0, MAD(I)=1; median(Q)=0, MAD(Q)=4
[encoded,stats] = tqiq.quantize_iq(iq,"hard_decision",0.5,"mad");
verifyEqual(testCase,stats.MADI,1);
verifyEqual(testCase,stats.MADQ,4);
verifyEqual(testCase,stats.ThresholdI,0.5);
verifyEqual(testCase,stats.ThresholdQ,2.0);
verifyEqual(testCase,encoded,complex([-1;-1;-1;1;1],[-1;-1;-1;1;1]));

[encodedNeg,statsNeg] = tqiq.quantize_iq(iq,"hard_decision",-0.5,"mad");
verifyEqual(testCase,statsNeg.ThresholdI,-0.5);
verifyEqual(testCase,statsNeg.ThresholdQ,-2.0);
verifyEqual(testCase,encodedNeg,complex([-1;-1;1;1;1],[-1;-1;1;1;1]));
end

function testCompareModeIncludesFixedAndMADForAllOperators(testCase)
cfg = tqiq.default_config("compare");
verifyEqual(testCase,cfg.Operators,["kt","skt","lgu"]);
verifyEqual(testCase,cfg.ThresholdTypes,["fixed","mad"]);
verifyEqual(testCase,cfg.Thresholds,(-20:2:20)/1000,'AbsTol',1e-15);
verifyEqual(testCase,cfg.MADMultipliers,(-12:1:12)/4,'AbsTol',1e-15);
end

function testUnquantizedBaselineAndObservedTrialCount(testCase)
cfg = tqiq.default_config("quick");
cfg.ThresholdTypes = ["fixed","mad"];
cfg.Thresholds = [-0.002 0 0.002];
cfg.MADMultipliers = [-0.5 0 0.5];
cfg.SaveResults = false;
cfg.MakePlots = false;
results = tqiq.run(cfg);
verifyEqual(testCase,height(results.Trials),14);
verifyEqual(testCase,results.Summary.Attempts,repmat(2,7,1));
verifyTrue(testCase,all(results.Trials.CRCPass(results.Trials.Mode=="none")));
verifyTrue(testCase,all(results.Trials.TargetCellMatch( ...
    results.Trials.Mode=="none")));
hardRows = results.Trials(results.Trials.Mode=="hard_decision",:);
verifyTrue(testCase,all(hardRows.PositiveFractionI>=0 & ...
    hardRows.PositiveFractionI<=1));
verifyTrue(testCase,all(hardRows.PositiveFractionQ>=0 & ...
    hardRows.PositiveFractionQ<=1));
verifyEqual(testCase,hardRows.ZeroFractionI,zeros(height(hardRows),1));
verifyEqual(testCase,hardRows.ZeroFractionQ,zeros(height(hardRows),1));
end

function testNonFiniteThresholdIsRejected(testCase)
verifyError(testCase,@() tqiq.quantize_iq(ones(4,1), ...
    "hard_decision",NaN),'MATLAB:validators:mustBeFinite');
end
