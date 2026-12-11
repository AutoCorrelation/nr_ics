"""Orchestrates the dump-aware DL channel-estimation pipeline."""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parents[1]
MATLAB = "matlab"


def run_matlab(code: str):
    script = f"addpath('{(ROOT / 'matlab').as_posix()}'); {code}"
    subprocess.run([MATLAB, "-batch", script], cwd=PROJECT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(PROJECT / "results" / "dl_channel_estimation" / "run_01"))
    ap.add_argument("--stages", nargs="+", default=["data", "train", "infer", "eval", "report"])
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    rd = Path(args.run_dir)
    rd.mkdir(parents=True, exist_ok=True)
    p = rd.as_posix()
    if "data" in args.stages:
        run_matlab(f"out='{p}'; profile_real_dumps(out); "
                   "build_training_channels([out '/train_channels_aware.h5'],'Mode','aware'); "
                   "build_training_channels([out '/train_channels_unaware.h5'],'Mode','unaware'); "
                   "build_offline_test_dataset([out '/offline_test_dataset.h5']); "
                   "build_real_dump_snr_dataset([out '/real_dump_noise_sweep.h5']);")
    if "train" in args.stages:
        from dlce import models, train
        for key in models.CONFIGS:
            train.train_one(key, rd, epochs=args.epochs)
    if "infer" in args.stages:
        from dlce import infer
        for src, dst in [("offline_test_dataset.h5", "offline_dl_preds.h5"),
                         ("real_dump_raw_dataset.h5", "real_dump_raw_dl_preds.h5"),
                         ("real_dump_noise_sweep.h5", "real_dump_noise_sweep_dl_preds.h5")]:
            infer.infer_dataset(rd, rd / src, rd / dst)
    if "eval" in args.stages:
        run_matlab(f"out='{p}'; "
                   "evaluate_estimators_matlab([out '/offline_test_dataset.h5'],[out '/offline_dl_preds.h5'],[out '/eval_offline.csv'],'NoiseSource','true'); "
                   "evaluate_estimators_matlab([out '/real_dump_raw_dataset.h5'],[out '/real_dump_raw_dl_preds.h5'],[out '/eval_real_raw.csv']); "
                   "evaluate_estimators_matlab([out '/real_dump_noise_sweep.h5'],[out '/real_dump_noise_sweep_dl_preds.h5'],[out '/eval_real_sweep.csv']);")
    if "report" in args.stages:
        from dlce import plotting
        plotting.make_report(rd)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "python"))
    main()
