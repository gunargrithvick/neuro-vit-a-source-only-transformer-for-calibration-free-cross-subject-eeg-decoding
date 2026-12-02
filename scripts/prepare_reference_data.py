"""Prepare verified reference-mixing inputs without training a model."""
import argparse
import json
from pathlib import Path

from neurovit.reference_data import STUDY, prepare

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",action="append")
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/reference_amplitude_mixing.json").read_bytes())
    reference_path=ROOT/"docs/input_manifests/reference_manifest.json"
    if not reference_path.is_file():
        reference_path=ROOT.parent/"Reference Papers/reference_manifest.json"
    reference=json.loads(reference_path.read_bytes())
    dreyer={(int(r["subject"]),int(r["run"])):r for r in reference["dreyer_prior_signal_audit"]["records"]}
    for key in args.dataset or config["datasets"]:
        data=prepare(ROOT/"data/raw",ROOT/"data/processed"/STUDY/key,key,config,dreyer,workers=args.workers)
        print("Prepared and verified",key,data.X.shape,flush=True)


if __name__=="__main__":
    main()
