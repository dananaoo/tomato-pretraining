"""Run background-randomized training through the UNCHANGED train.py.

    python train_bgrand.py --model resnet_pre --fraction 100 --seed 0 --project bgrand \
        --image_root /content/PlantVillage/raw/color [--p 0.8]

Everything except the training loader is taken from train.py as is: model, lr from chosen_lr.json,
AdamW, schedule, early stopping on the clean validation set, 6000-step budget, log and result formats.
--project must be a separate folder (e.g. bgrand); otherwise checkpoints with the same names would
overwrite the main ones. code_version also hashes this file, bg_random.py and p, so that
background-randomized runs cannot be confused with the main runs.
"""
import argparse
import functools
import glob
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bg_random as B  # noqa: E402
import train as T  # noqa: E402


def prepare_project(project):
    """Copy into a separate folder what train.py reads from --project (unchanged)."""
    os.makedirs(os.path.join(project, "configs"), exist_ok=True)
    os.makedirs(os.path.join(project, "results"), exist_ok=True)
    for f in glob.glob(os.path.join(HERE, "configs", "*.yaml")):
        shutil.copy(f, os.path.join(project, "configs", os.path.basename(f)))
    shutil.copytree(os.path.join(HERE, "splits"), os.path.join(project, "splits"), dirs_exist_ok=True)
    shutil.copy(os.path.join(HERE, "results", "chosen_lr.json"), os.path.join(project, "results", "chosen_lr.json"))


def main(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--p", type=float, default=B.P_REPLACE)
    own, rest = pre.parse_known_args(argv)
    args = T.parse_args(rest)

    if os.path.abspath(args.project) == os.path.abspath(HERE):
        sys.exit("Use a separate --project (e.g. bgrand) so the main checkpoints are not overwritten")
    index = os.path.join(args.project, B.INDEX_NAME)
    if not os.path.exists(index):
        sys.exit(f"{index} not found. First run: python bg_random.py index --project {args.project} --image_root ...")
    prepare_project(args.project)

    T.get_loaders = functools.partial(B.get_loaders_bgrand, index_path=index, p=own.p)
    base_version = T.code_version

    def code_version():
        h = hashlib.md5(base_version().encode())
        for f in ["bg_random.py", "train_bgrand.py"]:
            h.update(open(os.path.join(HERE, f), "rb").read())
        h.update(f"p={own.p}".encode())
        return h.hexdigest()[:8]

    T.code_version = code_version
    with open(os.path.join(args.project, "results", "bgrand_settings.json"), "w") as fh:
        json.dump({"p": own.p, "code_version": code_version(), "base_code_version": base_version()}, fh, indent=1)
    return T.train(args)


if __name__ == "__main__":
    main()
