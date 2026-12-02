"""Shared paths and matplotlib settings for the manuscript figure scripts."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

ROOT = Path(__file__).resolve().parents[1]


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--output-dir", type=Path, default=ROOT / "figures/rebuilt")
    return cli


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    mpl.use("Agg")
    with (ROOT / "rcParams.txt").open() as stream:
        for row in csv.DictReader(stream):
            mpl.rcParams[row["name"]] = row["value"].strip("'")
    return directory.resolve()
