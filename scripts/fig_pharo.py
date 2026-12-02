"""Render the tabulated PHARO H-continuum contrast curve supplied by the observing team."""

import matplotlib.pyplot as plt
import numpy as np
from figure_setup import ROOT, parser, prepare


def main():
    args = parser(__doc__).parse_args()
    out = prepare(args.output_dir)
    sep, contrast, rms = np.loadtxt(
        ROOT / "data/TOI5671I-dc20230608-Hcont_plot.tbl",
        delimiter=",",
        skiprows=9,
        unpack=True,
    )
    use = sep > 0
    fig, ax = plt.subplots()
    ax.plot(sep[use], contrast[use], label="PHARO H-continuum")
    ax.fill_between(
        sep[use],
        (contrast - rms)[use],
        (contrast + rms)[use],
        alpha=0.2,
        label="Tabulated RMS",
    )
    ax.invert_yaxis()
    ax.set(xlabel="Separation (arcsec)", ylabel="Magnitude contrast")
    ax.legend()
    fig.savefig(out / "pharo_hcont_curve.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
