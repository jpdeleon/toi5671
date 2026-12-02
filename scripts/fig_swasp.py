"""Reconstruct blended SuperWASP photometry and a weighted floating-mean periodogram."""

import numpy as np
from astropy.io import ascii
from astropy.timeseries import LombScargle
import matplotlib.pyplot as plt

from figure_setup import ROOT, parser, prepare


def main():
    args = parser(__doc__).parse_args()
    out = prepare(args.output_dir)
    data = ascii.read(
        ROOT / "data/photometry/1SWASP_J140402.34+383711.2_lc.tbl", format="ipac"
    )
    # Survey-detrended flux. Use finite, positive-error points with good quality.
    t, f, e = [
        np.asarray(np.ma.filled(data[key].astype(float), np.nan))
        for key in ("HJD", "TAMFLUX2", "TAMFLUX2_ERR")
    ]
    use = np.isfinite(t + f + e) & (e > 0) & (data["FLAG"] == 0)
    t, f, e = t[use], f[use], e[use]
    if len(t) < 3:
        raise ValueError("Too few unflagged SuperWASP measurements")
    norm = np.median(f)
    start = np.floor(t.min())
    fig, ax = plt.subplots()
    ax.plot(t - start, f / norm, ".", ms=2)
    ax.set(
        xlabel=f"HJD − {start:.0f}",
        ylabel="Relative flux",
        title="SuperWASP blended aperture",
    )
    fig.savefig(out / "lc_SWASP.png", bbox_inches="tight")
    ls = LombScargle(t, f / norm, e / norm)
    freq, power = ls.autopower(minimum_frequency=1 / 20, maximum_frequency=1 / 0.1)
    fig, ax = plt.subplots()
    ax.plot(1 / freq, power, lw=0.8)
    ax.set(
        xlabel="Trial period (d)",
        ylabel="GLS power",
        title="SuperWASP blended aperture",
    )
    fig.savefig(out / "lc_SWASP_gls.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
