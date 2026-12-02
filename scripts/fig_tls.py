"""Recompute the paper sector 23 TGLC TLS plot from the saved extraction."""

from figure_setup import ROOT, parser, prepare


def plot_tls_results(results, color="C0", title=None, bg_alpha=0.8, figsize=(10, 5)):
    import numpy as np
    import matplotlib.pyplot as pl
    from scipy import stats

    fig, axs = pl.subplot_mosaic(
        """
                                    AAA
                                    BBB
                                    CDE
                                    """,
        constrained_layout=True,
        figsize=figsize,
    )
    ax = axs["A"]
    ax.plot(results.time, results.flux, "k-", alpha=bg_alpha)
    ax.plot(results.time, results.trend, "r-")
    ax.set_xlim(np.min(results.time), np.max(results.time))
    ax.set_ylabel("Relative flux")
    ax.set_title(title)
    # ax.sharex(axs['B'])
    ax.set_xticklabels([])

    ax = axs["B"]
    ax.plot(results.time, results.flat, "k-")
    ax.plot(results.model_lightcurve_time, results.model_lightcurve_model, color=color)
    ax.set_xlim(np.min(results.time), np.max(results.time))
    ax.set_xlabel("Time (BJD-2457000)")
    # ax.sharex(axs['A'])
    ax.set_ylabel("Relative flux")
    ax = axs["C"]
    ax.axvline(results.period, alpha=0.4, lw=3)
    ax.set_xlim(np.min(results.periods), np.max(results.periods))
    for n in range(2, 10):
        ax.axvline(n * results.period, alpha=0.4, lw=1, linestyle="dashed")
        ax.axvline(results.period / n, alpha=0.4, lw=1, linestyle="dashed")
    ax.set_ylabel(r"SDE")
    ax.set_xlabel("Period (days)")
    ax.plot(results.periods, results.power, color="black", lw=0.5)
    ax.set_xlim(0, max(results.periods))
    ax = axs["D"]
    bins = 500
    bin_means, bin_edges, binnumber = stats.binned_statistic(
        results.folded_phase, results.folded_y, statistic="mean", bins=bins
    )
    bin_stds, _, _ = stats.binned_statistic(
        results.folded_phase, results.folded_y, statistic="std", bins=bins
    )
    bin_width = bin_edges[1] - bin_edges[0]
    bin_centers = bin_edges[1:] - bin_width / 2

    ax.plot(
        (results.model_folded_phase - 0.5) * 24 * results.period,
        results.model_folded_model,
        color=color,
        lw=2,
        zorder=10,
    )
    ax.scatter(
        (results.folded_phase - 0.5) * 24 * results.period,
        results.folded_y,
        color="k",
        marker=".",
        alpha=bg_alpha,
        zorder=2,
    )
    ax.errorbar(
        (bin_centers - 0.5) * 24 * results.period,
        bin_means,
        yerr=bin_stds
        / np.sqrt(
            np.maximum(1, np.bincount(binnumber, minlength=bins + 1)[1 : bins + 1])
        ),
        xerr=bin_width * 24 * results.period / 2,
        marker=".",
        markersize=4,
        color="black",
        # capsize=10,
        linestyle="none",
    )
    ax.set_xlim(-2, 2)
    ax.ticklabel_format(useOffset=False)
    ax.set_xlabel("Phase (hours)")
    ax.set_ylabel("Relative flux")
    ax = axs["E"]
    ax.errorbar(
        np.array(results.transit_times),
        (1 - results.transit_depths) * 100,
        yerr=results.transit_depths_uncertainties * 100,
        color=color,
        marker=".",
        ls="",
    )
    ax.set_xlabel("Transit time (BJD-2457000)")
    ax.set_ylabel("Depth (%)")
    ax.axhline((1 - results.depth) * 100, 0, 1, ls="--")
    return fig


def main():
    cli = parser(__doc__)

    args = cli.parse_args()
    out = prepare(args.output_dir)
    import numpy as np
    from transitleastsquares import transitleastsquares
    from wotan import flatten

    time, flux, err = np.loadtxt(
        ROOT / "data/tess_tglc_s23.csv", delimiter=",", unpack=True
    )
    time -= 2457000
    flat, trend = flatten(
        time, flux, method="biweight", window_length=0.3, return_trend=True
    )
    results = transitleastsquares(time, flat, err).power(period_max=10, use_threads=1)
    results.update(time=time, flux=flux, flat=flat, trend=trend)
    fig = plot_tls_results(results, title="TESS sector 23")
    fig.savefig(out / "tess_tglc_s23_tls.pdf")


if __name__ == "__main__":
    main()
