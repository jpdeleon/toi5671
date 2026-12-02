"""Plot the all_lc posterior and residuals, adapted from toi5671-allesfit_transit_results."""

import gzip
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from figure_setup import ROOT, parser, prepare


def main():
    cli = parser(__doc__)

    args = cli.parse_args()
    out = prepare(args.output_dir)
    from allesfitter import config
    import numpy as np

    np.random.seed(0)
    # The saved posterior includes KeplerCam dilution. Restore its original
    # column in a private copy and omit an inactive IRD setting for the modern reader.
    with TemporaryDirectory() as work:
        source = ROOT / "allesfitter/all_lc"
        run = Path(work)
        for path in source.glob("*.csv"):
            if path.name not in {"params.csv", "settings.csv"}:
                (run / path.name).symlink_to(path)
        settings = (source / "settings.csv").read_text().splitlines()
        (run / "settings.csv").write_text(
            "\n".join(
                line for line in settings if not line.startswith("b_flux_weighted_ird,")
            )
            + "\n"
        )
        params = (
            (source / "params.csv")
            .read_text()
            # The plotting constructor generates an unused initial guess. Its
            # prior must satisfy the current reader. The overlays below use
            # the original signed dilution draws, without clipping or refitting.
            .replace(
                "#dil_keplercam_ip,0.0,1,uniform -1 1,",
                "dil_keplercam_ip,0.0,1,uniform 0 0.99,",
            )
        )
        # The legacy fit repeated one noise parameter. Its named result uses
        # the last column (the archived median is -5.015 in log flux units).
        rows = params.splitlines()
        duplicate = "ln_err_flux_muscat3_rp,"
        positions = [i for i, line in enumerate(rows) if line.startswith(duplicate)]
        if len(positions) == 2 and rows[positions[0]] == rows[positions[1]]:
            rows.pop(positions[0])
        (run / "params.csv").write_text("\n".join(rows) + "\n")
        config.init(str(run))
        base = config.BASEMENT
        table = (source / "results/ns_table.csv").read_text().splitlines()
        fit_names = [
            row.split(",")[0]
            for row in table
            if row and not row.startswith("#") and "(fixed)" not in row
        ]
        by_name = {key: i for i, key in enumerate(fit_names)}
        keys = list(base.fitkeys)
        if set(keys) != set(by_name):
            raise ValueError(
                "Model parameters differ from the archived nested-sampling run"
            )
        with gzip.open(source / "results/save_ns.pickle.gz", "rb") as stream:
            posterior = pickle.load(stream)
        if posterior.samples.shape[1] != len(fit_names):
            raise ValueError("Sample columns differ from the saved parameter table")
        weights = np.exp(posterior.logwt - posterior.logwt.max())
        ids = np.random.default_rng(0).choice(
            len(weights), 50, p=weights / weights.sum()
        )
        draws = posterior.samples[ids][:, [by_name[key] for key in keys]]
        render(base, draws, out)


def render(base, draws, out):
    from allesfitter.general_output import plot_1

    instruments = list(base.fulldata.keys())
    # inst_names = ['$TESS$', '$Spitzer$', 'LCO u\'', 'LCO i\'', 'LCO g\'', 'NGTS', 'KELT']
    inst_names = {
        "muscat3_gp": "MuSCAT3 $g'$",
        "muscat3_rp": "MuSCAT3 $r'$",
        "muscat3_ip": "MuSCAT3 $i'$",
        "muscat3_zs": "MuSCAT3 $z_s$",
        "lco1m_V": "LCO-1m V",
        "keplercam_ip": "Keplercam $i'$",
        "lco1m_gp": "LCO-1m g'",
        "lco0.4m_zs": "LCO $z_s$",
        "tess": "$TESS$",
        "speculoos_Iz": "Speculoos I+z",
    }
    import matplotlib.pyplot as plt

    ninst = len(instruments)
    fig, axes = plt.subplots(
        2,
        ninst,
        figsize=(20, 8),
        gridspec_kw={"height_ratios": [2, 1]},
        sharey="row",
        sharex="col",
    )
    fig.subplots_adjust(hspace=0)
    fig.subplots_adjust(wspace=0)
    ax = axes.flatten()

    ylims1 = [0.9, 1.05]
    ylims2 = [-0.007, 0.007]
    xlims = [-2.5, 2.5]

    style = "phasezoom"
    for n, inst in enumerate(instruments):
        plot_1(ax[n], draws, inst, "b", style, base=base, force_binning=True)
        plot_1(
            ax[n + ninst],
            draws,
            inst,
            "b",
            f"{style}_residuals",
            base=base,
            force_binning=True,
        )

        ax[n].set_title(inst_names[inst])
        ax[n + ninst].set_title("")
        ax[n + ninst].set_xlabel("")

        # remove ylabel except first column
        if n != 0:
            ax[n].set_ylabel("")
            ax[n + ninst].set_ylabel("")

        ax[n].set_ylim(*ylims1)
        ax[n + ninst].set_ylim(*ylims2)

    ax[0].set_ylabel("Relative Flux - Baseline")
    for axi in ax:
        axi.set_xlim(*xlims)

    fig.text(0.5, 0.05, "Mid-transit (Hours)", va="center", ha="center", fontsize=24)
    fig.savefig(out / "all_lc.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
