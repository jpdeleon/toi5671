"""Generate the stellar-radius histogram and corner plot from a saved ARIADNE fit."""

from figure_setup import ROOT, parser, prepare


def main():
    cli = parser(__doc__)
    cli.add_argument(
        "--fit", choices=["with_prior", "without_prior"], default="without_prior"
    )
    args = cli.parse_args()
    out = prepare(args.output_dir)
    from astroARIADNE.plotter import SEDPlotter

    fit = ROOT / "ariadne/target" / args.fit / "BMA.pkl"
    artist = SEDPlotter(str(fit), str(out), pdf=True)
    artist.plot_bma_hist()
    artist.plot_corner()


if __name__ == "__main__":
    main()
