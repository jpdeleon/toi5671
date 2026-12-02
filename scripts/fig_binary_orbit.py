"""Recompute the Gaia-only LOFTI sky-plane orbit ensemble from gaia_lofti.ipynb."""

from figure_setup import parser, prepare


def main():
    cli = parser(__doc__)

    args = cli.parse_args()
    out = prepare(args.output_dir)
    import os

    os.chdir(out)  # LOFTI writes orbit samples in its working directory.
    # Gaia DR2 source ids:
    primary = 1485436090253565056
    secondary = 1485436090253564928
    # Mass estimates, must be a tuple of (value,uncertainty)
    # in solar masses:
    massA = (0.4, 0.1)
    massB = (0.4, 0.1)

    # Import the Fitter and FitOrbit objects:
    from lofti_gaia.lofti import Fitter, FitOrbit

    # Initialize the fitter object:
    fitterobject = Fitter(
        primary,  # source id object 1
        secondary,  # source id object 2
        massA,  # mass object 1
        massB,  # mass object 2
        Norbits=100,  # number of desired accepted orbits for the posterior orbit sample
        catalog="gaiadr3.gaia_source",
    )

    # run orbit fit:
    orbits = FitOrbit(fitterobject)

    # get fit results:
    results = orbits.results
    plotorbits = results.PlotOrbits(size=10, plot3d=False)
    # pl.gca().spines[['right', 'left', 'top']].set_visible(False)
    plotorbits.savefig(out / "gaia_lofti.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
