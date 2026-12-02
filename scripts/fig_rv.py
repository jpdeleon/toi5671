"""Refit the historical IRD PyTransit model and render its posterior phase plot."""

from figure_setup import ROOT, parser, prepare


def main():
    cli = parser(__doc__)

    args = cli.parse_args()
    out = prepare(args.output_dir)
    import numpy as np
    from pytransit.lpf.rvlpf import RVLPF

    np.random.seed(0)
    time, rv, error = np.loadtxt(
        ROOT / "allesfitter/ird/circular/ird.csv", delimiter=",", unpack=True
    )
    inst = "ird"
    Porb = (3.30632, 0.000004)
    lpf = RVLPF(
        "TOI-5671",
        nplanets=1,
        times=time - 2457000,
        rvs=rv * 1000,
        rves=error * 1000,
        rvis=[inst],
    )
    lpf.set_prior("tc_1", "NP", 3042.83256, 0.0008107829537339794)
    lpf.set_prior("p_1", "NP", *Porb)
    lpf.set_prior("rv_k_1", "UP", 0.0, 500)  # main parameter of interest
    lpf.set_prior(f"rv_shift_{inst}", "UP", -100, 100)  # unknown
    lpf.set_prior(f"rv_err_{inst}", "UP", 0, 500)
    lpf.set_prior("rv_slope", "NP", 0, 0.001)  # essentially fixed
    lpf.set_prior("secw_1", "NP", 0, 0.001)  # essentially fixed, omega=ecc=0
    lpf.set_prior("sesw_1", "NP", 0, 0.001)  # essentially fixed
    lpf.optimize_global(1000)
    lpf.sample_mcmc(niter=10_000, thin=10, repeats=2)
    fig = lpf.plot_rv_vs_phase(planet=0, method="mcmc", ntimes=500)
    fig.savefig(out / "RV_fit2.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
