"""Render the GEMS mass–radius and period–radius diagrams using the saved catalogue and joint fit."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import ScalarFormatter

from figure_setup import ROOT, parser, prepare


def main():
    args = parser(__doc__).parse_args()
    out = prepare(args.output_dir)
    fields = [
        "pl_name",
        "discoverymethod",
        "st_teff",
        "pl_radj",
        "pl_bmassj",
        "st_mass",
        "st_masslim",
        "pl_bmassprov",
        "pl_bmassjlim",
        "pl_radjlim",
        "pl_orbper",
        "pl_radj_reflink",
        "pl_bmassj_reflink",
    ]
    catalog = pd.read_csv(ROOT / "data/nexsci_data.csv", usecols=fields)
    sample = catalog[
        (catalog.st_teff <= 3500)
        & (catalog.pl_radj > 0.8)
        & ~catalog.pl_name.isin(["TOI-5671 b", "TOI-5671.01"])
    ]
    fit = ROOT / "allesfitter/joint_ird_m3_tess/results"
    derived = pd.read_csv(fit / "ns_derived_table.csv", index_col=0)
    fitted = pd.read_csv(fit / "ns_table.csv", index_col=0)
    radius = derived.loc[
        r"Companion radius b; $R_\mathrm{b}$ ($\mathrm{R_{jup}}$)", "value"
    ]
    mass = derived.loc[
        r"Companion mass b; $M_\mathrm{b}$ ($\mathrm{M_{jup}}$)", "value"
    ]
    period = fitted.loc["b_period", "median"]

    for field, target, xlabel, filename in [
        ("pl_bmassj", mass, r"Planet mass ($M_{\rm J}$)", "mass_radius.png"),
        ("pl_orbper", period, "Orbital period (d)", "period_radius.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 10))
        for method, color in [
            ("Radial Velocity", "C0"),
            ("Transit", "C3"),
            ("Imaging", "C2"),
        ]:
            if method == "Imaging" and field == "pl_orbper":
                continue
            group = sample[sample.discoverymethod == method].dropna(subset=[field])
            ref = "pl_bmassj_reflink" if method == "Transit" else "pl_radj_reflink"
            calculated = group[ref].str.contains("CALCULATED", na=False)
            ax.scatter(
                group.loc[~calculated, field],
                group.loc[~calculated, "pl_radj"],
                color=color,
                label=method,
            )
            ax.scatter(
                group.loc[calculated, field],
                group.loc[calculated, "pl_radj"],
                color=color,
                alpha=0.5,
            )
            if method == "Transit" or (
                method == "Radial Velocity" and field == "pl_orbper"
            ):
                for _, row in group.iterrows():
                    ax.annotate(
                        row.pl_name,
                        (row[field], row.pl_radj),
                        fontsize=9,
                        xytext=(3, 3),
                        textcoords="offset points",
                    )
        ax.plot(target, radius, "*", color="C3", ms=20, label="TOI-5671.01")
        ax.set(
            xscale="log",
            yscale="log",
            xlabel=xlabel,
            ylabel=r"Planet radius ($R_{\rm J}$)",
            title=r"Giant planets ($R>0.8\,R_{\rm J}$, $T_{\rm eff}\leq3500$ K)",
        )
        ax.yaxis.set_minor_formatter(ScalarFormatter())
        ax.legend()
        fig.savefig(out / filename, bbox_inches="tight", dpi=180)
        plt.close(fig)

    # Fresh target-specific counterpart to the literature panel in the draft.
    from astropy import units as u

    measured = sample[
        (sample.discoverymethod == "Transit")
        & (sample.pl_bmassprov == "Mass")
        & (sample.pl_bmassjlim == 0)
        & (sample.st_masslim == 0)
        & (sample.pl_radjlim == 0)
    ].dropna(subset=["st_mass", "pl_bmassj", "pl_orbper"])
    fig, ax = plt.subplots()
    ratio = measured.pl_bmassj * u.M_jup.to(u.M_sun) / measured.st_mass
    ax.scatter(measured.pl_orbper, ratio, label="Transiting comparison planets")
    key = next(name for name in derived.index if name.startswith("Mass ratio b;"))
    ax.plot(period, derived.loc[key, "value"], "*", ms=16, label="TOI-5671.01")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Orbital period (d)",
        ylabel="Planet / host mass",
    )
    ax.legend(fontsize="small")
    fig.savefig(out / "mass_ratio.png", bbox_inches="tight", dpi=180)


if __name__ == "__main__":
    main()
