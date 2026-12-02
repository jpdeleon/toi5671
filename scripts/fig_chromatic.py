"""Render the TFOP chromatic light curves and radius-ratio/timing panels from its posterior.

Save the following arrays from the original chromatic fitting session before plotting:
    np.savez("chromatic.npz", samples=samples, ldc=ldc, period=P_TFOP,
             predicted_bjd=2450000+kwargs["Tc_pred"], epoch_error=Tce_TFOP,
             reference_k=k_TFOP, delta_bic=delta_bic)
The sample columns are Tc (BJD_TDB minus 2450000), b, a/Rs, four Rp/Rs, and
four baseline slopes, ordered g, r, i, z. The archived model is circular.
"""

import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from astropy.table import Table
from figure_setup import ROOT, prepare, parser


def percentiles(x):
    return np.percentile(x, [50, 15.85, 84.15, 2.275, 97.725, 0.135, 99.865])


def bin_flux(time, flux, err, width, origin):
    bins = np.floor((time - origin) / width).astype(int)
    groups, labels = np.unique(bins, return_inverse=True)
    weights = err**-2
    total = np.bincount(labels, weights)
    return (
        origin + (groups + 0.5) * width,
        np.bincount(labels, weights * flux) / total,
        total**-0.5,
    )


def main():
    cli = parser(__doc__)
    cli.add_argument("posterior", help="numeric NPZ archive described above")
    args = cli.parse_args()
    out = prepare(args.output_dir)
    from pytransit import QuadraticModel

    with np.load(args.posterior) as fit:
        samples, ldc = fit["samples"], fit["ldc"]
        P, Tc_TFOP = float(fit["period"]), float(fit["predicted_bjd"]) - 2450000
        Tce_TFOP, k_TFOP, delta_bic = (
            float(fit[key]) for key in ("epoch_error", "reference_k", "delta_bic")
        )
    if samples.ndim != 2 or samples.shape[1] != 11 or ldc.shape != (4, 2):
        raise ValueError(
            "Expected 11 posterior columns and four pairs of limb-darkening coefficients"
        )
    prefix = "TOI5671.01L-jd20220630_MuSCAT3"
    target_name = "TOI-5671.01"
    date4plot = "2022-Jun-30 UT"
    x, y, ye, amass, ttr = [], [], [], [], []
    for band in "griz":
        phot = Table.read(ROOT / "tfop" / f"{prefix}_{band}_measurements.csv")
        f = np.asarray(phot["Flux"])
        keep = np.abs(f - 1) < 5 * np.std(f)
        x.append(np.asarray(phot["BJD_TDB"])[keep] - 2450000)
        y.append(f[keep])
        ye.append(np.asarray(phot["Err"])[keep])
        amass.append(np.asarray(phot["Airmass"])[keep])
        model = QuadraticModel()
        model.set_data(x[-1])
        ttr.append(model)
    rng = np.random.default_rng(0)
    e = omega = 0.0
    Tc_med, lo, hi = percentiles(samples[:, 0])[:3]
    Tc_1h, Tc_1m = hi - Tc_med, Tc_med - lo
    b_med, a_Rs_med = np.median(samples[:, 1:3], axis=0)
    inc_med = math.acos(b_med / a_Rs_med)
    k_med = np.median(samples[:, 3:7], axis=0)
    d_med = np.median(samples[:, 7:11], axis=0)
    colors = ["blue", "green", "darkorange", "red"]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 6))
    fsize = 16
    for i, color in enumerate(colors):
        q = percentiles(samples[:, 3 + i])
        for low, high, alpha in [(1, 2, 0.5), (3, 4, 0.3), (5, 6, 0.1)]:
            ax0.errorbar(
                i,
                q[0],
                yerr=[[q[0] - q[low]], [q[high] - q[0]]],
                elinewidth=40,
                fmt="none",
                alpha=alpha,
                color=color,
            )

    ax0.axhline(k_TFOP, linestyle="dashed", color="black", label="TESS")

    ax0.set_xlim(-0.5, 3.5)
    ax0.set_xticks([0, 1, 2, 3])
    ax0.set_xticklabels(["g", "r", "i", "z_s"])
    ax0.set_ylabel("Radius ratio", fontsize=fsize * 1.5)
    fsize = 14

    ax0.text(
        0.0,
        1.12,
        target_name,
        horizontalalignment="left",
        verticalalignment="center",
        transform=ax0.transAxes,
        fontsize=fsize * 1.5,
    )
    ax0.text(
        0.0,
        1.05,
        "Chromatic-transit fit,  $\Delta$BIC (non-transit - transit) = {0:.1f}".format(
            delta_bic
        ),
        horizontalalignment="left",
        verticalalignment="center",
        transform=ax0.transAxes,
        fontsize=fsize,
    )

    ax1.set_title(date4plot + ", MuSCAT3", loc="right", fontsize=fsize * 1.2)
    ax0.set_xlabel("Band", labelpad=25, fontsize=fsize * 1.5)
    ax0.legend(loc="upper left")

    intt0 = int(np.min(samples[:, 0]))
    ax1.hist(samples[:, 0] - intt0, bins=10, zorder=5, label="Posterior")

    xmodel = np.linspace(Tc_TFOP - 4 * Tce_TFOP, Tc_TFOP + 4 * Tce_TFOP, 200)
    ymodel = 1500 * np.exp(-((xmodel - Tc_TFOP) ** 2) / Tce_TFOP**2)
    ax1.plot(xmodel - intt0, ymodel, label="Predict", zorder=5)

    Tc_text = "Tc (BJD) = {0:.5f} +{1:.5f} -{2:.5f}".format(
        2450000 + Tc_med, Tc_1h, Tc_1m
    )
    ax1.text(
        0.5,
        -0.3,
        Tc_text,
        horizontalalignment="center",
        verticalalignment="center",
        transform=ax1.transAxes,
    )

    ax1.set_xlabel("Tc (BJD - 245{0})".format(intt0), labelpad=25, fontsize=fsize * 1.5)
    ax1.legend()

    fig.savefig(
        out / f"{prefix}_griz_lcfit_chromatic.pdf", bbox_inches="tight", pad_inches=0.1
    )

    binsize = 600 / 86400.0
    ymin1 = 0.9
    ymax1 = 1.02
    ymin2 = 0.9
    ymax2 = 1.02

    bands = ["g-band", "r-band", "i-band", "z-band"]
    colors = ["blue", "green", "darkorange", "red"]

    d = np.zeros(4)
    k = np.zeros(4)
    nmodel = 100
    msize = 5
    fsize = 24

    fig, ax = plt.subplots(2, 4, figsize=(16, 12))
    plt.subplots_adjust(hspace=0.1, wspace=0)
    plt.rcParams["font.size"] = 16

    t0 = np.min(np.concatenate((x[0], x[1], x[2], x[3])))
    intt0 = int(t0)

    for i in range(4):
        tbin, ybin, yebin = bin_flux(x[i] - intt0, y[i], ye[i], binsize, t0)

        ax[0, i].plot(x[i] - intt0, y[i], ".k", alpha=0.1)
        ax[0, i].errorbar(tbin, ybin, yerr=yebin, fmt="ok", markersize=msize)

        xmodel = np.linspace(np.min(x[i]), np.max(x[i]), 200)
        ttr_model = QuadraticModel()
        ttr_model.set_data(xmodel)

        rand = rng.integers(len(samples), size=nmodel)

        for j in range(len(rand)):
            index = rand[j]
            Tc, b, a_Rs, k[0], k[1], k[2], k[3], d[0], d[1], d[2], d[3] = samples[
                index
            ][:]
            inc = math.acos(b / a_Rs)
            flux_tr = ttr[i].evaluate_ps(k[i], ldc[i], Tc, P, a_Rs, inc, e, omega)
            flux_tr_time = d[i] * (x[i] - Tc) * flux_tr
            c = np.polyfit(amass[i], (y[i] - flux_tr_time) / flux_tr, 1)

            ax[0, i].plot(
                x[i] - intt0,
                flux_tr * (np.polyval(c, amass[i]) + d[i] * (x[i] - Tc)),
                alpha=0.05,
                color=colors[i],
            )

        flux_tr = ttr[i].evaluate_ps(
            k_med[i], ldc[i], Tc_med, P, a_Rs_med, inc_med, e, omega
        )
        flux_tr_time = d_med[i] * (x[i] - Tc_med) * flux_tr
        c = np.polyfit(amass[i], (y[i] - flux_tr_time) / flux_tr, 1)
        ymodel = ttr_model.evaluate_ps(
            k_med[i], ldc[i], Tc_med, P, a_Rs_med, inc_med, e, omega
        )
        rms = np.std(
            y[i] - flux_tr * (np.polyval(c, amass[i]) + d_med[i] * (x[i] - Tc_med))
        )
        rms_text = "rms = {0:.4f}".format(rms)
        print(i, rms_text)

        tbin, ybin, yebin = bin_flux(
            x[i] - intt0,
            y[i] / (np.polyval(c, amass[i]) + d_med[i] * (x[i] - Tc_med)),
            ye[i],
            binsize,
            t0,
        )
        ax[1, i].plot(
            x[i] - intt0,
            y[i] / (np.polyval(c, amass[i]) + d_med[i] * (x[i] - Tc_med)),
            ".k",
            alpha=0.1,
        )
        ax[1, i].errorbar(tbin, ybin, yerr=yebin, fmt="ok", markersize=msize)

        ax[1, i].plot(xmodel - intt0, ymodel, color=colors[i], linewidth=3)

        ax[0, i].yaxis.set_minor_locator(AutoMinorLocator(5))
        ax[1, i].yaxis.set_minor_locator(AutoMinorLocator(5))
        ax[0, i].xaxis.set_minor_locator(AutoMinorLocator(5))
        ax[1, i].xaxis.set_minor_locator(AutoMinorLocator(5))
        ax[0, i].set_ylim(ymin1, ymax1)
        ax[1, i].set_ylim(ymin2, ymax2)

        tx = np.min(x[i]) + (np.max(x[i]) - np.min(x[i])) * 0.75
        ty = ymin1 + (ymax1 - ymin1) * 0.92
        ax[0, i].text(tx - intt0, ty, bands[i], color=colors[i], fontsize=fsize * 0.6)

        tx = np.min(x[i]) + (np.max(x[i]) - np.min(x[i])) * 0.02
        ty = ymin2 + (ymax2 - ymin2) * 0.9
        ax[1, i].text(tx - intt0, ty, "Detrended", fontsize=fsize * 0.6)
        ty = ymin2 + (ymax2 - ymin2) * 0.1
        ax[1, i].text(tx - intt0, ty, rms_text, fontsize=fsize * 0.6)
        ax[1, i].axhline(
            1 - k_TFOP**2, color="lightblue", linestyle="dashed", label="TESS"
        )

        if i == 0:
            ax[0, i].set_ylabel("Flux ratio", fontsize=fsize)
            ax[1, i].set_ylabel("Flux ratio", fontsize=fsize)
            ax[0, i].tick_params(labelsize=16)
            ax[1, i].tick_params(labelsize=16)
            ax[0, i].text(
                0.0,
                1.14,
                target_name,
                horizontalalignment="left",
                verticalalignment="center",
                transform=ax[0, i].transAxes,
                fontsize=fsize,
            )
            ax[0, i].text(
                0.0,
                1.05,
                "Chromatic-transit fit,  $\Delta$BIC (non-transit - transit) = {0:.1f}".format(
                    delta_bic
                ),
                horizontalalignment="left",
                verticalalignment="center",
                transform=ax[0, i].transAxes,
                fontsize=fsize * 0.6,
            )

        if i == 3:
            ax[0, i].set_title(
                date4plot + ", MuSCAT3", loc="right", fontsize=fsize * 0.8
            )

        if i > 0:
            ax[0, i].tick_params(
                labelleft=False, labelright=False, labeltop=False, labelsize=16
            )
            ax[1, i].tick_params(
                labelleft=False, labelright=False, labeltop=False, labelsize=16
            )

        ax[1, i].set_xlabel("BJD - 245{0}".format(intt0), labelpad=30, fontsize=fsize)

    ax[1, i].legend(loc="upper right", fontsize=12)

    fig.savefig(
        out / f"{prefix}_griz_lc_chromatic.pdf", bbox_inches="tight", pad_inches=0.1
    )


if __name__ == "__main__":
    main()
