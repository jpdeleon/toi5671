"""Reproject the POSS red plate onto the MuSCAT3 exposure, following fig_archival_imaging.ipynb."""

from figure_setup import parser, prepare


def main():
    cli = parser(__doc__)
    cli.add_argument(
        "poss", type=str, help="POSS-I red DSS FITS cutout centered on the binary"
    )
    cli.add_argument("muscat", type=str, help="ogg2m001-ep05-20220630-0307-e91.fits")
    args = cli.parse_args()
    out = prepare(args.output_dir)
    import numpy as np
    import matplotlib.pyplot as pl
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.visualization.wcsaxes import WCSAxes
    from astropy.visualization import ZScaleInterval
    from reproject import reproject_interp
    import astropy.units as u
    from astropy.time import Time
    from astropy.coordinates import SkyCoord, Distance

    # http://simbad.cds.unistra.fr/simbad/sim-id?Ident=%404021340&Name=LSPM%20J2049%2b3336&submit=submit
    hms = "14:04:02.21"
    dms = "+38:37:05.99"
    pmra = -44.6441 * u.mas / u.yr
    pmdec = 15.0831 * u.mas / u.yr
    rv = 1 * u.km / u.second
    distance = Distance(parallax=6.07 * u.mas)
    # ra, dec, pmra, pmdec, distance, rv

    c = SkyCoord(
        f"{hms} {dms}",
        unit=("hourangle", "degree"),
        distance=distance,
        pm_ra_cosdec=pmra,
        pm_dec=pmdec,
        radial_velocity=rv,
        frame="icrs",
        obstime="J2000",
    )
    # 2022-(2022-1951)//2 = 1986
    c1987 = c.apply_space_motion(new_obstime=Time("1987-06-01 00:00"))
    hdu1 = fits.open(args.poss)[0]
    hdu2 = fits.open(args.muscat)[0]
    wcs = WCS(hdu2.header)
    xp, yp = wcs.world_to_pixel(c1987)
    x, y = int(xp), int(yp)
    # Historical notebook crop used 150 pixels in each direction.
    cut = np.s_[y - 150 : y + 150, x - 150 : x + 150]
    dcrop, wcscrop = hdu2.data[cut], wcs[cut]
    projected_img, _ = reproject_interp(
        hdu1, wcscrop, shape_out=dcrop.shape, order="nearest-neighbor"
    )
    interval = ZScaleInterval(contrast=0.1)
    cmap = "gray"
    fig = pl.figure(figsize=(10, 5), constrained_layout=False)

    grid = fig.add_gridspec(1, 2)
    ax = fig.add_axes(WCSAxes(fig, grid[0].get_position(fig), wcs=wcscrop))
    zmin, zmax = interval.get_limits(projected_img)
    ax.imshow(projected_img, origin="lower", vmin=zmin, vmax=zmax, cmap=cmap)

    ax.grid(True)

    coord_format = "dd:mm:ss"
    ax.coords[1].set_major_formatter(coord_format)
    ax.coords[0].set_major_formatter(coord_format)
    ax.set_ylabel("Dec")
    ax.set_xlabel("RA")

    filt1 = hdu1.header["FILTER"] if hdu1.header["FILTER"] is not None else "red"
    title = f"{hdu1.header['SURVEY']} ({filt1})\n"
    title += f"{hdu1.header['DATE-OBS'][:10]}"
    ax.set_title(title)

    ax = fig.add_axes(WCSAxes(fig, grid[1].get_position(fig), wcs=wcscrop))

    zmin, zmax = interval.get_limits(dcrop)
    ax.imshow(dcrop, origin="lower", vmin=zmin, vmax=zmax, cmap="gray")

    ax.grid(True)

    ax.coords[1].set_major_formatter(coord_format)
    ax.coords[0].set_major_formatter(coord_format)
    ax.coords["dec"].set_axislabel_position("r")
    ax.coords["dec"].set_ticklabel_position("r")
    ax.coords["dec"].set_axislabel("Dec")
    ax.set_xlabel("RA")

    title = f"MuSCAT3 ({hdu2.header['FILTER1']})\n"
    title += f"{hdu2.header['DATE-OBS'][:10]}"
    ax.set_title(title)

    color = "y"
    baseline = int(hdu2.header["DATE-OBS"][:4]) - int(hdu1.header["DATE-OBS"][:4])
    pm = np.hypot(pmra, pmdec)  # mas/yr
    offset = (pm * baseline * u.yr).to(u.arcsec)
    text = r"$\Delta \theta$=" + f'{offset.value:.2f}"'
    ax.text(0.05, 0.1, text, transform=ax.transAxes, c=color, fontsize=24)
    fig.savefig(out / "archival_imaging.png", dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main()
