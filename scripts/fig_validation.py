"""Render the manuscript diagnostics from notebooks/validation_revision.ipynb."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from matplotlib.patches import Circle
from figure_setup import ROOT, parser, prepare


def main():
    cli = parser(__doc__)
    cli.add_argument("--frame", type=Path, default=Path("/data/MuSCAT3/220630/ogg2m001-ep05-20220630-0307-e91.fits"))
    args = cli.parse_args()
    out = prepare(args.output_dir)
    data = ROOT / "data/validation"
    lc = pd.read_csv(data / "resolved_zs.csv")
    image, hdr = fits.getdata(args.frame, header=True)
    wcs = WCS(hdr)
    gaia = pd.read_csv(ROOT / "comove/TOI-5671_friends/TOI-5671.csv").iloc[:2]
    pixels = wcs.all_world2pix(gaia[["RA","DEC"]].values, 0)
    # Use the measured aperture centres on this exposure. FITS and matplotlib
    # pixel coordinates differ by one; verify both Gaia identifications.
    measured = np.array([[1342.858,664.849],[1338.776,690.799]])-1
    assert np.all(np.linalg.norm(measured-pixels,axis=1)<5)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    x,y=measured.mean(axis=0).astype(int)
    crop=image[y-54:y+54,x-54:x+54]
    ax.imshow(np.arcsinh((crop-np.median(crop))/np.std(crop)),origin="lower",cmap="gray",
              extent=(x-54.5,x+53.5,y-54.5,y+53.5))
    for pos,color,name in zip(measured,["tab:orange","tab:cyan"],["TOI-5671","TOI-5648"]):
        ax.add_patch(Circle(pos,10,fill=False,color=color))
        ax.text(pos[0]+11,pos[1],name,color=color,fontsize=10)
    ra,dec=gaia[["RA","DEC"]].iloc[0]
    origin=np.array([x-32,y+25])
    for direction,offset in [('N',[0,.001]),('E',[.001,0])]:
        du=wcs.all_world2pix([[ra+offset[0],dec+offset[1]]],0)[0]-pixels[0]
        end=origin+du/np.linalg.norm(du)*14
        ax.annotate(direction,origin,xytext=end,color="white",ha="center",fontsize=10,
                    arrowprops=dict(arrowstyle="<-",color="white"))
    ax.plot([x-43,x-43+5/hdr["PIXSCALE"]],[y-42]*2,color="white")
    ax.text(x-42,y-38,'5″',color="white",fontsize=11)
    ax.set_axis_off()
    for field,color,name in [('host','tab:orange','TOI-5671'),('neighbor','tab:cyan','TOI-5648')]:
        bx.scatter(lc.hours,lc[field],color=color,s=5,alpha=.35)
        means=lc.groupby(np.floor(lc.hours*6))[['hours',field]].mean()
        bx.plot(means.hours,means[field],'.-',color=color,label=name)
    bx.set(xlabel="Hours from predicted mid-transit",ylabel="Normalized differential flux")
    bx.legend(fontsize=12)
    fig.savefig(out/"resolved_pair.pdf")
    rv=pd.read_csv(data/"rv_residuals.csv")
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for ax,field in zip(axes,['rv_ms','residual_ms']):
        ax.errorbar(rv.bjd-2450000,rv[field],yerr=rv.err_ms,fmt='.',color='black')
    axes[0].plot(rv.bjd-2450000,rv.model_ms,'o',mfc='none',label='Posterior mean',color='tab:orange')
    axes[0].legend(fontsize=12)
    axes[0].set_ylabel("Relative RV (m/s)")
    axes[1].axhline(0,color='gray')
    axes[1].set(xlabel="BJD − 2450000",ylabel="Residual (m/s)")
    fig.savefig(out/"rv_nightly.pdf")
    fit=pd.read_csv(data/"chromatic_fit.csv")
    draws=pd.read_csv(data/"chromatic_bootstrap.csv.gz")
    fig,axs=plt.subplots(2,2,figsize=(10,6),sharex=True,sharey=True,constrained_layout=True)
    for ax,(band,d) in zip(axs.flat,fit.groupby("band",sort=False)):
        ax.scatter(d.hours,d.flux,s=4,alpha=.45)
        ax.plot(d.hours,d.model,color='black')
        ax.set_title(band)
    fig.supxlabel("Hours from predicted mid-transit")
    fig.supylabel("Relative flux")
    fig.savefig(out/"chromatic_curves.pdf")
    fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
    lo,mid,hi=np.quantile(draws[['kg','kr','ki','kz']],[.16,.5,.84],axis=0)
    ax.errorbar(list('griz'),mid,yerr=[mid-lo,hi-mid],fmt='o')
    ax.set(xlabel="MuSCAT3 passband",ylabel="Planet / star radius")
    fig.savefig(out/"chromatic_ratios.pdf")


if __name__ == "__main__":
    main()
