import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from plotbin.plot_velfield import plot_velfield
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib import gridspec
import matplotlib as mpl
mpl.rcParams['xtick.direction'] = 'in'
mpl.rcParams['ytick.direction'] = 'in'
from kinemetry import kinemetry
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
from pafit.fit_kinematic_pa import fit_kinematic_pa
#------------------------------------------------------------
def plot_kinemetry_profiles_velocity(k, fitcentre=False, name=None):
    """
    Based on the kinemetry results (passed in k), this routine plots radial
    profiles of the position angle (PA), flattening (Q), k1 and k5 terms.
    Last two plots are for X0,Y0 and systemic velocity

    """

    k0 = k.cf[:, 0]
    k1 = np.sqrt(k.cf[:, 1] ** 2 + k.cf[:, 2] ** 2)
    k5 = np.sqrt(k.cf[:, 5] ** 2 + k.cf[:, 6] ** 2)
    k51 = k5 / k1
    erk1 = (np.sqrt((k.cf[:, 1] * k.er_cf[:, 1]) ** 2 + (k.cf[:, 2] * k.er_cf[:, 2]) ** 2)) / k1
    erk5 = (np.sqrt((k.cf[:, 5] * k.er_cf[:, 5]) ** 2 + (k.cf[:, 6] * k.er_cf[:, 6]) ** 2)) / k5
    erk51 = (np.sqrt(((k5 / k1) * erk1) ** 2 + erk5 ** 2)) / k1

    fig, ax = plt.subplots(figsize=(7, 8))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 1])

    ax1 = plt.subplot(gs[0])
    ax1.errorbar(k.rad, k.pa, yerr=[k.er_pa, k.er_pa], fmt='--o', mec='k', mew=1.2, color='skyblue', mfc='skyblue',
                 capsize=3)
    ax1.set_ylabel('PA [deg]', fontweight='bold')
    if name:
        ax1.set_title(name, fontweight='bold')

    ax1.tick_params(axis='both', which='both', top=True, right=True)
    ax1.tick_params(axis='both', which='major', labelsize=10)
    ax1.yaxis.set_tick_params(length=6)
    ax1.xaxis.set_tick_params(width=2)
    ax1.yaxis.set_tick_params(width=2)
    ax1.xaxis.set_tick_params(length=6)
    ax1.tick_params(which='minor', length=3)
    ax1.tick_params(which='minor', width=1)
    ax1.tick_params(axis='both', which='both', top=True, right=True)
    for tick in ax1.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax1.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax1.spines[axis].set_linewidth(2)
    ax1.get_xaxis().set_ticklabels([])

    ax2 = plt.subplot(gs[1])
    ax2.errorbar(k.rad, k.q, yerr=[k.er_q, k.er_q], fmt='--o', mec='k', mew=1.2, color='skyblue', mfc='skyblue',
                 capsize=3)
    ax2.set_ylabel('Q ', fontweight='bold')
    # ax2.set_xlabel('R [arsces]')
    ax2.set_ylim(0, 1)
    if fitcentre:
        ax2.set_title('Velocity, fit centre', fontweight='bold')
    else:
        ax2.set_title('Velocity, fixed centre', fontweight='bold')

    ax2.tick_params(axis='both', which='both', top=True, right=True)
    ax2.tick_params(axis='both', which='major', labelsize=10)
    ax2.yaxis.set_tick_params(length=6)
    ax2.xaxis.set_tick_params(width=2)
    ax2.yaxis.set_tick_params(width=2)
    ax2.xaxis.set_tick_params(length=6)
    ax2.tick_params(which='minor', length=3)
    ax2.tick_params(which='minor', width=1)
    ax2.tick_params(axis='both', which='both', top=True, right=True)
    for tick in ax2.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax2.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax2.spines[axis].set_linewidth(2)
    ax2.get_xaxis().set_ticklabels([])

    ax3 = plt.subplot(gs[2])
    ax3.errorbar(k.rad, k1, yerr=[erk1, erk1], fmt='--o', mec='k', mew=1.2, color='skyblue', mfc='skyblue', capsize=3)
    ax3.set_ylabel('$k_1$ [km/s]', fontweight='bold')

    ax3.tick_params(axis='both', which='both', top=True, right=True)
    ax3.tick_params(axis='both', which='major', labelsize=10)
    ax3.yaxis.set_tick_params(length=6)
    ax3.xaxis.set_tick_params(width=2)
    ax3.yaxis.set_tick_params(width=2)
    ax3.xaxis.set_tick_params(length=6)
    ax3.tick_params(which='minor', length=3)
    ax3.tick_params(which='minor', width=1)
    ax3.tick_params(axis='both', which='both', top=True, right=True)
    for tick in ax3.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax3.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax3.spines[axis].set_linewidth(2)
    ax3.get_xaxis().set_ticklabels([])

    ax4 = plt.subplot(gs[3])
    ax4.errorbar(k.rad, k51, yerr=[erk51, erk51], fmt='--o', mec='k', mew=1.2, color='skyblue', mfc='skyblue',
                 capsize=3)
    ax4.set_ylabel('$k_{51}$', fontweight='bold')
    ax4.set_xlabel('R [arsces]', fontweight='bold')

    ax4.tick_params(axis='both', which='both', top=True, right=True)
    ax4.tick_params(axis='both', which='major', labelsize=10)
    ax4.yaxis.set_tick_params(length=6)
    ax4.xaxis.set_tick_params(width=2)
    ax4.yaxis.set_tick_params(width=2)
    ax4.xaxis.set_tick_params(length=6)
    ax4.tick_params(which='minor', length=3)
    ax4.tick_params(which='minor', width=1)
    ax4.tick_params(axis='both', which='both', top=True, right=True)
    for tick in ax4.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax4.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax4.spines[axis].set_linewidth(2)
    ax4.get_xaxis().set_ticklabels([])

    ax5 = plt.subplot(gs[4])
    ax5.errorbar(k.rad, k.xc, yerr=k.er_xc, fmt='--o', mec='k', mew=1.2, color='skyblue', mfc='skyblue', capsize=3,
                 label='Xc')
    ax5.errorbar(k.rad, k.yc, yerr=k.er_yc, fmt='--o', mec='k', mew=1.2, color='salmon', mfc='salmon', capsize=3,
                 label='Yc')
    ax5.set_ylabel('$X_c, Y_c$ [arsces]', fontweight='bold')
    ax5.set_xlabel('R [arsces]', fontweight='bold')
    ax5.legend()

    ax5.tick_params(axis='both', which='both', top=True, right=True)
    ax5.tick_params(axis='both', which='major', labelsize=10)
    ax5.yaxis.set_tick_params(length=6)
    ax5.xaxis.set_tick_params(width=2)
    ax5.yaxis.set_tick_params(width=2)
    ax5.xaxis.set_tick_params(length=6)
    ax5.tick_params(which='minor', length=3)
    ax5.tick_params(which='minor', width=1)
    ax5.tick_params(axis='both', which='both', top=True, right=True)
    for tick in ax5.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax5.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax5.spines[axis].set_linewidth(2)

    ax6 = plt.subplot(gs[5])
    ax6.errorbar(k.rad, k0, yerr=k.er_cf[:, 0], fmt='--o', mec='k', mew=1.2, color='skyblue', mfc='skyblue', capsize=3)
    ax6.hlines(np.median(k0), 5, 20, linestyles='dashed', colors='skyblue', label='median $V_{sys}$')
    ax6.set_ylabel('V$_{sys}$ [km/s]', fontweight='bold')
    ax6.set_xlabel('R [arsces]', fontweight='bold')
    ax6.legend()

    ax6.tick_params(axis='both', which='both', top=True, right=True)
    ax6.tick_params(axis='both', which='major', labelsize=10)
    ax6.yaxis.set_tick_params(length=6)
    ax6.xaxis.set_tick_params(width=2)
    ax6.yaxis.set_tick_params(width=2)
    ax6.xaxis.set_tick_params(length=6)
    ax6.tick_params(which='minor', length=3)
    ax6.tick_params(which='minor', width=1)
    ax6.tick_params(axis='both', which='both', top=True, right=True)
    for tick in ax6.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax6.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax6.spines[axis].set_linewidth(2)

    fig.tight_layout()

# ----------------------------------------------------------------------------
def plot_kinemetry_maps(xbin, ybin, velbin, k, sigma=False):
    """
    Based on the kinemetry results (k) and original coordinates (xbin,ybin) and
    the analysed moment (i.e. velocity), this routine plots the original moment
    (i.e. velocity) map with overplotted best fitted ellispes, reconstructed
    (rotation) map and a map based on the full Fourier analysis.

    """

    k0 = k.cf[:, 0]
    k1 = np.sqrt(k.cf[:, 1] ** 2 + k.cf[:, 2] ** 2)

    vsys = np.median(k0)
    if sigma:
        mx = np.max(k0)
        mn = np.min(k0)
        vsys = 0
    else:
        mx = np.max(k1)
        mn = -mx
        vsys = np.median(k0)

    tmp = np.where(k.velcirc < 123456789)

    fig, ax = plt.subplots(figsize=(12, 4))

    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1.06])

    ax1 = plt.subplot(gs[0])
    im1 = plot_velfield(xbin, ybin, velbin - vsys, colorbar=False, label='km/s', nodots=True, vmin=mn, vmax=mx)
    ax1.plot(k.Xellip, k.Yellip, ',', label='ellipse locations')
    ax1.set_ylabel('arcsec', fontweight='bold')
    ax1.set_xlabel('arcsec', fontweight='bold')
    if sigma:
        ax1.set_title('$\sigma$', fontweight='bold')
    else:
        ax1.set_title('V', fontweight='bold')
    ax1.legend()

    ax1.tick_params(axis='both', which='both', top=True, right=True)
    ax1.tick_params(axis='both', which='major', labelsize=10)
    ax1.yaxis.set_tick_params(length=6)
    ax1.xaxis.set_tick_params(width=2)
    ax1.yaxis.set_tick_params(width=2)
    ax1.xaxis.set_tick_params(length=6)
    ax1.tick_params(which='minor', length=3)
    ax1.tick_params(which='minor', width=1)
    for tick in ax1.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax1.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax1.spines[axis].set_linewidth(2)

    ax1 = plt.subplot(gs[1])
    im1 = plot_velfield(xbin[tmp], ybin[tmp], k.velcirc[tmp] - vsys, colorbar=False, label='km/s', nodots=True, vmin=mn,
                        vmax=mx)
    ax1.set_xlabel('arcsec', fontweight='bold')
    if sigma:
        ax1.set_title('$\sigma_0$', fontweight='bold')
    else:
        ax1.set_title('V$_{disk}$', fontweight='bold')
    ax1.plot(k.xc, k.yc, '+', label='(Xc,Yc)')
    ax1.legend()

    ax1.tick_params(axis='both', which='both', top=True, right=True)
    ax1.tick_params(axis='both', which='major', labelsize=10)
    ax1.yaxis.set_tick_params(length=6)
    ax1.xaxis.set_tick_params(width=2)
    ax1.yaxis.set_tick_params(width=2)
    ax1.xaxis.set_tick_params(length=6)
    ax1.tick_params(which='minor', length=3)
    ax1.tick_params(which='minor', width=1)
    for tick in ax1.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax1.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax1.spines[axis].set_linewidth(2)

    ax1 = plt.subplot(gs[2])
    im1 = plot_velfield(xbin[tmp], ybin[tmp], k.velkin[tmp] - vsys, colorbar=False, label='km/s', nodots=True, vmin=mn,
                        vmax=mx)
    divider = make_axes_locatable(ax1)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cb = fig.colorbar(im1, cax=cax)
    cb.ax.tick_params(labelsize=12, width=2)
    cb.set_ticks([mn, 0, mx], update_ticks=True)

    for axis in ['top', 'bottom', 'left', 'right']:
        cb.ax.spines[axis].set_linewidth(5)
    ax1.set_xlabel('arcsec', fontweight='bold')
    if sigma:
        ax1.set_title('$\sigma_{kin}$', fontweight='bold')
        cb.set_label('$\sigma$ [km/s]', fontweight='bold')
    else:
        ax1.set_title('V$_{kin}$', fontweight='bold')
        cb.set_label('V [km/s]', fontweight='bold')

    ax1.tick_params(axis='both', which='both', top=True, right=True)
    ax1.tick_params(axis='both', which='major', labelsize=10)
    ax1.yaxis.set_tick_params(length=6)
    ax1.xaxis.set_tick_params(width=2)
    ax1.yaxis.set_tick_params(width=2)
    ax1.xaxis.set_tick_params(length=6)
    ax1.tick_params(which='minor', length=3)
    ax1.tick_params(which='minor', width=1)
    for tick in ax1.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax1.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax1.spines[axis].set_linewidth(2)

    fig.tight_layout()


#---------------------------------------------------------------
def pa_and_k1_plot(k, axs, ypa_lim, ypa_tick, yk1_lim, yk1_tick, x_lim, x_tick,
                   pa1, pa2, pa3, pa4, counter_rotating = False, label_pad = None,
                   pa1_err = None, pa2_err = None, pa3_err = None, k_extra = None, r_extra = None, y_label = False, kpc_scale = None):
    '''
    After running kinemetry, plot the k1 and PA radial profile, also use pa1 and pa2 to represent the mean PA within
    or outside a specific radius and use pa1_err and pa2_err to represent the standard deviation from the mean PA.

    If the velocity field is flat and contains a CRC, then the kinemetry may find it difficult to switch the PA.
    So we run kienemtry for two times, with k represent the results inside the CRC and k_extra represents the results
    outside the CRC. The radius of the CRC can be predefined using r_extra such that the results of k outside r_extra
    will be replaced by the corresponding values of k_extra. When using k_extra to deal with CRC in a flat velocity field,
    please make sure k.rad = k_extra.rad.

    After running two kinemetry runs, please also check if the local minimum in k1 profiles in two runs are consistent or not.

    Parameters:
    - k: k = kinemetry().
    - axs: plot position, e,g, axs = [:, 0].
    - ypa_lim: axs limit.
    - ypa_tick: axs tick.
    - yk1_lim: axs limit.
    - yk1_tick: axs tick.
    - x_lim: axs limit.
    - x_tick: axs tick.
    - pa1: first pa dashed line indicating the average pa within or outside a radius.
    - pa2: second pa dashed line indicating the average pa within or outside a radius
    - pa3: third pa solid line indicating the photometric major axis.
    - pa4: fourth pa solid line indicating the photometric pa + 180.
    - counter_rotating: if the kdc is counter rotating, shift the PA range to (-180, 180).
    - label_pad: label pad for the label PA.
    - pa1_err: error bar on the PA1 range.
    - pa2_err: error bar on the PA2 range.
    - pa3_err: error bar on the PA3 range, obtained via Monte Carlo using the flux err.
    - k_extra: an extra kinemetry run focusing on the velocity field outside a specific radius of r_extra.
    - r_extra: when k_extra is not None, replace the k.pa and k.er_pa with the corresponding values
               given by k_extra when k.rad > r_extra. r_extra is in the unit of pixel.
    - kpc_scale: physical scale in kpc per arcsec for each galaxy (for plotting the kpc axis).
    Returns:
    - None

    '''

    # k1 coefficient.
    k1 = np.sqrt(k.cf[:, 1] ** 2 + k.cf[:, 2] ** 2)

    # error of k1.
    erk1 = (np.sqrt((k.cf[:, 1] * k.er_cf[:, 1]) ** 2 + (k.cf[:, 2] * k.er_cf[:, 2]) ** 2)) / k1

    # another kinemetry run to deal with CRC in a flat velocity field in which only one kinemetry run may find it difficult to switch the PA.
    if (k_extra is not None) and (r_extra is not None):
        # prepare pa and er_pa arrays for merging.
        rad_ini = np.asarray(k.rad).copy()
        pa_ini = np.asarray(k.pa).copy()
        er_pa_ini = np.asarray(k.er_pa).copy()

        # the corresponding values for a second kinemetry run for replacing.
        rad_extra = np.asarray(k_extra.rad)
        pa_extra = np.asarray(k_extra.pa)
        er_pa_extra = np.asarray(k_extra.er_pa)

        # make sure that the radial steps are consistent across two kinemetry runs.
        if rad_ini.shape == rad_extra.shape and np.allclose(rad_ini, rad_extra, atol = 1e-6, rtol = 1e-6):
            # replace the results of k outside r_extra with the corresponding results of k_extra.
            mask_replace = rad_ini > r_extra

            # check if a reasonable r_extra value is provided and make the replacement.
            if np.any(mask_replace):
                pa_ini[mask_replace] = pa_extra[mask_replace]
                er_pa_ini[mask_replace] = er_pa_extra[mask_replace]

                k.pa = pa_ini
                k.er_pa = er_pa_ini

            else:
                raise ValueError('no k.rad > r_extra. Please use a smaller r_extra value.')

        else:
            raise ValueError('the radial steps of the two kinemetry runs do not match!')

    # pa in kinemetry is defined from north to receding side.
    if counter_rotating:
        # shift PA by 180 degrees and wrap into [-180, 180].
        pa = (k.pa + 180) % 360
        pa[pa > 180] -= 360
        axs[0].errorbar(k.rad * 0.5, pa, yerr = k.er_pa, fmt = 'o', color = 'black', ecolor = 'black',
                        capsize = 2, markersize = 2)
        axs[0].plot(k.rad * 0.5, pa, color = 'grey', linewidth = 1)
    else:
        axs[0].errorbar(k.rad * 0.5, k.pa, yerr = k.er_pa, fmt = 'o', color = 'black', ecolor = 'black',
                        capsize = 2, markersize = 2)
        axs[0].plot(k.rad * 0.5, k.pa, color = 'grey', linewidth = 1)

    # two dashed line indicating the mean PA.
    axs[0].axhline(y = pa1, color = 'grey', linestyle = 'dotted', linewidth = 1, zorder = 2)
    axs[0].axhline(y = pa2, color = 'grey', linestyle = 'dotted', linewidth = 1, zorder = 2)
    # one solid line indicating the photometric PA.
    axs[0].axhline(y = pa3, color = '#87CEFA', linestyle = 'solid', linewidth = 1, alpha = 0.8, zorder = 1)
    # another solid line indicating the photometric PA + 180.
    axs[0].axhline(y = pa4, color = '#87CEFA', linestyle = 'solid', linewidth = 1, alpha = 0.8, zorder = 1)

    if pa3_err is not None:
        axs[0].errorbar(
            x = 0.2 * x_lim[1], y=pa3, yerr=pa3_err,
            fmt='none', ecolor='#87CEFA',
            capsize=2, zorder=3
        )
        axs[0].errorbar(
            x = 0.8 * x_lim[1], y=pa4, yerr=pa3_err,
            fmt='none', ecolor='#87CEFA',
            capsize=2, zorder=3
        )

    # If errors provided, draw shaded ±err bands (use x_lim to create x-range).
    xs = np.linspace(x_lim[0], x_lim[1], 1000)
    if pa1_err is not None and pa1_err > 0:
        axs[0].fill_between(xs, pa1 - pa1_err, pa1 + pa1_err, alpha = 0.1, edgecolor = None, facecolor = 'grey', linewidth = 0)
    if pa2_err is not None and pa2_err > 0:
        axs[0].fill_between(xs, pa2 - pa2_err, pa2 + pa2_err, alpha = 0.1, edgecolor = None, facecolor = 'grey', linewidth = 0)

    # y label, lim and ticks.
    if y_label == True:
          axs[0].set_ylabel(r'$\mathrm{PA}_\bigstar$ (degrees)', fontsize = 14, labelpad = label_pad)
    axs[0].set_ylim(ypa_lim)
    axs[0].set_yticks(np.arange(*ypa_tick))

    # x lim and ticks.
    axs[0].set_xlim(x_lim)
    axs[0].set_xticks(np.arange(*x_tick))

    # add major ticks.
    axs[0].tick_params(axis = 'x', which = 'both', labelbottom = False, length = 4, width = 1, direction = 'in')

    # add minor ticks.
    axs[0].xaxis.set_minor_locator(AutoMinorLocator())
    axs[0].yaxis.set_minor_locator(AutoMinorLocator())
    axs[0].tick_params(axis = 'both', which = 'minor', length = 2, width = 1, direction = 'in')

    # k1 versus rad plot.
    axs[1].errorbar(k.rad * 0.5, k1, yerr = erk1, fmt = 'o', color = 'black', ecolor = 'black',
                    capsize = 2, markersize = 2)
    axs[1].plot(k.rad * 0.5, k1, color = 'grey', linewidth = 1)
    axs[1].set_xlabel('Radius (arcsec)', fontsize = 14)
    if y_label == True:
          axs[1].set_ylabel(r'$k_1$ (km s$^{-1}$)', fontsize = 14, labelpad = 21)
    axs[1].set_xlim(x_lim)
    axs[1].set_xticks(np.arange(*x_tick))
    axs[1].set_ylim(yk1_lim)
    axs[1].set_yticks(np.arange(*yk1_tick))

    # add major ticks.
    axs[1].tick_params(axis = 'x', which = 'both', labelbottom = True, length = 4, width = 1, direction = 'in')
    # add minor ticks.
    axs[1].xaxis.set_minor_locator(AutoMinorLocator())
    axs[1].yaxis.set_minor_locator(AutoMinorLocator())
    axs[1].tick_params(axis = 'both', which = 'minor', length = 2, width = 1, direction = 'in')

    # Add the top x-axis in kpc.
    if kpc_scale is not None:
        ax_top = axs[0].secondary_xaxis(
            'top',
            functions=(lambda x: x * kpc_scale,
                       lambda x: x / kpc_scale)
        )

        ax_top.set_xlabel(r'$r$ (kpc)', fontsize=14)
        ax_top.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax_top.tick_params(axis='x', which='major',
                           labelsize=14, length=4,
                           width=1, direction='in')

        ax_top.xaxis.set_minor_locator(AutoMinorLocator())
        ax_top.tick_params(axis='x', which='minor',
                           length=2, width=1, direction='in')

    axs[0].set_box_aspect(1)
    axs[1].set_box_aspect(1)
#--------------------------------------------------------------------------------
def inv_var_mean(values, sigmas):
    '''
    Inverse-variance weighted mean.

    Parameters:

    - values : array-like Measurements.
    - sigmas : array-like 1-sigma uncertainties for each measurement (same length as values).

    Returns:

    - mean : float, inverse-variance weighted mean.
    - sigma_mean : float, 1-sigma uncertainty of the weighted mean.
    '''

    values = np.asarray(values, dtype = float)
    sigmas = np.asarray(sigmas, dtype = float)

    weights = 1.0 / (sigmas**2)

    mean = (weights * values).sum() / weights.sum()
    sigma_mean = (1.0 / weights.sum())**0.5

    return mean, sigma_mean

#----------------------------------------------------------------
def inside_radius_mask(x, y, radius, center = (0, 0)):
    '''
    Before using k_extra, it would be better to use this function to mask the CRC or the main stellar body and get an
    estimation of the pa for the corresponding regions using the fit_kinematic_pa code, which would be convenient for
    setting the range of PA when using kinemetry.

    Parameters:
    - x: x-coordinate in pixel.
    - y: y-coordinate in pixel.
    - radius: within this radius of the circle, the data will be extracted. The unit is in pixel.
    - center: galaxy center coordinate in pixel.

    Returns:
    - the mask.
    '''

    x0, y0 = center
    r = np.sqrt((x - x0)**2 + (y - y0)**2)

    return r <= radius

#-----------------------------------------------------------------
fig, axs = plt.subplots(2, 6, figsize = (20, 5), gridspec_kw = {'hspace': 0, 'wspace': 0})
#---------------------------------------------------------------
# 7969.
csv_file = pd.read_csv('7969/kinematic/7969_quality_cut_stellar_velocity_map.csv')

xbin = csv_file['x_arcsec'].values
ybin = csv_file['y_arcsec'].values
velbin = csv_file['vel'].values
er_velbin = csv_file['vel_err'].values

'''
mask = inside_radius_mask(xbin, ybin, 4)

x_mask = xbin[~mask]
y_mask = ybin[~mask]
vel_mask = velbin[~mask]
er_vel_mask = er_velbin[~mask]

vel_corr = vel_mask - np.median(vel_mask)

plt.clf()

fit_kinematic_pa(x = x_mask, y = y_mask, vel = vel_corr, dvel = er_vel_mask, plot = True, quiet = False, debug = False)
plt.pause(1)
'''

# by using the fit_kinematic_pa code, we estimate the pa in the CRC to be 139.5 +/- 36.5 degrees and the pa for the main stellar body to be 116.5 +/- 35.5 degrees.
k_7969 = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.8, 1],
                   rangePA = [130, 150], npa = 41, nq = 41, plot = False, scale = 1, ring = 0.2, cover = 0.5)

#plot_kinemetry_profiles_velocity(k_7969)
#plot_kinemetry_maps(xbin, ybin, velbin, k_7969)
#plt.show()

k_7969_extra = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.8, 1],
                   rangePA = [-50, -30], npa = 41, nq = 41, plot = False, scale = 1, ring = 0.2, cover = 0.5)

#plot_kinemetry_profiles_velocity(k_7969_extra)
#plot_kinemetry_maps(xbin, ybin, velbin, k_7969_extra)
#plt.show()

pa_and_k1_plot(k_7969, axs = axs[:, 0], ypa_lim = [-100, 175], ypa_tick = (-100, 175, 50), yk1_lim = [0, 50], yk1_tick = (0, 50, 10),
               x_lim = [0, 4.5], x_tick = (0, 4.5, 1), pa1 = np.mean(k_7969.pa[:3]), pa2 = np.mean(k_7969_extra.pa[-4:]), pa3 = -24.2, pa4 = 155.8,
               label_pad = 0,
               k_extra = k_7969_extra, r_extra = 4, y_label=True, kpc_scale = 1.612, pa3_err = 6.72)

print('7969 pa:', np.mean(k_7969.pa[:3]), np.mean(k_7969_extra.pa[-4:]))

axs[0, 0].set_title('Galaxy 7969', fontsize = 14, fontweight = 'bold')

#-------------------------------------------------------------------------------------------------------------------
# 143287
csv_file = pd.read_csv('143287/kinematic/143287_quality_cut_stellar_velocity_map.csv')

xbin = csv_file['x_arcsec'].values
ybin = csv_file['y_arcsec'].values
velbin = csv_file['vel'].values
er_velbin = csv_file['vel_err'].values

'''
mask = inside_radius_mask(xbin, ybin, 4)

x_mask = xbin[~mask]
y_mask = ybin[~mask]
vel_mask = velbin[~mask]
er_vel_mask = er_velbin[~mask]

vel_corr = vel_mask - np.median(vel_mask)

plt.clf()

fit_kinematic_pa(x = x_mask, y = y_mask, vel = vel_corr, dvel = er_vel_mask, plot = True, quiet = False, debug = False)
plt.pause(1)
'''

# by using the fit_kinematic_pa code, we estimate the pa in the CRC to be 65.5 +/- 31.8 degrees and the pa for the main stellar body to be 20 +/- 46.2 degrees.
k_143287 = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.53, 0.73],
                     rangePA = [10, 50], npa = 41, nq = 41, plot = False, scale = 1, ring = 0.3, cover = 0.2)

#plot_kinemetry_profiles_velocity(k_143287)
#plot_kinemetry_maps(xbin, ybin, velbin, k_143287)
#plt.show()

k_143287_extra = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.53, 0.73],
                     rangePA = [-170, -130], npa = 41, nq = 41, plot = False, scale = 1, ring = 0.3, cover = 0.2)

#plot_kinemetry_profiles_velocity(k_143287_extra)
#plot_kinemetry_maps(xbin, ybin, velbin, k_143287_extra)
#plt.show()

pa_and_k1_plot(k_143287, axs = axs[:, 1], ypa_lim = [-200, 75], ypa_tick = (-200, 76, 50), yk1_lim = [0, 120], yk1_tick = (0, 120, 20),
               x_lim = [0, 6.5], x_tick = (0, 6.5, 1), pa1 = np.mean(k_143287.pa[:4]), pa2 = np.mean(k_143287_extra.pa[-6:]), pa3 = -142.99, pa4 = 37.01,
               label_pad = 0,
               k_extra = k_143287_extra, r_extra = 5, kpc_scale = 0.904, pa3_err = 2.04)

print('143287 pa:', np.mean(k_143287.pa[:4]), np.mean(k_143287_extra.pa[-6:]))

axs[0, 1].set_title('Galaxy 143287', fontsize = 14, fontweight = 'bold')
#------------------------------------------------------------------------------------------------------------------
# 227266.
csv_file = pd.read_csv('227266/kinematic/227266_quality_cut_stellar_velocity_map.csv')

xbin = csv_file['x_arcsec'].values
ybin = csv_file['y_arcsec'].values
velbin = csv_file['vel'].values
er_velbin = csv_file['vel_err'].values

k_227266 = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.79, 0.99],
                     rangePA = [0, 200], npa = 41, nq = 41, plot = False, scale = 1, ring = 0.5, cover = 0.9)

#plot_kinemetry_profiles_velocity(k_227266)
#plot_kinemetry_maps(xbin, ybin, velbin, k_227266)
#plt.show()

pa_and_k1_plot(k_227266, axs = axs[:, 2], ypa_lim = [0, 250], ypa_tick = (0, 255, 50), yk1_lim = [0, 25], yk1_tick = (0, 25, 5),
               x_lim = [0, 7.5], x_tick = (0, 7.5, 1), pa1 = np.mean(k_227266.pa[:5]), pa2 = np.mean(k_227266.pa[-6:]), pa3 = 53.61, pa4 = 233.61,
               label_pad = 0, kpc_scale = 0.504, pa3_err = 2.82)

print('227266 pa:', np.mean(k_227266.pa[:5]), np.mean(k_227266.pa[-6:]))

axs[0, 2].set_title('Galaxy 227266', fontsize = 14, fontweight = 'bold')

#----------------------------------------------------------------------------------------------------------------------
# 230776.
csv_file = pd.read_csv('230776/kinematic/230776_quality_cut_stellar_velocity_map.csv')

xbin = csv_file['x_arcsec'].values
ybin = csv_file['y_arcsec'].values
velbin = csv_file['vel'].values
er_velbin = csv_file['vel_err'].values

k_230776 = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.56, 0.76],
                     rangePA = [-90, 90], npa = 41, nq = 41, plot = False, scale = 1, ring = 1.5)

#plot_kinemetry_profiles_velocity(k_230776)
#plot_kinemetry_maps(xbin, ybin, velbin, k_230776)
#plt.show()

pa_and_k1_plot(k_230776, axs = axs[:, 3], ypa_lim = [-100, 125], ypa_tick = (-100, 125, 50), yk1_lim = [0, 35], yk1_tick = (0, 35, 5),
               x_lim = [0, 8.5], x_tick = (0, 8.5, 1), pa1 = np.mean(k_230776.pa[:7]), pa2 = np.mean(k_230776.pa[-5:]), pa3 = -76.96, pa4 = 103.04,
               label_pad = 0, kpc_scale = 0.405, pa3_err = 0.76)

print('230776 pa:', np.mean(k_230776.pa[:7]), np.mean(k_230776.pa[-5:]))

axs[0, 3].set_title('Galaxy 230776', fontsize = 14, fontweight = 'bold')

#-----------------------------------------------------------------------------------------------------------------------
# 300787
csv_file = pd.read_csv('300787/kinematic/300787_quality_cut_stellar_velocity_map.csv')

xbin = csv_file['x_arcsec'].values
ybin = csv_file['y_arcsec'].values
velbin = csv_file['vel'].values
er_velbin = csv_file['vel_err'].values

'''
mask = inside_radius_mask(xbin, ybin, 4)

x_mask = xbin[~mask]
y_mask = ybin[~mask]
vel_mask = velbin[~mask]
er_vel_mask = er_velbin[~mask]

vel_corr = vel_mask - np.median(vel_mask)

plt.clf()

fit_kinematic_pa(x = x_mask, y = y_mask, vel = vel_corr, dvel = er_vel_mask, plot = True, quiet = False, debug = False)
plt.pause(1)

'''

# by using the fit_kinematic_pa code, we estimate the pa in the CRC to be 140 +/- 62.3 degrees and the pa for the main stellar body to be 124 +/- 6.8 degrees.
k_300787 = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.64, 0.84],
                     rangePA = [110, 170], npa = 41, nq = 41, plot = False, scale = 1, ring = 0.6, cover = 0.5)

#plot_kinemetry_profiles_velocity(k_300787)
#plot_kinemetry_maps(xbin, ybin, velbin, k_300787)
#plt.show()

k_300787_extra = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.64, 0.84],
                     rangePA = [-70, -10], npa = 41, nq = 41, plot = False, scale = 1, ring = 0.6, cover = 0.5)

#plot_kinemetry_profiles_velocity(k_300787_extra)
#plot_kinemetry_maps(xbin, ybin, velbin, k_300787_extra)
#plt.show()

pa_and_k1_plot(k_300787, axs = axs[:, 4], ypa_lim = [-90, 180], ypa_tick = (-90, 185, 45), yk1_lim = [0, 120], yk1_tick = (0, 120, 20),
               x_lim = [0, 6.5], x_tick = (0, 6.5, 1), pa1 = np.mean(k_300787.pa[:4]), pa2 = np.mean(k_300787_extra.pa[-5:]), pa3 = -54.21, pa4 = 125.79,
               label_pad = 0,
               k_extra = k_300787_extra, r_extra = 5.5, kpc_scale = 0.866, pa3_err = 2.17)

print('300787 pa:', np.mean(k_300787.pa[:4]), np.mean(k_300787_extra.pa[-5:]))

axs[0, 4].set_title('Galaxy 300787', fontsize = 14, fontweight = 'bold')

#-----------------------------------------------------------------------------------------------------------------------
# 9239900248
csv_file = pd.read_csv('9239900248/kinematic/9239900248_quality_cut_stellar_velocity_map.csv')

xbin = csv_file['x_arcsec'].values
ybin = csv_file['y_arcsec'].values
velbin = csv_file['vel'].values
er_velbin = csv_file['vel_err'].values

'''
mask = inside_radius_mask(xbin, ybin, 6)

x_mask = xbin[~mask]
y_mask = ybin[~mask]
vel_mask = velbin[~mask]
er_vel_mask = er_velbin[~mask]

vel_corr = vel_mask - np.median(vel_mask)

plt.clf()

fit_kinematic_pa(x = x_mask, y = y_mask, vel = vel_corr, dvel = er_vel_mask, plot = True, quiet = False, debug = False)
plt.pause(1)
'''

# by using the fit_kinematic_pa code, we estimate the pa in the CRC to be 38.0 +/- 15.2 degrees and the pa for the main stellar body to be 34.5 +/- 36.8 degrees.
k_9239900248 = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.47, 0.67],
                         rangePA = [-160, -130], npa = 41, nq = 41, plot = False, scale = 1, ring = 0.2, cover = 0.20)

#plot_kinemetry_profiles_velocity(k_9239900248)
#plot_kinemetry_maps(xbin, ybin, velbin, k_9239900248)
#plt.show()

k_9239900248_extra = kinemetry(xbin = xbin, ybin = ybin, moment = velbin, error = er_velbin, x0 = np.median(xbin), y0 = np.median(ybin), rangeQ = [0.47, 0.67],
                         rangePA = [20, 50], npa = 41, nq = 41, plot = False, scale = 1, ring = 0.2, cover = 0.20)

#plot_kinemetry_profiles_velocity(k_9239900248_extra)
#plot_kinemetry_maps(xbin, ybin, velbin, k_9239900248_extra)
#plt.show()

pa_and_k1_plot(k_9239900248, axs = axs[:, 5], ypa_lim = [-180, 45], ypa_tick = (-180, 45, 40), yk1_lim = [0, 120], yk1_tick = (0, 120, 20),
               x_lim = [0, 6.5], x_tick = (0, 6.5, 1), pa1 = np.mean(k_9239900248.pa[:4]), pa2 = np.mean(k_9239900248_extra.pa[-6:]), pa3 = 33.03, pa4 = -146.79,
               label_pad = 0,
               k_extra = k_9239900248_extra, r_extra = 5, kpc_scale = 1.213, pa3_err = 0.68)

print('9239900248 pa:', np.mean(k_9239900248.pa[:4]), np.mean(k_9239900248_extra.pa[-6:]))

axs[0, 5].set_title('Galaxy 9239900248', fontsize = 14, fontweight = 'bold')

#-----------------------------------------------------------------------------------------------------------------------
# same axis ratio.
axs[0, 0].set_box_aspect(1)
axs[0, 1].set_box_aspect(1)
axs[0, 2].set_box_aspect(1)
axs[0, 3].set_box_aspect(1)
axs[0, 4].set_box_aspect(1)
axs[0, 5].set_box_aspect(1)
axs[1, 0].set_box_aspect(1)
axs[1, 1].set_box_aspect(1)
axs[1, 2].set_box_aspect(1)
axs[1, 3].set_box_aspect(1)
axs[1, 4].set_box_aspect(1)
axs[1, 5].set_box_aspect(1)

for ax in axs.flat:
    ax.tick_params(axis='both', which='major', labelsize=14)

plt.savefig('final/kdc_size.png', dpi = 300, bbox_inches = 'tight')
plt.show()