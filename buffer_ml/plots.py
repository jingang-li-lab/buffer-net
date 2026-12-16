"""Plotting helpers: the common figure style (plot_style, subplots, colorbar), parity plot, buffer type,
t-SNE (from the old main.py), Taylor diagram (sample.py)."""
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from sklearn.manifold import TSNE

from .data import ionization_site

CM = 2.54
AX_W, AX_H = 4.5, 3.5            # cm, every axis of every figure
CMAP = "PuBu"
COLORS = ["#9DBAD2", "#FE9C9D", "#98C897", "#9C6BA3", "#F6B26B"]   # categorical (train, test, ...)


def plot_style():
    """Arial 7 pt, inward ticks, 600 dpi, tight bounding box: set once for the whole pipeline (main.py)."""
    plt.rcParams.update({
        "font.size": 7, "font.family": "sans-serif", "font.sans-serif": "Arial", "font.weight": "normal",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "axes.labelpad": 2, "axes.labelsize": 8,
        "legend.fontsize": 6, "legend.frameon": False, "legend.labelspacing": 0.2, "legend.handlelength": 1.5,
        "legend.columnspacing": 1,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.dpi": 600,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.formatter.limits": (-2, 3),
    })


def figure(nrows=1, ncols=1, wspace=1.4, hspace=1.2) -> Figure:
    """Empty figure laid out for an nrows x ncols grid of AX_W x AX_H cm axes, `wspace` / `hspace` cm apart.
    The figure size follows from the grid; the margins are trimmed on saving (savefig.bbox = tight)."""
    left, right, bottom, top = 1.5, 0.5, 1.2, 0.5
    w = left + ncols * AX_W + (ncols - 1) * wspace + right
    h = bottom + nrows * AX_H + (nrows - 1) * hspace + top
    fig = plt.figure(figsize=(w / CM, h / CM))
    fig.subplots_adjust(left=left / w, right=1 - right / w, bottom=bottom / h, top=1 - top / h,
                        wspace=wspace / AX_W, hspace=hspace / AX_H)
    return fig


def subplots(nrows=1, ncols=1, wspace=1.4, hspace=1.2, **kw) -> tuple[Figure, Any]:
    """plt.subplots with AX_W x AX_H cm axes (see figure). The axes are typed Any: a single Axes, or an ndarray of
    them, depending on nrows / ncols / squeeze."""
    fig = figure(nrows, ncols, wspace, hspace)
    return fig, fig.subplots(nrows, ncols, **kw)


def colorbar(ax, mappable, label):
    """Colour bar right of `ax`, outside it, so that the axis keeps its size."""
    cb = ax.figure.colorbar(mappable, cax=ax.inset_axes([1.03, 0, 0.04, 1]))
    cb.set_label(label)
    return cb


def parity_plot(groups, path, label, text):
    """Actual vs predicted with a y = x reference line. groups: [(actual, predicted, legend label, color)]."""
    fig, ax = subplots()
    allv = np.concatenate([np.concatenate([a, p]) for a, p, _, _ in groups])
    lo, hi = allv.min(), allv.max()
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=0.6, zorder=1)
    for a, p, name, color in groups:
        ax.scatter(a, p, s=12, color=color, edgecolor="black", linewidth=0.3, label=name, zorder=2)
    ax.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad), xlabel=f"Actual {label}", ylabel=f"Predicted {label}")
    ax.legend(loc="lower right")
    ax.text(0.04, 0.95, text, transform=ax.transAxes, va="top", fontsize=6)
    fig.savefig(path)
    plt.close(fig)


TSNE_EXCLUDE = {"Ammonia"}
TYPE_MARKERS = {"Primary amine": "o", "Secondary amine": "s", "Tertiary amine": "^", "Aromatic amine": "D",
                "Phenol": "v", "Carboxylic acid": "P", "Other": "X"}
TYPE_SHORT = {"Primary amine": "1° amine", "Secondary amine": "2° amine", "Tertiary amine": "3° amine",
              "Aromatic amine": "Ar amine", "Phenol": "Phenol", "Carboxylic acid": "Acid", "Other": "Other"}


def buffer_type(mol, name):
    """Buffer class from its ionization site (data.ionization_site): amines split by the number of N-H."""
    idx, rule = ionization_site(name, mol)
    if rule == "aliphatic amine":
        return {2: "Primary amine", 1: "Secondary amine", 0: "Tertiary amine"}.get(mol.GetAtomWithIdx(idx).GetTotalNumHs(), "Primary amine")
    return {"aromatic amine": "Aromatic amine", "phenol O": "Phenol", "carboxylic acid O": "Carboxylic acid"}.get(rule, "Other")


def tsne_embed(X, seed=0, perplexity=20):
    """t-SNE of the structure fingerprints (Jaccard distance on substructure presence)."""
    return TSNE(n_components=2, metric="jaccard", init="pca", perplexity=perplexity, random_state=seed).fit_transform(X > 0)


def tsne_plot(emb, abs_err, types, path, xlim, ylim, vmax, title, label="Error"):
    """Scatter of a t-SNE embedding. Marker shape = buffer type, colour = |predicted - actual| of that entry.
    xlim / ylim / vmax are shared between the train and test figures so they are directly comparable."""
    types = np.array(types)
    fig, ax = subplots()
    norm = Normalize(0, vmax)
    for t, marker in TYPE_MARKERS.items():
        m = types == t
        if m.any():
            ax.scatter(emb[m, 0], emb[m, 1], c=abs_err[m], cmap=CMAP, norm=norm, marker=marker, s=14,
                       edgecolor="black", linewidth=0.3)
    colorbar(ax, plt.cm.ScalarMappable(norm=norm, cmap=CMAP), label)
    ax.legend(handles=type_handles(types), loc="upper center", ncol=3, handlelength=1, handletextpad=0.4, fontsize=5)
    top = ylim[1] + 0.3 * (ylim[1] - ylim[0])                      # band above the points: legend
    ax.set(xlim=xlim, ylim=(ylim[0], top), xticks=[], yticks=[], xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.set_title(title, fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def type_handles(types, **kw):
    """Legend entries of the buffer types present in `types` (marker shape, grey fill)."""
    from matplotlib.lines import Line2D
    types = np.asarray(types)
    return [Line2D([], [], marker=mk, ls="", markersize=3.5, markerfacecolor="lightgray", markeredgecolor="black",
                   markeredgewidth=0.3, label=TYPE_SHORT[t], **kw) for t, mk in TYPE_MARKERS.items() if (types == t).any()]


# Taylor diagram (Taylor, 2001), Y. Copin, public domain: verbatim from the old sample.py
import matplotlib.pyplot as PLT
import numpy as NP


class TaylorDiagram:
    """
    Taylor diagram.

    Plot model standard deviation and correlation to reference (data)
    sample in a single-quadrant polar plot, with r=stddev and
    theta=arccos(correlation).
    """

    def __init__(self, refstd,
                 fig=None, rect=111, label='_', srange=(0, 1.5), extend=False):
        """
        Set up Taylor diagram axes, i.e. single quadrant polar
        plot, using `mpl_toolkits.axisartist.floating_axes`.

        Parameters:

        * refstd: reference standard deviation to be compared to
        * fig: input Figure or None
        * rect: subplot definition
        * label: reference label
        * srange: stddev axis extension, in units of *refstd*
        * extend: extend diagram to negative correlations
        """

        import mpl_toolkits.axisartist.floating_axes as FA
        import mpl_toolkits.axisartist.grid_finder as GF
        from matplotlib.projections import PolarAxes

        self.refstd = refstd            # Reference standard deviation

        tr = PolarAxes.PolarTransform()

        # Correlation labels
        rlocs = NP.array([0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1])
        if extend:
            # Diagram extended to negative correlations
            self.tmax = NP.pi
            rlocs = NP.concatenate((-rlocs[:0:-1], rlocs))
        else:
            # Diagram limited to positive correlations
            self.tmax = NP.pi/2
        tlocs = NP.arccos(rlocs)        # Conversion to polar angles
        gl1 = GF.FixedLocator(tlocs)    # Positions
        tf1 = GF.DictFormatter(dict(zip(tlocs, map(str, rlocs))))

        # Standard deviation axis extent (in units of reference stddev)
        self.smin = srange[0] * self.refstd
        self.smax = srange[1] * self.refstd

        ghelper = FA.GridHelperCurveLinear(
            tr,
            extremes=(0, self.tmax, self.smin, self.smax),
            grid_locator1=gl1, tick_formatter1=tf1, grid_locator2=GF.MaxNLocator(4))

        if fig is None:
            fig = PLT.figure()

        ax = FA.FloatingSubplot(fig, rect, grid_helper=ghelper)
        fig.add_subplot(ax)

        # Adjust axes
        ax.axis["top"].set_axis_direction("bottom")   # "Angle axis"
        ax.axis["top"].toggle(ticklabels=True, label=True)
        ax.axis["top"].major_ticklabels.set_axis_direction("top")
        ax.axis["top"].label.set_axis_direction("top")
        ax.axis["top"].label.set_text("Correlation")

        ax.axis["left"].set_axis_direction("bottom")  # "X axis"
        ax.axis["left"].label.set_text("Standard deviation")

        ax.axis["right"].set_axis_direction("top")    # "Y-axis"
        ax.axis["right"].toggle(ticklabels=True)
        ax.axis["right"].major_ticklabels.set_axis_direction(
            "bottom" if extend else "left")

        if self.smin:
            ax.axis["bottom"].toggle(ticklabels=False, label=False)
        else:
            ax.axis["bottom"].set_visible(False)          # Unused

        self._ax = ax                   # Graphical axes
        self.ax = ax.get_aux_axes(tr)   # Polar coordinates

        # Add reference point and stddev contour
        l, = self.ax.plot([0], self.refstd, 'k*',
                          ls='', ms=10, label=label)
        t = NP.linspace(0, self.tmax)
        r = NP.zeros_like(t) + self.refstd
        self.ax.plot(t, r, 'k--', label='_')

        # Collect sample points for latter use (e.g. legend)
        self.samplePoints = [l]

    def add_sample(self, stddev, corrcoef, *args, **kwargs):
        """
        Add sample (*stddev*, *corrcoeff*) to the Taylor
        diagram. *args* and *kwargs* are directly propagated to the
        `Figure.plot` command.
        """

        l, = self.ax.plot(NP.arccos(corrcoef), stddev,
                          *args, **kwargs)  # (theta, radius)
        self.samplePoints.append(l)

        return l

    def add_grid(self, *args, **kwargs):
        """Add a grid."""

        self._ax.grid(*args, **kwargs)

    def add_contours(self, levels=5, **kwargs):
        """
        Add constant centered RMS difference contours, defined by *levels*.
        """

        rs, ts = NP.meshgrid(NP.linspace(self.smin, self.smax),
                             NP.linspace(0, self.tmax))
        # Compute centered RMS difference
        rms = NP.sqrt(self.refstd**2 + rs**2 - 2*self.refstd*rs*NP.cos(ts))

        contours = self.ax.contour(ts, rs, rms, levels, **kwargs)

        return contours
