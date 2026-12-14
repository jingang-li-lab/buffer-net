"""Plotting helpers of the ML part: parity plot, buffer type, t-SNE (from the old main.py),
Taylor diagram (sample.py)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from sklearn.manifold import TSNE

from .data import ionization_site


def parity_plot(groups, path, title, text):
    """Scatter of actual vs predicted with a y = x reference line. groups: [(actual, predicted, label, color)]."""
    fig, ax = plt.subplots(figsize=(5, 5))
    allv = np.concatenate([np.concatenate([a, p]) for a, p, _, _ in groups])
    lo, hi = allv.min(), allv.max()
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, zorder=1)
    for a, p, label, color in groups:
        ax.scatter(a, p, s=30, alpha=0.75, color=color, edgecolor="black", linewidth=0.5, label=label, zorder=2)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.locator_params(nbins=5)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right")
    ax.text(0.05, 0.95, text, transform=ax.transAxes, va="top", fontsize=10, bbox={"facecolor": "white", "alpha": 0.5, "edgecolor": "black"})
    ax.grid(linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

TSNE_EXCLUDE = {"Ammonia"}
TYPE_MARKERS = {"Primary amine": "o", "Secondary amine": "s", "Tertiary amine": "^", "Aromatic amine": "D",
                "Phenol": "v", "Carboxylic acid": "P", "Other": "X"}


def buffer_type(mol, name):
    """Buffer class from its ionization site (data.ionization_site): amines split by the number of N-H."""
    idx, rule = ionization_site(name, mol)
    if rule == "aliphatic amine":
        return {2: "Primary amine", 1: "Secondary amine", 0: "Tertiary amine"}.get(mol.GetAtomWithIdx(idx).GetTotalNumHs(), "Primary amine")
    return {"aromatic amine": "Aromatic amine", "phenol O": "Phenol", "carboxylic acid O": "Carboxylic acid"}.get(rule, "Other")


def tsne_embed(X, seed=0, perplexity=20):
    """t-SNE of the structure fingerprints (Jaccard distance on substructure presence)."""
    return TSNE(n_components=2, metric="jaccard", init="pca", perplexity=perplexity, random_state=seed).fit_transform(X > 0)


def tsne_plot(emb, abs_err, types, path, xlim, ylim, vmax, title, label="MAE (per entry)"):
    """Scatter of a t-SNE embedding. Marker shape = buffer type, colour = |predicted - actual| of that entry.
    xlim / ylim / vmax are shared between the train and test figures so they are directly comparable."""
    from matplotlib.lines import Line2D
    types = np.array(types)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    norm = Normalize(0, vmax)
    for t, marker in TYPE_MARKERS.items():
        m = types == t
        if m.any():
            ax.scatter(emb[m, 0], emb[m, 1], c=abs_err[m], cmap="PuBu", norm=norm, marker=marker, s=40,
                       edgecolor="black", linewidth=0.3)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="PuBu"), ax=ax, pad=0.02, fraction=0.04)
    cbar.set_label(label)
    handles = [Line2D([], [], marker=mk, ls="", markersize=6, markerfacecolor="lightgray", markeredgecolor="black",
                      markeredgewidth=0.4, label=f"{t} ({(types == t).sum()})")
               for t, mk in TYPE_MARKERS.items() if (types == t).any()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.25, 1), fontsize=8, frameon=False,
              title="Buffer type", title_fontsize=9, alignment="left")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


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
        rlocs = NP.array([0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1])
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
            grid_locator1=gl1, tick_formatter1=tf1)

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
