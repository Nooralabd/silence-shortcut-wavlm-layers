"""Figures of the manuscript, drawn from saved tables only.

No metric is computed here: every plotted value is read from a table written
by the analysis modules. Each figure keeps the style of the published figure
(colours, line styles, markers, layout, legend position). The palette is
defined once; ``save_figure`` checks every figure against it.

Two conventions hold in every figure that shows them: the clean condition is
teal and the trimmed condition red; statistics pooling has a solid line and
a filled circle, mean pooling a dashed line and an open square.

Every figure is saved as a 300 dpi PNG and a vector PDF.

Every figure function takes ``lang`` ("en" or "tr"). No label is written
here: all texts come from ``ssl_silence.labels``. The drawn values do not
depend on the language; in Turkish the numbers on the axes have a decimal
comma (``localise``).

Every figure function also takes ``style``. The default, ``THESIS``, is the
figure as it always was: 13 cm wide, the fonts of matplotlib. ``JOURNAL`` is
the format of the journal: 174 mm or
84 mm wide, Arial, every text between 8 and 12 pt, no transparency (EPS
cannot hold it). A style changes the size of the figure and of its texts
and the font; it changes no value, colour, line style or marker.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from . import config as cfg
from . import labels as L

# Palette (fixed; no other colour is used) ----------------------------------------------
FSM_TEAL = "#00687F"     # clean condition, bonafide, first series
FSM_RED = "#EE3342"      # trimmed condition, spoof, zero line of the forest plot
DEEP_TEAL = "#0B3C49"    # text, axes, reference lines
SKY_TEAL = "#6FB3C6"     # second series, file-level intervals
SLATE_GRAY = "#6C757D"   # reference lines, controls
MIST = "#E6F0F3"         # grid lines and bands
BLUSH = "#FDE8EA"        # warm background (not used by a figure so far)
PALETTE = {"primary": FSM_TEAL, "accent": FSM_RED, "dark": DEEP_TEAL, "light": SKY_TEAL,
           "neutral": SLATE_GRAY, "bg": MIST, "bg-warm": BLUSH}
WHITE = "#FFFFFF"

BASE = "clean"
ENCODER_LABELS = {"wavlm-base": "WavLM", "hubert-base": "HuBERT", "wavlm-large": "WavLM Large"}
# Names where encoders of two sizes stand next to each other.
ENCODER_NAMES = {"wavlm-base": "WavLM Base", "hubert-base": "HuBERT Base", "wavlm-large": "WavLM Large"}
POOLING_LINE = {"stats": "-", "mean": "--"}
POOLING_MARKER = {"stats": "o", "mean": "s"}
CLASS_STYLE = {
    0: {"color": FSM_TEAL, "linestyle": "-", "marker": "o"},
    1: {"color": FSM_RED, "linestyle": "--", "marker": "s"},
}
LAYER_COLOR = {3: SKY_TEAL, 4: DEEP_TEAL, 5: FSM_TEAL}
# Panel titles of the silence distribution in English (``split_panels`` for a language).
SPLIT_PANELS = {split: L.text(f"split_{split}") for split in ("train", "dev", "eval", "itw")}

# The manuscript prints figures at its text width; a print-width figure is
# drawn exactly this wide with no font below MIN_FONT_PT, so it enters at scale 1.
PRINT_WIDTH_CM = 13.0
PRINT_WIDTH_IN = PRINT_WIDTH_CM / 2.54
PRINT_PAD_IN = 0.02
MIN_FONT_PT = 7.0
MAX_FILE_BYTES = 5 * 1024 * 1024
MM_PER_INCH = 25.4


@dataclass(frozen=True)
class Style:
    """Size and fonts of a figure.

    ``width_mm``: the width of the figure. ``font``: the font family of every
    text, or None for the fonts of matplotlib. ``min_pt`` and ``max_pt``: the
    range of the text sizes; a text of the default style is one point larger
    in a style with a font, and never outside the range. ``opaque``: a band
    or line that the default style draws transparent is drawn in the same
    colour mixed with white, for formats without transparency.
    """

    name: str
    width_mm: float
    font: str | None = None
    min_pt: float = 7.0
    max_pt: float = 12.0
    opaque: bool = False
    max_height_mm: float | None = None

    @property
    def is_default(self) -> bool:
        return self.font is None

    def pt(self, size: float) -> float:
        """The size of a text of ``size`` points of the default style."""
        if self.is_default:
            return float(size)
        return float(min(self.max_pt, max(self.min_pt, size + 1.0)))

    def with_width(self, width_mm: float) -> "Style":
        return Style(self.name, float(width_mm), self.font, self.min_pt, self.max_pt, self.opaque,
                     self.max_height_mm)


THESIS = Style("thesis", PRINT_WIDTH_CM * 10.0)
# The format of the journal: 174 mm (two columns) or 84 mm
# (one column) wide, at most 234 mm high, Arial, 8 to 12 pt.
JOURNAL = Style("journal", 174.0, font="Arial", min_pt=8.0, max_pt=12.0, opaque=True, max_height_mm=234.0)
JOURNAL_WIDTHS_MM = (174.0, 84.0)


class MissingRows(ValueError):
    """A figure lacks rows or values it needs; nothing is drawn from an incomplete table."""


# Style and checks -----------------------------------------------------------------------

def math_settings(style: "Style") -> dict:
    """Settings that give the symbols of mathtext the font of ``style``. They
    act on a text only if they were in force when the text was made."""
    if style.is_default:
        return {}
    return {"mathtext.fontset": "custom", "mathtext.rm": style.font, "mathtext.it": f"{style.font}:italic",
            "mathtext.bf": f"{style.font}:bold", "mathtext.bfit": f"{style.font}:italic:bold",
            "mathtext.sf": style.font, "mathtext.cal": style.font, "mathtext.tt": style.font,
            "mathtext.fallback": None}


def pyplot(font_size: float = 9, axes_linewidth: float | None = None, style: "Style | None" = None):
    """matplotlib.pyplot with the shared settings (Agg backend). With a style
    that has a font, the symbols of mathtext of the texts made from now on
    are set in that font."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    settings = {
        "font.size": font_size, "text.color": DEEP_TEAL, "axes.titlecolor": DEEP_TEAL,
        "axes.edgecolor": DEEP_TEAL, "axes.labelcolor": DEEP_TEAL, "xtick.color": DEEP_TEAL,
        "ytick.color": DEEP_TEAL, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": MIST, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    }
    if axes_linewidth is not None:
        settings["axes.linewidth"] = axes_linewidth
    if style is not None:
        settings.update(math_settings(style))
    plt.rcParams.update(settings)
    return plt


def tint(colour, share: float) -> str:
    """``colour`` at opacity ``share`` on white, as an opaque colour."""
    from matplotlib.colors import to_hex, to_rgb

    rgb = np.asarray(to_rgb(colour))
    return to_hex(share * rgb + (1.0 - share) * np.ones(3))


def see_through(colour, share: float, style: Style) -> dict:
    """Colour arguments of a band or line that is drawn at opacity ``share``."""
    return {"color": tint(colour, share)} if style.opaque else {"color": colour, "alpha": share}


def is_palette_tint(colour: str) -> bool:
    """True if ``colour`` is a colour of the palette mixed with white."""
    from matplotlib.colors import to_rgb

    rgb = np.asarray(to_rgb(colour))
    for base in PALETTE.values():
        span = 1.0 - np.asarray(to_rgb(base))                 # the colour as a distance from white
        share = float(np.dot(1.0 - rgb, span) / np.dot(span, span))
        if -1e-9 <= share <= 1.0 + 1e-9 and np.all(np.abs(share * span - (1.0 - rgb)) <= 1.5 / 255):
            return True
    return False


def _hex(colour) -> str:
    from matplotlib.colors import to_hex

    return to_hex(colour, keep_alpha=False).upper()


def figure_colours(fig) -> set[str]:
    """Hex colours of every visible line, marker, patch, collection and text of a figure."""
    from matplotlib.collections import Collection
    from matplotlib.colors import to_rgba_array
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    found: set[str] = set()

    def add(value) -> None:
        if value is None or (isinstance(value, str) and value in ("none", "None")):
            return
        for rgba in to_rgba_array(value):
            if rgba[3] > 0:
                found.add(_hex(rgba))

    for artist in fig.findobj():
        if not artist.get_visible():
            continue
        if isinstance(artist, Line2D):
            if artist.get_linestyle() not in ("None", "none", " ", ""):
                add(artist.get_color())
            if artist.get_marker() not in ("None", "none", " ", "", None):
                add(artist.get_markerfacecolor())
                add(artist.get_markeredgecolor())
        elif isinstance(artist, Collection):
            add(artist.get_facecolor())
            add(artist.get_edgecolor())
        elif isinstance(artist, Patch):
            if artist.get_fill():
                add(artist.get_facecolor())
            if artist.get_linewidth():
                add(artist.get_edgecolor())
        elif isinstance(artist, Text) and artist.get_text():
            add(artist.get_color())
    return found


def series_styles(fig) -> list[tuple[str, str, str, str]]:
    """(label, colour, line style, marker) of every labelled line of a figure."""
    from matplotlib.lines import Line2D

    out = []
    for artist in fig.findobj(Line2D):
        label = str(artist.get_label())
        if label and not label.startswith("_"):
            out.append((label, _hex(artist.get_color()), str(artist.get_linestyle()),
                        str(artist.get_marker())))
    return out


def font_sizes(fig) -> list[float]:
    """Font size of every visible, non-empty text of a figure."""
    from matplotlib.text import Text

    return [float(t.get_fontsize()) for t in fig.findobj(Text)
            if t.get_visible() and t.get_text().strip()]


def check_figure(fig, print_width: bool = True) -> None:
    """Raise unless the figure follows the rules.

    Always: palette colours (and white) only; no figure title (the caption
    carries that text); a red and a grey labelled series never share both
    line style and marker. With ``print_width``: exactly PRINT_WIDTH_CM wide
    and no font below MIN_FONT_PT.
    """
    allowed = {c.upper() for c in PALETTE.values()} | {WHITE}
    foreign = sorted(figure_colours(fig) - allowed)
    if foreign:
        raise ValueError(f"colours outside the palette: {foreign}")
    if fig.get_suptitle():
        raise ValueError("a figure carries no figure-level title")
    styles = series_styles(fig)
    red = {(line, marker) for _, colour, line, marker in styles if colour == FSM_RED.upper()}
    grey = {(line, marker) for _, colour, line, marker in styles if colour == SLATE_GRAY.upper()}
    if red & grey:
        raise ValueError(f"red and grey series differ by colour alone: {sorted(red & grey)}")
    if print_width:
        width = fig.get_size_inches()[0] * 2.54
        if abs(width - PRINT_WIDTH_CM) > 1e-6:
            raise ValueError(f"the figure is {width:.3f} cm wide, not {PRINT_WIDTH_CM} cm")
        small = sorted({s for s in font_sizes(fig) if s < MIN_FONT_PT})
        if small:
            raise ValueError(f"fonts below {MIN_FONT_PT} pt: {small}")


def save_figure(fig, out_path_no_ext: str, print_width: bool = True) -> list[str]:
    """Check the figure and write ``<path>.png`` (300 dpi) and ``<path>.pdf``.

    A print-width figure is saved with a small fixed padding so that it comes
    out at its nominal width. Returns both paths.
    """
    check_figure(fig, print_width)
    cfg.makedirs(os.path.dirname(out_path_no_ext) or ".")
    paths = [out_path_no_ext + ".png", out_path_no_ext + ".pdf"]
    extra = {"pad_inches": PRINT_PAD_IN} if print_width else {}
    fig.savefig(paths[0], dpi=300, **extra)
    fig.savefig(paths[1], **extra)
    for path in paths:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            raise ValueError(f"{path} is larger than 5 MB")
    return paths


def _require(table: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise MissingRows(f"{name}: missing columns {missing}")
    if table.empty:
        raise MissingRows(f"{name}: the table is empty")


def _one(table: pd.DataFrame, name: str, **keys):
    """The single row of ``table`` with the given key values."""
    part = table
    for column, value in keys.items():
        part = part[part[column] == value]
    if len(part) != 1:
        raise MissingRows(f"{name}: {len(part)} rows for {keys}, expected 1")
    return part.iloc[0]


def _finite(values, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise MissingRows(f"{name}: a value to be drawn is missing")
    return values


def six_configs(table: pd.DataFrame, name: str) -> list[tuple[str, int]]:
    """The six (pooling, layer) configurations of a table, by layer, statistics first."""
    configs = sorted({(p, int(k)) for p, k in zip(table["pooling"], table["layer"])},
                     key=lambda key: (key[1], key[0] != "stats"))
    if len(configs) != 6:
        raise MissingRows(f"{name}: expected 6 (pooling, layer) configurations, found {configs}")
    return configs


def encoder_label(encoder: str) -> str:
    """Name of an encoder on an axis."""
    return ENCODER_LABELS.get(encoder, encoder)


# Language ---------------------------------------------------------------------------------------

def condition_label(condition: str, lang: str = "en") -> str:
    return L.text(f"condition_{condition}", lang)


def split_panels(lang: str = "en") -> dict[str, str]:
    """Panel title of each split of the silence distribution."""
    return {split: L.text(f"split_{split}", lang) for split in ("train", "dev", "eval", "itw")}


def test_set_panels(lang: str = "en", key: str = "panel") -> tuple[tuple[str, str], ...]:
    """(test set, its title) of the two test sets; ``key="row"`` for the
    title beside a row of panels."""
    return tuple((test_set, L.text(f"{key}_{test_set}", lang)) for test_set in ("eval", "itw"))


def localise(fig, lang: str = "en"):
    """Numbers on the axes in the language of the figure: with ``lang="tr"``
    every numeric tick label has a decimal comma. The minus of a tick label
    is the Unicode minus in both languages. Returns the figure."""
    from matplotlib.ticker import ScalarFormatter

    class Local(ScalarFormatter):
        def __call__(self, x, pos=None):
            return L.number(super().__call__(x, pos), lang)

    if lang not in L.LANGUAGES:
        raise ValueError(f"unknown language {lang!r}: one of {L.LANGUAGES}")
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(Local())
    return fig


def restyle(fig, style: Style, height_mm: float | None = None):
    """Give a figure of the default style the size and the fonts of ``style``.

    The width becomes ``style.width_mm``; the height keeps the proportion of
    the figure unless ``height_mm`` is given. Every text gets the font of the
    style and the size ``style.pt`` of its size. Nothing else is touched.
    The symbols of mathtext take the font of the style because the figure
    function made its texts under ``pyplot(style=style)``; the figure is then
    drawn inside ``style_context``. Returns the figure.
    """
    from matplotlib.text import Text

    if style.is_default:
        return fig
    width, height = fig.get_size_inches()
    new_width = style.width_mm / MM_PER_INCH
    fig.set_size_inches(new_width, height_mm / MM_PER_INCH if height_mm else height * new_width / width)
    tick_labels = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            labels = axis.get_ticklabels(which="both")
            tick_labels.update(id(label) for label in labels)
            if labels:
                axis.set_tick_params(which="both", labelsize=style.pt(labels[0].get_fontsize()),
                                     labelfontfamily=style.font)
    for text in fig.findobj(Text):
        if id(text) not in tick_labels:
            text.set_fontsize(style.pt(text.get_fontsize()))
            text.set_fontfamily(style.font)
    return fig


def finish(fig, lang: str = "en", style: Style = THESIS):
    """The last step of every figure function: the numbers of the language,
    then the size and fonts of the style. Returns the figure."""
    return restyle(localise(fig, lang), style)


@contextmanager
def style_context(style: Style):
    """Settings of matplotlib while a figure of ``style`` is drawn, checked or
    saved: its font also for the symbols of mathtext, fonts embedded as
    TrueType in PDF and EPS, and the page of the size of the figure."""
    import matplotlib

    settings = {"pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None, **math_settings(style)}
    if not style.is_default:
        settings["font.family"] = [style.font]
    with matplotlib.rc_context(settings):
        yield


def font_names(fig) -> list[str]:
    """The name of the font of every visible, non-empty text of a figure, as matplotlib finds it."""
    from matplotlib.text import Text

    return sorted({t.get_fontname() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()})


def has_transparency(fig) -> bool:
    """True if a line, band, patch or text of a figure is drawn partly transparent."""
    from matplotlib.colors import to_rgba_array

    for artist in fig.findobj():
        if not artist.get_visible():
            continue
        alpha = artist.get_alpha()
        if alpha is not None and np.ndim(alpha) == 0 and 0 < float(alpha) < 1:
            return True
        for getter in ("get_facecolor", "get_edgecolor"):
            if hasattr(artist, "get_paths") and hasattr(artist, getter):
                colours = to_rgba_array(getattr(artist, getter)())
                if colours.size and ((colours[:, 3] > 0) & (colours[:, 3] < 1)).any():
                    return True
    return False


def check_style(fig, style: Style) -> None:
    """Raise unless a figure follows the rules of ``style``: its width, its
    largest height, every text in the range of sizes and in its font, no
    transparency in an opaque style; and the rules of ``check_figure`` that
    do not depend on the size, where a colour of the palette mixed with white
    counts as a colour of the palette. Call inside ``style_context``.
    """
    fig.canvas.draw()
    width, height = (float(v) * MM_PER_INCH for v in fig.get_size_inches())
    if abs(width - style.width_mm) > 1e-6:
        raise ValueError(f"the figure is {width:.3f} mm wide, not {style.width_mm} mm")
    if style.max_height_mm is not None and height > style.max_height_mm:
        raise ValueError(f"the figure is {height:.1f} mm high, more than {style.max_height_mm} mm")
    sizes = font_sizes(fig)
    outside = sorted({size for size in sizes if size < style.min_pt - 1e-9 or size > style.max_pt + 1e-9})
    if outside:
        raise ValueError(f"fonts outside {style.min_pt} to {style.max_pt} pt: {outside}")
    if style.font is not None and font_names(fig) != [style.font]:
        raise ValueError(f"fonts {font_names(fig)}, not {style.font} alone")
    if style.opaque and has_transparency(fig):
        raise ValueError("the figure has a transparent part")
    allowed = {c.upper() for c in PALETTE.values()} | {WHITE}
    foreign = sorted(c for c in figure_colours(fig) - allowed if not (style.opaque and is_palette_tint(c)))
    if foreign:
        raise ValueError(f"colours outside the palette: {foreign}")
    if fig.get_suptitle():
        raise ValueError("a figure carries no figure-level title")
    styles = series_styles(fig)
    red = {(line, marker) for _, colour, line, marker in styles if colour == FSM_RED.upper()}
    grey = {(line, marker) for _, colour, line, marker in styles if colour == SLATE_GRAY.upper()}
    if red & grey:
        raise ValueError(f"red and grey series differ by colour alone: {sorted(red & grey)}")


def save_vector_figure(fig, out_path_no_ext: str, style: Style) -> list[str]:
    """Check a figure of ``style`` and write ``<path>.pdf`` and ``<path>.eps``
    with the page of the size of the figure and the fonts embedded as
    TrueType. Returns both paths."""
    cfg.makedirs(os.path.dirname(out_path_no_ext) or ".")
    paths = [out_path_no_ext + ".pdf", out_path_no_ext + ".eps"]
    with style_context(style):
        check_style(fig, style)
        fig.savefig(paths[0], format="pdf", metadata={"CreationDate": None})
        fig.savefig(paths[1], format="eps")
    return paths


def tick_texts(fig) -> list[str]:
    """Every tick label of a figure, after drawing."""
    fig.canvas.draw()
    return [t.get_text() for ax in fig.axes for axis in (ax.xaxis, ax.yaxis)
            for t in axis.get_ticklabels() if t.get_text()]


def drawn_numbers(fig) -> np.ndarray:
    """Every coordinate of every line, error bar and band of a figure, sorted (1-D)."""
    from matplotlib.collections import LineCollection, PolyCollection

    parts = []
    for ax in fig.axes:
        for artist in ax.lines:
            parts += [np.asarray(artist.get_xdata(), dtype=np.float64).ravel(),
                      np.asarray(artist.get_ydata(), dtype=np.float64).ravel()]
        for artist in ax.collections:
            if isinstance(artist, LineCollection):
                parts += [np.asarray(segment, dtype=np.float64).ravel() for segment in artist.get_segments()]
            elif isinstance(artist, PolyCollection):
                parts += [np.asarray(path.vertices, dtype=np.float64).ravel() for path in artist.get_paths()]
    numbers = np.concatenate(parts) if parts else np.empty(0)
    return np.sort(numbers[np.isfinite(numbers)])


def missing_values(fig, expected, tolerance: float = 1e-9) -> np.ndarray:
    """The values of ``expected`` (the table values a figure must show) that
    no drawn coordinate equals within ``tolerance``."""
    drawn = drawn_numbers(fig)
    expected = np.asarray(expected, dtype=np.float64).ravel()
    if drawn.size == 0:
        return expected
    position = np.clip(np.searchsorted(drawn, expected), 1, drawn.size - 1)
    nearest = np.minimum(np.abs(drawn[position] - expected), np.abs(drawn[position - 1] - expected))
    return expected[~(nearest <= tolerance)]


# Silence in the data ------------------------------------------------------------------------

def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical distribution function: values (N,) -> (sorted x, F(x) in (0, 1])."""
    x = np.sort(np.asarray(values, dtype=np.float64))
    return x, np.arange(1, x.size + 1) / x.size


def ecdf_x_limit(tables: Mapping[str, pd.DataFrame], column: str, q: float = 0.99) -> float | None:
    """Upper x limit in seconds: the largest q-quantile over every panel and
    class, so that each curve shows at least a share q of its files.
    ``column`` is in samples. None when every quantile is 0."""
    limit = 0.0
    for table in tables.values():
        for label in CLASS_STYLE:
            values = table.loc[table["label"] == label, column].to_numpy(dtype=np.float64)
            if values.size:
                limit = max(limit, float(np.quantile(values, q)))
    return limit / cfg.SAMPLE_RATE if limit > 0 else None


def silence_ecdf_figure(tables: Mapping[str, pd.DataFrame], column: str = "lead_40",
                        xlabel: str | None = None, x_max_s: float | None = None,
                        lang: str = "en", print_width: bool = False, style: Style = THESIS):
    """Empirical distribution of one silence measurement, bonafide against
    spoof, one panel per table (panel title -> ``silence.silence_table``;
    ``split_panels`` gives the titles of a language).

    ``column`` is in samples and drawn in seconds. The x limit is shared
    (default ``ecdf_x_limit``); the curves are not truncated, only the view.
    The classes differ by colour, line style and marker. Without
    ``print_width`` the figure has the size of the published one, wider than
    the text; with it the figure is PRINT_WIDTH_CM wide with no font below
    MIN_FONT_PT and one x label under the panels. Returns the figure.
    """
    plt = pyplot(font_size=8 if print_width else 10, axes_linewidth=0.8, style=style)
    for title, table in tables.items():
        _require(table, ["label", column], f"silence distribution, {title}")
    if x_max_s is None:
        x_max_s = ecdf_x_limit(tables, column)
    if xlabel is None:
        xlabel = L.text("ecdf_x", lang)
    n = len(tables)
    if print_width:
        fig, axes = plt.subplots(1, n, figsize=(PRINT_WIDTH_IN, 5.4 / 2.54), sharey=True, squeeze=False,
                                 layout="constrained")
    else:
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n + 0.6, 2.8), sharey=True, squeeze=False)
    for ax, (title, table) in zip(axes[0], tables.items()):
        for label, look in CLASS_STYLE.items():
            values = table.loc[table["label"] == label, column].to_numpy() / cfg.SAMPLE_RATE
            if values.size:
                x, f = ecdf(values)
                marks = np.unique(np.clip((np.array([0.1, 0.3, 0.5, 0.7, 0.9]) * x.size).astype(int),
                                          0, x.size - 1))
                ax.step(x, f, where="post", linewidth=1.3 if print_width else 1.6,
                        markersize=3 if print_width else 4, markevery=list(marks),
                        **{**look, "label": L.text(f"class_{label}", lang)})
        ax.set_title(title, fontsize=8 if print_width else 10)
        if print_width:
            ax.tick_params(labelsize=7)
        else:
            ax.set_xlabel(xlabel)
        ax.set_ylim(0, 1.0)
        if x_max_s is not None:
            ax.set_xlim(0, x_max_s)
    axes[0][0].set_ylabel(L.text("ecdf_y", lang), **({"fontsize": 8} if print_width else {}))
    if print_width:
        fig.supxlabel(xlabel, fontsize=8)
        axes[0][-1].legend(loc="lower right", fontsize=7.5)
    else:
        axes[0][-1].legend(loc="lower right")
        fig.tight_layout()
    return finish(fig, lang, style)


# EER per layer ------------------------------------------------------------------------------

def _condition_colours(condition: str) -> dict[str, str]:
    return {BASE: FSM_TEAL, condition: FSM_RED}


def layer_eer_figure(summary: pd.DataFrame, dev_selected: pd.DataFrame,
                     condition: str = "trim40", lang: str = "en", style: Style = THESIS):
    """EER of each layer on the two test sets, clean and trimmed, both poolings.

    ``summary``: the matched cells of ``selection.seed_summary`` (encoder,
    condition, pooling, layer, eval_eer_mean, itw_eer_mean). ``dev_selected``:
    ``selection.select_on_dev`` (encoder, condition, pooling, layer). One row
    of panels per encoder, columns = test sets. The band marks layers 3-5,
    the vertical line layer 4; a marker shows the layer selected on the
    development set (filled: statistics; open: mean). One legend below the
    axes. Returns the figure.
    """
    _require(summary, ["encoder", "condition", "pooling", "layer", "eval_eer_mean", "itw_eer_mean"],
             "EER per layer")
    _require(dev_selected, ["encoder", "condition", "pooling", "layer"], "dev-selected layers")
    encoders = list(pd.unique(summary["encoder"]))
    colours = _condition_colours(condition)
    plt = pyplot(style=style)
    fig, axes = plt.subplots(len(encoders), 2, squeeze=False, layout="constrained",
                             figsize=(PRINT_WIDTH_IN, 7.4 / 2.54 * len(encoders)))
    for row, encoder in enumerate(encoders):
        for ax, (test_set, panel) in zip(axes[row], test_set_panels(lang)):
            value = f"{test_set}_eer_mean"
            ax.axvspan(2.5, 5.5, color=MIST, zorder=0)
            ax.axvline(4, color=SLATE_GRAY, linewidth=0.6, zorder=1)
            for cond in (BASE, condition):
                for pooling in ("stats", "mean"):
                    part = summary[(summary["encoder"] == encoder) & (summary["condition"] == cond)
                                   & (summary["pooling"] == pooling)].sort_values("layer")
                    if part.empty:
                        raise MissingRows(f"EER per layer: no rows for {encoder}, {cond}, {pooling}")
                    label = L.text("condition_and_pooling", lang, condition=condition_label(cond, lang),
                                   pooling=L.text(f"pooling_{pooling}", lang))
                    ax.plot(part["layer"], _finite(part[value], "EER per layer"),
                            color=colours[cond], linestyle=POOLING_LINE[pooling], linewidth=1.2,
                            label=label, zorder=2)
                    selected = int(_one(dev_selected, "dev-selected layers", encoder=encoder,
                                        condition=cond, pooling=pooling)["layer"])
                    y = part.loc[part["layer"] == selected, value]
                    ax.plot([selected], y, marker=POOLING_MARKER[pooling], color=colours[cond],
                            markersize=5, linestyle="none", zorder=3,
                            markerfacecolor="white" if pooling == "mean" else colours[cond])
            title = panel if len(encoders) == 1 else L.text("panel_of_encoder", lang, panel=panel,
                                                            encoder=encoder_label(encoder))
            ax.set_title(title, fontsize=8)
            ax.set_xlabel(L.text("encoder_layer", lang, encoder=encoder_label(encoder)), fontsize=8)
            ax.set_xticks(sorted(int(k) for k in pd.unique(summary["layer"])))
            ax.tick_params(labelsize=7)
        axes[row][0].set_ylabel(L.text("eer_percent", lang), fontsize=8)
    handles, labels = axes[0][1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=7, frameon=False,
               title=L.text("dev_marker", lang), title_fontsize=7, columnspacing=2.0,
               handlelength=2.2)
    return finish(fig, lang, style)


# The four train/test cells ----------------------------------------------------------------------

def cells_figure(cells: pd.DataFrame, lang: str = "en", style: Style = THESIS):
    """EER in the four train/test cells of six configurations.

    ``cells``: ``effects.cells_table`` of the layers to show (condition,
    pooling, layer, train_condition, test_condition, eval_eer_mean,
    itw_eer_mean). Rows = test sets, columns = configurations. The x axis is
    the test condition (clean, then trimmed); each line is one training
    condition. Legend above the panels. Returns the figure.
    """
    _require(cells, ["condition", "pooling", "layer", "train_condition", "test_condition",
                     "eval_eer_mean", "itw_eer_mean"], "train/test cells")
    conditions = list(pd.unique(cells["condition"]))
    if len(conditions) != 1:
        raise MissingRows(f"train/test cells: one trimmed condition per figure, found {conditions}")
    condition = conditions[0]
    colours = _condition_colours(condition)
    configs = six_configs(cells, "train/test cells")
    plt = pyplot(style=style)
    fig, axes = plt.subplots(2, 6, figsize=(PRINT_WIDTH_IN, 6.6 / 2.54), sharey="row",
                             layout="constrained")
    for col, (pooling, layer) in enumerate(configs):
        part = cells[(cells["pooling"] == pooling) & (cells["layer"] == layer)]
        for row, test_set in enumerate(("eval", "itw")):
            value = f"{test_set}_eer_mean"
            ax = axes[row][col]
            for train in (BASE, condition):
                ends = [float(_one(part, "train/test cells", train_condition=train,
                                   test_condition=test)[value]) for test in (BASE, condition)]
                ax.plot([0, 1], _finite(ends, "train/test cells"), color=colours[train],
                        linestyle=POOLING_LINE[pooling], marker=POOLING_MARKER[pooling],
                        markersize=3, linewidth=1.1,
                        label=L.text("trained", lang, condition=condition_label(train, lang)))
            ax.set_xticks([0, 1])
            ax.set_xticklabels([L.text("cell_clean_tick", lang), L.text("cell_trimmed_tick", lang)])
            ax.set_xlim(-0.35, 1.35)
            ax.tick_params(labelsize=7)
            if row == 0:
                ax.set_title(L.text("cell_title", lang, layer=layer,
                                    pooling=L.text(f"pooling_{pooling}", lang)), fontsize=7)
            if col == 0:
                ax.set_ylabel(L.text("cell_y", lang, test_set=L.text(f"cell_set_{test_set}", lang)),
                              fontsize=7)
    fig.supxlabel(L.text("cell_x", lang), fontsize=7)
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=7, frameon=False,
               columnspacing=2.0)
    return finish(fig, lang, style)


# Effects ------------------------------------------------------------------------------------------

EFFECT_PANELS = (("delta_test", FSM_TEAL), ("interaction", FSM_RED))
POOLING_SERIES = {
    "stats": {"linestyle": "-", "marker": "o", "offset": -0.12},
    "mean": {"linestyle": "--", "marker": "s", "offset": 0.12},
}
INTERVAL_COLUMNS = {"spk": ("spk_ci_low", "spk_ci_high"), "file": ("file_ci_low", "file_ci_high")}
FOREST_PANELS = ("delta_total", "delta_test", "delta_test_t", "interaction")
EFFECT_COLUMNS = ["encoder", "condition", "test_set", "pooling", "layer", "effect", "estimate",
                  "file_ci_low", "file_ci_high", "spk_ci_low", "spk_ci_high"]


def _effect_series(ax, effects: pd.DataFrame, layers: Sequence[int], colour: str, ci: str,
                   lang: str, name: str, **keys) -> None:
    """Both poolings of one effect by layer on ``ax``, with their intervals."""
    low_column, high_column = INTERVAL_COLUMNS[ci]
    part_of = effects
    for column, value in keys.items():
        part_of = part_of[part_of[column] == value]
    for pooling, style in POOLING_SERIES.items():
        part = part_of[part_of["pooling"] == pooling].sort_values("layer")
        if sorted(part["layer"].astype(int)) != list(layers):
            raise MissingRows(f"{name}: {keys}, {pooling} does not hold every layer once")
        x = part["layer"].to_numpy(dtype=np.float64) + style["offset"]
        y = _finite(part["estimate"], name)
        low = _finite(part[low_column], name)
        high = _finite(part[high_column], name)
        ax.errorbar(x, y, yerr=np.vstack([y - low, high - y]), color=colour,
                    linestyle=style["linestyle"], marker=style["marker"], markersize=3.0,
                    markerfacecolor=colour if pooling == "stats" else "white",
                    linewidth=1.0, elinewidth=0.7, capsize=1.5,
                    label=L.text(f"pooling_{pooling}_series", lang))
    ax.axhline(0, color=DEEP_TEAL, linewidth=0.8, zorder=0)


def _pooling_legend(fig, ci: str, lang: str) -> None:
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=DEEP_TEAL, linestyle=style["linestyle"], marker=style["marker"],
                      markersize=3.0, linewidth=1.0, label=L.text(f"pooling_{pooling}_series", lang),
                      markerfacecolor=DEEP_TEAL if pooling == "stats" else "white")
               for pooling, style in POOLING_SERIES.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=7,
               frameon=False, columnspacing=2.5, handlelength=2.6, title_fontsize=7,
               title=L.text(f"bars_{ci}", lang))


def effects_by_layer_figure(effects: pd.DataFrame, condition: str = "trim40", ci: str = "spk",
                            height_cm: float = 11.0, lang: str = "en", style: Style = THESIS):
    """The test effect and the interaction by layer, with their intervals.

    ``effects``: ``effects.effects_ci`` of every layer. Rows = test sets (per
    encoder when the table holds two), columns = the two effects. Statistics
    pooling: solid line, filled circles, shifted to the left; mean pooling:
    dashed line, open squares, shifted to the right; the bars are the
    speaker-level (``ci="spk"``) or file-level intervals. The colour belongs
    to the effect; the y axis is shared within a row; one legend below the
    axes. Returns the figure.
    """
    _require(effects, EFFECT_COLUMNS, "effects by layer")
    effects = effects[effects["condition"] == condition]
    encoders = list(pd.unique(effects["encoder"]))
    if not encoders:
        raise MissingRows(f"effects by layer: no rows for the condition {condition}")
    rows = [(encoder, test_set, label) for encoder in encoders
            for test_set, label in test_set_panels(lang, "row")]
    layers = sorted(int(k) for k in pd.unique(effects["layer"]))
    plt = pyplot(style=style)
    fig, axes = plt.subplots(len(rows), len(EFFECT_PANELS), sharex=True, sharey="row",
                             layout="constrained", squeeze=False,
                             figsize=(PRINT_WIDTH_IN, height_cm / 2.54 * len(encoders)))
    for i, (encoder, test_set, row_label) in enumerate(rows):
        for j, (effect, colour) in enumerate(EFFECT_PANELS):
            ax = axes[i][j]
            _effect_series(ax, effects, layers, colour, ci, lang, "effects by layer",
                           encoder=encoder, test_set=test_set, effect=effect)
            if i == 0:
                ax.set_title(L.text(f"effect_{effect}", lang), fontsize=8)
            if j == 0:
                prefix = row_label if len(encoders) == 1 else L.text(
                    "panel_of_encoder", lang, panel=row_label, encoder=encoder_label(encoder))
                ax.set_ylabel(L.text("row_y", lang, row=prefix), fontsize=8)
            if i == len(rows) - 1:
                ax.set_xlabel(L.text("encoder_layer", lang, encoder=encoder_label(encoder))
                              if len(encoders) == 1 else L.text("layer", lang), fontsize=8)
            ax.set_xticks(layers)
            ax.tick_params(labelsize=7)
    _pooling_legend(fig, ci, lang)
    return finish(fig, lang, style)


def effects_encoders_figure(effects: pd.DataFrame, condition: str = "trim40", ci: str = "spk",
                            height_cm: float = 10.5, lang: str = "en", style: Style = THESIS):
    """The test effect and the interaction by layer of two or more encoders,
    side by side.

    ``effects``: ``effects.effects_ci`` of every layer of every encoder, in
    one table. Rows = test sets; columns = each effect for each encoder, the
    encoders of one effect next to each other. Series, colours and intervals
    as in ``effects_by_layer_figure``; the y axis is shared within a row.
    Returns the figure.
    """
    _require(effects, EFFECT_COLUMNS, "effects of the encoders")
    effects = effects[effects["condition"] == condition]
    encoders = list(pd.unique(effects["encoder"]))
    if len(encoders) < 2:
        raise MissingRows(f"effects of the encoders: at least two encoders, found {encoders}")
    layers = sorted(int(k) for k in pd.unique(effects["layer"]))
    columns = [(effect, colour, encoder) for effect, colour in EFFECT_PANELS for encoder in encoders]
    plt = pyplot(style=style)
    fig, axes = plt.subplots(2, len(columns), sharex=True, sharey="row", layout="constrained",
                             squeeze=False, figsize=(PRINT_WIDTH_IN, height_cm / 2.54))
    for i, (test_set, row_label) in enumerate(test_set_panels(lang, "row")):
        for j, (effect, colour, encoder) in enumerate(columns):
            ax = axes[i][j]
            _effect_series(ax, effects, layers, colour, ci, lang, "effects of the encoders",
                           encoder=encoder, test_set=test_set, effect=effect)
            if i == 0:
                ax.set_title(f"{L.text(f'effect_{effect}', lang)}\n{ENCODER_NAMES.get(encoder, encoder)}",
                             fontsize=7.5)
            if j == 0:
                ax.set_ylabel(L.text("row_y", lang, row=row_label), fontsize=7.5)
            if i == 1:
                ax.set_xlabel(L.text("layer", lang), fontsize=7.5)
            ax.set_xticks([k for k in layers if k % 2 == 0])
            ax.tick_params(labelsize=7)
    _pooling_legend(fig, ci, lang)
    return finish(fig, lang, style)


def effects_forest_figure(effects: pd.DataFrame, condition: str = "trim40", lang: str = "en", style: Style = THESIS):
    """Four effects of six configurations on the two test sets, with file- and
    speaker-level intervals.

    ``effects``: ``effects.effects_ci`` of the layers to show, one encoder.
    Rows = effects ((a) trimmed minus clean, (b) and (c) the test effect of
    the clean-trained and of the trimmed-trained model, (d) the interaction),
    columns = test sets. Circles: statistics pooling; squares: mean pooling.
    Light, open markers: file-level interval; dark, filled: speaker level.
    The red dashed line marks zero. Legend above the panels. Returns the figure.
    """
    from matplotlib.lines import Line2D

    _require(effects, EFFECT_COLUMNS, "effects forest")
    effects = effects[effects["condition"] == condition]
    if effects["encoder"].nunique() != 1:
        raise MissingRows("effects forest: one encoder and one condition per figure")
    configs = six_configs(effects, "effects forest")
    plt = pyplot(style=style)
    fig, axes = plt.subplots(len(FOREST_PANELS), 2, figsize=(PRINT_WIDTH_IN, 15.5 / 2.54),
                             sharey=True, layout="constrained")
    for r, effect in enumerate(FOREST_PANELS):
        name = L.text(f"forest_{effect}", lang)
        for c, test_set in enumerate(("eval", "itw")):
            ax = axes[r][c]
            ax.axvline(0, color=FSM_RED, linestyle="--", linewidth=1.0, zorder=1)
            for i, (pooling, layer) in enumerate(configs):
                row = _one(effects, f"effects forest, {effect}", test_set=test_set, effect=effect,
                           pooling=pooling, layer=layer)
                values = _finite([row[k] for k in ("estimate", "file_ci_low", "file_ci_high",
                                                   "spk_ci_low", "spk_ci_high")], "effects forest")
                estimate, file_low, file_high, spk_low, spk_high = values
                ax.errorbar(estimate, i + 0.15, xerr=[[estimate - file_low], [file_high - estimate]],
                            fmt=POOLING_MARKER[pooling], color=SKY_TEAL, markerfacecolor="white",
                            markeredgecolor=SKY_TEAL, markersize=3.5, capsize=3, linewidth=1.1,
                            zorder=2)
                ax.errorbar(estimate, i - 0.15, xerr=[[estimate - spk_low], [spk_high - estimate]],
                            fmt=POOLING_MARKER[pooling], color=FSM_TEAL, markerfacecolor=FSM_TEAL,
                            markeredgecolor=FSM_TEAL, markersize=3.5, capsize=4, linewidth=1.8,
                            zorder=3)
            ax.set_yticks(range(len(configs)))
            ax.set_yticklabels([L.text("forest_config", lang, layer=layer,
                                       pooling=L.text(f"pooling_{pooling}", lang))
                                for pooling, layer in configs])
            ax.invert_yaxis()
            ax.set_title(L.text("forest_title", lang, panel=name,
                                test_set=L.text(f"set_{test_set}", lang)), fontsize=7)
            ax.tick_params(labelsize=7)
            if r == len(FOREST_PANELS) - 1:
                ax.set_xlabel(L.text("forest_x", lang), fontsize=7)
    handles = [
        Line2D([], [], color=SKY_TEAL, linewidth=1.4, marker="o", markerfacecolor="white",
               markeredgecolor=SKY_TEAL, label=L.text("ci_file", lang)),
        Line2D([], [], color=FSM_TEAL, linewidth=2.2, marker="o", markerfacecolor=FSM_TEAL,
               label=L.text("ci_spk", lang)),
        Line2D([], [], color=DEEP_TEAL, linestyle="none", marker="o", label=L.text("circle_stats", lang)),
        Line2D([], [], color=DEEP_TEAL, linestyle="none", marker="s", label=L.text("square_mean", lang)),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=7, frameon=False,
               columnspacing=2.0)
    return finish(fig, lang, style)


# Per attack -----------------------------------------------------------------------------------------

def per_attack_figure(per_attack: pd.DataFrame, condition: str = "trim40", lang: str = "en", style: Style = THESIS):
    """Trimmed minus clean per evaluation attack for six configurations, with
    speaker-level intervals.

    ``per_attack``: ``effects.per_attack_effect_ci`` (condition, attack,
    pooling, layer, estimate, spk_ci_low, spk_ci_high). The colour is the
    layer; filled circles: statistics pooling; open squares: mean pooling.
    Legend below the axes. Returns the figure.
    """
    _require(per_attack, ["condition", "attack", "pooling", "layer", "estimate", "spk_ci_low",
                          "spk_ci_high"], "per-attack effect")
    table = per_attack[per_attack["condition"] == condition]
    configs = six_configs(table, "per-attack effect")
    attacks = sorted(table["attack"].unique())
    if attacks != list(cfg.SPOOF_SYSTEM_IDS["eval"]):
        raise MissingRows(f"per-attack effect: attacks {attacks}")
    plt = pyplot(style=style)
    fig, ax = plt.subplots(figsize=(PRINT_WIDTH_IN, 7.2 / 2.54), layout="constrained")
    ax.axhline(0, color=SLATE_GRAY, linewidth=0.8)
    x = np.arange(len(attacks))
    for offset, (pooling, layer) in zip(np.linspace(-0.3, 0.3, len(configs)), configs):
        part = table[(table["pooling"] == pooling) & (table["layer"] == layer)].set_index("attack")
        if sorted(part.index) != attacks:
            raise MissingRows(f"per-attack effect: {pooling}/L{layer} does not hold every attack once")
        part = part.loc[attacks]
        estimate = _finite(part["estimate"], "per-attack effect")
        low = _finite(part["spk_ci_low"], "per-attack effect")
        high = _finite(part["spk_ci_high"], "per-attack effect")
        colour = LAYER_COLOR[layer]
        ax.errorbar(x + offset, estimate, yerr=[estimate - low, high - estimate], capsize=1.2,
                    linewidth=0.7, ecolor=colour, color=colour, marker=POOLING_MARKER[pooling],
                    markersize=3, linestyle="none", markeredgecolor=colour,
                    markerfacecolor=colour if pooling == "stats" else "white",
                    label=L.text("attack_series", lang, layer=layer,
                                 pooling=L.text(f"pooling_{pooling}", lang)))
    ax.set_xticks(x)
    ax.set_xticklabels(attacks)
    if style.width_mm < 100:                                    # the names do not fit side by side
        ax.tick_params(axis="x", labelrotation=90)
    ax.set_xlabel(L.text("attack_x", lang), fontsize=7.5)
    ax.set_ylabel(L.text("attack_y", lang), fontsize=7.5)
    ax.tick_params(labelsize=7)
    fig.legend(loc="outside lower center", ncol=3 if style.width_mm >= 100 else 2, fontsize=7,
               frameon=False, columnspacing=2.0)
    return finish(fig, lang, style)


# Padding deviation ------------------------------------------------------------------------------------

PADDING_COMPARISONS = {"no_mask": ("-", "o"), "mask": (":", "^")}


def padding_deviation_figure(per_layer: pd.DataFrame, sample: str = "random",
                             statistic: str = "mean", condition: str = "trim40",
                             encoder: str = "wavlm-base", lang: str = "en", style: Style = THESIS):
    """Relative deviation of padded from unpadded features at each layer.

    ``per_layer``: the per-layer table of ``padding.padding_deviation``
    (condition, sample, comparison, layer, statistic, rel_mean_diff). Teal:
    clean; red: trimmed. Solid with circles: without an attention mask;
    dotted with triangles: with one. The vertical line marks layer 4. Legend
    below the axes. Returns the figure.
    """
    _require(per_layer, ["condition", "sample", "comparison", "layer", "statistic",
                         "rel_mean_diff"], "padding deviation")
    table = per_layer[(per_layer["sample"] == sample) & (per_layer["statistic"] == statistic)]
    colours = _condition_colours(condition)
    plt = pyplot(style=style)
    fig, ax = plt.subplots(figsize=(PRINT_WIDTH_IN, 8.0 / 2.54), layout="constrained")
    layers = None
    for cond in (BASE, condition):
        for comparison, (line, marker) in PADDING_COMPARISONS.items():
            part = table[(table["condition"] == cond)
                         & (table["comparison"] == comparison)].sort_values("layer")
            found = [int(k) for k in part["layer"]]
            if not found or (layers is not None and found != layers):
                raise MissingRows(f"padding deviation: layers {found} for {cond}, {comparison}")
            layers = found
            ax.plot(part["layer"], _finite(part["rel_mean_diff"], "padding deviation"),
                    color=colours[cond], linestyle=line, marker=marker, markersize=3.0,
                    linewidth=1.1, label=L.text("padding_series", lang, condition=condition_label(cond, lang),
                                                comparison=L.text(f"padding_{comparison}", lang)))
    ax.axvline(4, color=SLATE_GRAY, linewidth=0.6)
    ax.set_xticks(layers)
    ax.set_xlabel(L.text("encoder_layer", lang, encoder=encoder_label(encoder)), fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_ylabel(L.text("padding_y", lang), fontsize=8)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=7, frameon=False,
               title=L.text("padding_legend", lang), title_fontsize=7, columnspacing=2.0,
               handlelength=2.2)
    return finish(fig, lang, style)


INTERVAL_TABLE = ["condition", "sample", "statistic", "layer", "quantity", "estimate", "ci_low", "ci_high"]


def padding_encoders_figure(intervals: Mapping[str, pd.DataFrame], floors: Mapping[str, pd.DataFrame],
                            sample: str = "random", statistic: str = "mean",
                            condition: str = "trim40", lang: str = "en", style: Style = THESIS):
    """Relative deviation of padded from unpadded features at each layer, one
    panel per encoder, with file-level intervals and the noise floor.

    ``intervals``: encoder -> ``padding_deviation_intervals`` (condition,
    sample, statistic, layer, quantity in {no_mask, mask}, estimate, ci_low,
    ci_high). ``floors``: encoder -> ``padding_noise_floor_intervals``
    (quantity = floor): the deviation between a GPU and a CPU pass of the
    same unpadded input. Teal: clean; red: trimmed; solid with circles:
    without an attention mask; dotted with triangles: with one; the bars are
    the file-level intervals. The band spans the intervals of the noise floor
    of both conditions. The y axis is logarithmic and shared. Returns the
    figure.
    """
    from matplotlib.patches import Patch

    encoders = list(intervals)
    if not encoders or list(floors) != encoders:
        raise MissingRows(f"padding of the encoders: intervals of {encoders}, floors of {list(floors)}")
    colours = _condition_colours(condition)
    plt = pyplot(style=style)
    fig, axes = plt.subplots(1, len(encoders), sharey=True, layout="constrained", squeeze=False,
                             figsize=(PRINT_WIDTH_IN, 7.6 / 2.54))
    for ax, encoder in zip(axes[0], encoders):
        name = f"padding of the encoders, {encoder}"
        tables = {}
        for kind, table in (("deviation", intervals[encoder]), ("floor", floors[encoder])):
            _require(table, INTERVAL_TABLE, name)
            tables[kind] = table[(table["sample"] == sample) & (table["statistic"] == statistic)]
        layers = sorted(int(k) for k in pd.unique(tables["deviation"]["layer"]))

        def series(kind: str, cond: str, quantity: str) -> np.ndarray:
            table = tables[kind]
            part = table[(table["condition"] == cond) & (table["quantity"] == quantity)].sort_values("layer")
            if [int(k) for k in part["layer"]] != layers:
                raise MissingRows(f"{name}: {cond}, {quantity} does not hold every layer once")
            values = _finite(part[["estimate", "ci_low", "ci_high"]].to_numpy().T, name)
            if (values <= 0).any():
                raise MissingRows(f"{name}: {cond}, {quantity} has a value that a logarithmic axis cannot show")
            return values

        floor = [series("floor", cond, "floor") for cond in (BASE, condition)]
        ax.fill_between(layers, np.minimum(floor[0][1], floor[1][1]), np.maximum(floor[0][2], floor[1][2]),
                        color=MIST, edgecolor=SLATE_GRAY, linewidth=0.6, zorder=1)
        for cond in (BASE, condition):
            for comparison, (line, marker) in PADDING_COMPARISONS.items():
                estimate, low, high = series("deviation", cond, comparison)
                ax.errorbar(layers, estimate, yerr=np.vstack([estimate - low, high - estimate]),
                            color=colours[cond], linestyle=line, marker=marker, markersize=2.4,
                            linewidth=0.9, elinewidth=0.6, capsize=1.0, zorder=2,
                            label=L.text("padding_series", lang, condition=condition_label(cond, lang),
                                         comparison=L.text(f"padding_{comparison}", lang)))
        ax.set_yscale("log")
        ax.set_title(ENCODER_NAMES.get(encoder, encoder), fontsize=8)
        ax.set_xlabel(L.text("layer", lang), fontsize=8)
        step = 2 if len(layers) <= 12 else 4
        ax.set_xticks([k for k in layers if k % step == 0])
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel(L.text("padding_encoders_y", lang), fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(Patch(facecolor=MIST, edgecolor=SLATE_GRAY, linewidth=0.6))
    labels.append(L.text("padding_floor", lang))
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=7, frameon=False,
               title=L.text("padding_bars_file", lang), title_fontsize=7, columnspacing=1.6,
               handlelength=2.2)
    return finish(fig, lang, style)


# Probes ---------------------------------------------------------------------------------------------------

BAND_EDGE_PT = 0.5          # outline of a band in a style without transparency
PROBE_PANELS = (("acoustic", ("f0_mean_hz", "hnr_mean_db", "tilt_db_per_khz")),
                ("silence", ("win_lead_40", "pad", "length_in_window")))
PROBE_STYLE = {
    "f0_mean_hz": (FSM_TEAL, "-", "o"),
    "hnr_mean_db": (FSM_RED, "--", "s"),
    "tilt_db_per_khz": (SKY_TEAL, "-.", "D"),
    "win_lead_40": (FSM_TEAL, "-", "o"),
    "pad": (FSM_RED, "--", "s"),
    "length_in_window": (SKY_TEAL, "-.", "D"),
}


def probe_figure(r2: pd.DataFrame, main: str = "speaker", encoder: str = "wavlm-base",
                 lang: str = "en", print_width: bool = False, style: Style = THESIS):
    """Probe R2 per layer: acoustic targets on the left, silence and length
    targets on the right.

    ``r2``: ``probes.probe_all_layers`` of one condition (cv, layer, target,
    control, r2_mean, r2_sd). Thick lines with markers and a band of one
    standard deviation over the folds (in a style without transparency the
    band is opaque and has a thin outline): the ``main`` scheme; thin lines of the
    same colour and dash: the other scheme; grey dotted lines: the control
    with permuted targets (``main`` scheme). Without ``print_width`` the
    figure has the size of the published one, wider than the text, with one
    legend below each panel. With it the figure is PRINT_WIDTH_CM wide with
    no font below MIN_FONT_PT and one legend below both panels in two rows:
    the targets of the left panel above those of the right panel, then the
    thin lines and the control. Returns the figure.
    """
    from matplotlib.lines import Line2D

    _require(r2, ["cv", "layer", "target", "control", "r2_mean", "r2_sd"], "probes")
    panels = [(title, [name for name in names if name in set(r2["target"])])
              for title, names in PROBE_PANELS]
    panels = [(title, names) for title, names in panels if names]
    schemes = list(pd.unique(r2["cv"]))
    if main not in schemes or not panels:
        raise MissingRows(f"probes: no rows of the {main} scheme or of a known target")
    if print_width:
        plt = pyplot(font_size=8, axes_linewidth=0.8, style=style)
        fig, axes = plt.subplots(1, len(panels), figsize=(PRINT_WIDTH_IN, 8.4 / 2.54), sharey=True,
                                 squeeze=False, layout="constrained")
    else:
        plt = pyplot(font_size=10, axes_linewidth=0.8, style=style)
        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + 0.4, 6.4), sharey=True,
                                 squeeze=False)
    scale = 0.75 if print_width else 1.0

    def series_label(name: str, scheme: str) -> str:
        return L.text("probe_series", lang, target=L.text(f"probe_{name}", lang),
                      scheme=L.text(f"probe_scheme_{scheme}", lang) if f"probe_scheme_{scheme}" in L.TEXT
                      else scheme)

    for ax, (title, names) in zip(axes[0], panels):
        for name in names:
            colour, line, marker = PROBE_STYLE[name]
            real = r2[(r2["target"] == name) & (r2["control"] == "real")]
            part = real[real["cv"] == main].sort_values("layer")
            x = part["layer"].to_numpy()
            mean = _finite(part["r2_mean"], "probes")
            sd = _finite(part["r2_sd"], "probes")
            ax.plot(x, mean, linewidth=1.7 * scale, markersize=4 * scale, color=colour, linestyle=line,
                    marker=marker, label=series_label(name, main))
            ax.fill_between(x, mean - sd, mean + sd, linewidth=0, **see_through(colour, 0.18, style))
            if style.opaque:
                # A band without transparency hides the band behind it: a thin
                # outline in the colour of the series, above every band, keeps
                # the extent of each band visible where bands overlap.
                ax.fill_between(x, mean - sd, mean + sd, facecolor="none", edgecolor=colour,
                                linewidth=BAND_EDGE_PT, zorder=1.5)
            for other in schemes:
                if other == main:
                    continue
                o = real[real["cv"] == other].sort_values("layer")
                ax.plot(o["layer"], _finite(o["r2_mean"], "probes"), linestyle=line,
                        linewidth=0.8 * scale, label=series_label(name, other),
                        **see_through(colour, 0.8, style))
            control = r2[(r2["target"] == name) & (r2["control"] == "shuffled")
                         & (r2["cv"] == main)].sort_values("layer")
            if control.empty:
                raise MissingRows(f"probes: no control rows for {name}")
            ax.plot(control["layer"], _finite(control["r2_mean"], "probes"), color=SLATE_GRAY,
                    linestyle=":", linewidth=0.9 * scale, marker=marker, markersize=2.5 * scale,
                    label=L.text("probe_control", lang) if name == names[0] else None)
        ax.axhline(0, color=DEEP_TEAL, linewidth=0.6)
        ax.set_title(L.text(f"probe_{title}", lang), fontsize=8 if print_width else 10)
        ax.set_xlabel(L.text("encoder_layer", lang, encoder=encoder_label(encoder)))
        ax.set_xticks(sorted(int(k) for k in pd.unique(r2["layer"])))
        if print_width:
            ax.tick_params(labelsize=7)
        else:
            ax.legend(loc="upper center", bbox_to_anchor=(0.0, -0.13, 1.0, 0.0), mode="expand",
                      ncol=2, fontsize=6, frameon=False, borderaxespad=0.0)
    axes[0][0].set_ylabel(L.text("probe_y", lang))
    if not print_width:
        fig.tight_layout()
        return finish(fig, lang, style)
    # One legend in two rows: a column holds the target of the left panel
    # above the target of the right panel that has the same style.
    handles = []
    rows = [names for _, names in panels]
    for position in range(max(len(names) for names in rows)):
        for names in rows:
            if position < len(names):
                colour, line, marker = PROBE_STYLE[names[position]]
                handles.append(Line2D([], [], color=colour, linestyle=line, marker=marker, markersize=3,
                                      linewidth=1.3, label=L.text(f"probe_{names[position]}", lang)))
    others = [scheme for scheme in schemes if scheme != main]
    if others:
        scheme = (L.text(f"probe_scheme_{others[0]}", lang) if f"probe_scheme_{others[0]}" in L.TEXT
                  else others[0])
        handles.append(Line2D([], [], color=DEEP_TEAL, linewidth=0.6,
                              label=L.text("probe_thin", lang, scheme=scheme)))
    handles.append(Line2D([], [], color=SLATE_GRAY, linestyle=":", linewidth=0.7, marker="o",
                          markersize=2, label=L.text("probe_control", lang)))
    fig.legend(handles=handles, loc="outside lower center", ncol=(len(handles) + 1) // 2, fontsize=7,
               frameon=False, columnspacing=1.2, handlelength=2.0, handletextpad=0.5)
    return finish(fig, lang, style)


# Noise ceiling of the rank agreement ----------------------------------------------------------------------

CEILING_SERIES = (("ceiling", FSM_TEAL, "o", -0.2), ("cross", SKY_TEAL, "s", 0.0))
CEILING_COLUMNS = ["condition", "test_set", "pooling", "n_splits", "observed_tau", "ceiling_median",
                   "ceiling_low", "ceiling_high", "cross_median", "cross_low", "cross_high"]


def rank_noise_ceiling_figure(ceiling: pd.DataFrame, condition: str = "trim40", lang: str = "en", style: Style = THESIS):
    """The split-half ceiling of Kendall's tau next to the cross-condition tau
    and the tau of all files, per test set and pooling.

    ``ceiling``: ``rank_noise_ceiling`` (one row per test set and pooling).
    Filled circles: the median ceiling over the splits; open squares: the
    median cross-condition tau on the same splits; the bars span the 2.5th
    to the 97.5th percentile. Diamonds: the tau of all files between the
    clean and the trimmed ranking. One panel per test set. Returns the
    figure.
    """
    _require(ceiling, CEILING_COLUMNS, "noise ceiling")
    table = ceiling[ceiling["condition"] == condition]
    splits = sorted(int(n) for n in pd.unique(table["n_splits"]))
    if len(splits) != 1:
        raise MissingRows(f"noise ceiling: one number of splits per figure, found {splits}")
    poolings = ("stats", "mean")
    plt = pyplot(style=style)
    fig, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH_IN, 7.0 / 2.54), sharey=True,
                             layout="constrained")
    x = np.arange(len(poolings), dtype=np.float64)
    for ax, (test_set, panel) in zip(axes, test_set_panels(lang)):
        rows = [_one(table, "noise ceiling", test_set=test_set, pooling=pooling) for pooling in poolings]
        for key, colour, marker, offset in CEILING_SERIES:
            median = _finite([row[f"{key}_median"] for row in rows], "noise ceiling")
            low = _finite([row[f"{key}_low"] for row in rows], "noise ceiling")
            high = _finite([row[f"{key}_high"] for row in rows], "noise ceiling")
            ax.errorbar(x + offset, median, yerr=np.vstack([median - low, high - median]), color=colour,
                        marker=marker, markersize=4, linestyle="none", capsize=2.5, linewidth=1.1,
                        markerfacecolor=colour if key == "ceiling" else "white",
                        label=L.text(f"ceiling_{'tau' if key == 'ceiling' else 'cross'}", lang))
        ax.plot(x + 0.2, _finite([row["observed_tau"] for row in rows], "noise ceiling"),
                color=DEEP_TEAL, marker="D", markersize=4, linestyle="none",
                label=L.text("ceiling_observed", lang))
        ax.set_xticks(x)
        ax.set_xticklabels([L.text(f"pooling_{pooling}_tick", lang) for pooling in poolings])
        ax.set_xlim(-0.6, len(poolings) - 0.4)
        ax.set_title(panel, fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel(L.text("ceiling_y", lang), fontsize=8)
    found = dict(zip(axes[0].get_legend_handles_labels()[1], axes[0].get_legend_handles_labels()[0]))
    labels = [L.text(key, lang) for key in ("ceiling_tau", "ceiling_cross", "ceiling_observed")]
    handles = [found[label] for label in labels]
    fig.legend(handles, labels, loc="outside lower center", ncol=1, fontsize=7, frameon=False,
               title=L.text("ceiling_bars", lang, n=L.thousands(splits[0], lang)), title_fontsize=7)
    return finish(fig, lang, style)
