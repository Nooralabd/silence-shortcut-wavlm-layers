"""The figures of the paper, in English and in Turkish, from saved tables only.

Nothing is trained and no encoder is loaded: every figure reads tables that
the analysis notebooks wrote under the root. ``FIGURES`` lists the figures
with the tables each one reads (``read_sources`` reads them and records
their sha256); ``build`` draws them in each language, saves a PDF and a
300 dpi PNG under ``<figures>/<lang>/`` with the same file names in both
languages, and checks every figure:

- the figure is PRINT_WIDTH_CM wide, has no font below MIN_FONT_PT and uses
  the palette only (``plots.save_figure``);
- every value of the table that the figure shows is drawn (``expected``
  against ``plots.missing_values``);
- no text holds a hyphen used as a minus, and in Turkish no number on an
  axis has a decimal point.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .. import analysis
from .. import config as cfg
from .. import labels as L
from .. import plots as P
from .. import provenance
from .. import selection as S

Tables = Mapping[str, pd.DataFrame]
REFERENCE = "wavlm-base"
REPLICA = "hubert-base"
PADDING_ENCODERS = ("wavlm-base", "hubert-base", "wavlm-large")
SPLITS = ("train", "dev", "eval", "itw")
CONDITIONS = (P.BASE, "trim40")
LAYERS_SHOWN = (3, 4, 5)
ECDF_COLUMN = "lead_40"


def table_of(encoder: str, name: str) -> str:
    """Path of a table of an encoder, relative to the root."""
    return f"tables/{encoder}/{name}.csv"


def measurement(split: str) -> str:
    """Path of the per-file measurement table of a split, relative to the root."""
    return f"measurements/{split}.csv"


EFFECTS = table_of(REFERENCE, "effects_2x2")
EFFECTS_REPLICA = table_of(REPLICA, "effects_2x2")
SEED_SUMMARY = table_of(REFERENCE, "seed_summary")
CELLS = table_of(REFERENCE, "cells_2x2")
PER_ATTACK = table_of(REFERENCE, "per_attack_effect")
PADDING = table_of(REFERENCE, "padding_deviation")
PROBES = table_of(REFERENCE, "probe_r2")
CEILING = table_of(REFERENCE, "rank_noise_ceiling")
# Columns read of a table that is large; every other table is read whole.
COLUMNS = {measurement(split): ["label", ECDF_COLUMN] for split in SPLITS}


def _rows(table: pd.DataFrame, **keys) -> pd.DataFrame:
    for column, value in keys.items():
        values = value if isinstance(value, (tuple, list)) else (value,)
        table = table[table[column].isin(values)]
    return table


def _values(table: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    return table[list(columns)].to_numpy(dtype=np.float64).ravel()


# One pair of functions per figure: the figure, and the table values it must show. ---------------------

def _ecdf(tables: Tables, lang: str, style: P.Style = P.THESIS):
    titles = P.split_panels(lang)
    return P.silence_ecdf_figure({titles[split]: tables[measurement(split)] for split in SPLITS},
                                 column=ECDF_COLUMN, lang=lang, print_width=True, style=style)


def _ecdf_expected(tables: Tables) -> np.ndarray:
    return np.concatenate([tables[measurement(split)][ECDF_COLUMN].to_numpy(dtype=np.float64)
                           / cfg.SAMPLE_RATE for split in SPLITS])


def _padding(tables: Tables, lang: str, style: P.Style = P.THESIS):
    return P.padding_deviation_figure(tables[PADDING], encoder=REFERENCE, lang=lang, style=style)


def _padding_expected(tables: Tables) -> np.ndarray:
    part = _rows(tables[PADDING], sample="random", statistic="mean", condition=CONDITIONS,
                 comparison=tuple(P.PADDING_COMPARISONS))
    return _values(part, ["rel_mean_diff"])


def matched_summary(tables: Tables) -> pd.DataFrame:
    """The matched cells of the unpadded extraction of the reference encoder, clean and trimmed."""
    summary = _rows(tables[SEED_SUMMARY], encoder=REFERENCE, extraction="unpadded", condition=CONDITIONS)
    return S.matched_cells(summary)


def _layers(tables: Tables, lang: str, style: P.Style = P.THESIS):
    summary = matched_summary(tables)
    return P.layer_eer_figure(summary, S.select_on_dev(summary), lang=lang, style=style)


def _layers_expected(tables: Tables) -> np.ndarray:
    return _values(matched_summary(tables), ["eval_eer_mean", "itw_eer_mean"])


def _cells(tables: Tables, lang: str, style: P.Style = P.THESIS):
    return P.cells_figure(_rows(tables[CELLS], condition="trim40", layer=LAYERS_SHOWN), lang=lang, style=style)


def _cells_expected(tables: Tables) -> np.ndarray:
    return _values(_rows(tables[CELLS], condition="trim40", layer=LAYERS_SHOWN),
                   ["eval_eer_mean", "itw_eer_mean"])


def _effects(tables: Tables, lang: str, style: P.Style = P.THESIS):
    return P.effects_by_layer_figure(tables[EFFECTS], lang=lang, style=style)


def _by_layer_expected(effects: pd.DataFrame) -> np.ndarray:
    part = _rows(effects, condition="trim40", effect=tuple(e for e, _ in P.EFFECT_PANELS))
    return _values(part, ["estimate", "spk_ci_low", "spk_ci_high"])


def _effects_expected(tables: Tables) -> np.ndarray:
    return _by_layer_expected(tables[EFFECTS])


def _per_attack(tables: Tables, lang: str, style: P.Style = P.THESIS):
    return P.per_attack_figure(tables[PER_ATTACK], lang=lang, style=style)


def _per_attack_expected(tables: Tables) -> np.ndarray:
    return _values(_rows(tables[PER_ATTACK], condition="trim40"), ["estimate", "spk_ci_low", "spk_ci_high"])


def probe_rows(tables: Tables) -> pd.DataFrame:
    """The probe table of the untrimmed condition."""
    return _rows(tables[PROBES], condition=P.BASE)


def _probes(tables: Tables, lang: str, style: P.Style = P.THESIS):
    return P.probe_figure(probe_rows(tables), encoder=REFERENCE, lang=lang, print_width=True, style=style)


def _probes_expected(tables: Tables) -> np.ndarray:
    r2 = _rows(probe_rows(tables), target=tuple(P.PROBE_STYLE))
    main = _rows(r2, cv="speaker", control="real")
    mean, sd = _values(main, ["r2_mean"]), _values(main, ["r2_sd"])
    return np.concatenate([_values(_rows(r2, control="real"), ["r2_mean"]),
                           _values(_rows(r2, cv="speaker", control="shuffled"), ["r2_mean"]),
                           mean - sd, mean + sd])


def _forest(tables: Tables, lang: str, style: P.Style = P.THESIS):
    return P.effects_forest_figure(_rows(tables[EFFECTS], layer=LAYERS_SHOWN), lang=lang, style=style)


def _forest_expected(tables: Tables) -> np.ndarray:
    part = _rows(tables[EFFECTS], condition="trim40", layer=LAYERS_SHOWN, effect=P.FOREST_PANELS)
    return _values(part, ["estimate", "file_ci_low", "file_ci_high", "spk_ci_low", "spk_ci_high"])


def _padding_encoders(tables: Tables, lang: str, style: P.Style = P.THESIS):
    return P.padding_encoders_figure(
        {encoder: tables[table_of(encoder, "padding_deviation_intervals")] for encoder in PADDING_ENCODERS},
        {encoder: tables[table_of(encoder, "padding_noise_floor_intervals")] for encoder in PADDING_ENCODERS},
        lang=lang, style=style)


def _padding_encoders_expected(tables: Tables) -> np.ndarray:
    parts = []
    for encoder in PADDING_ENCODERS:
        table = _rows(tables[table_of(encoder, "padding_deviation_intervals")], sample="random",
                      statistic="mean", condition=CONDITIONS, quantity=tuple(P.PADDING_COMPARISONS))
        parts.append(_values(table, ["estimate", "ci_low", "ci_high"]))
        # Of the noise floor the band shows, per layer, the lowest lower limit
        # and the highest upper limit of the two conditions.
        floor = _rows(tables[table_of(encoder, "padding_noise_floor_intervals")], sample="random",
                      statistic="mean", condition=CONDITIONS, quantity="floor")
        by_layer = floor.groupby("layer")
        parts += [by_layer["ci_low"].min().to_numpy(), by_layer["ci_high"].max().to_numpy()]
    return np.concatenate(parts)


def both_encoders(tables: Tables) -> pd.DataFrame:
    """The effects of the reference encoder and of the replica in one table."""
    return pd.concat([tables[EFFECTS], tables[EFFECTS_REPLICA]], ignore_index=True)


def _effects_encoders(tables: Tables, lang: str, style: P.Style = P.THESIS):
    return P.effects_encoders_figure(both_encoders(tables), lang=lang, style=style)


def _effects_encoders_expected(tables: Tables) -> np.ndarray:
    return _by_layer_expected(both_encoders(tables))


def _ceiling(tables: Tables, lang: str, style: P.Style = P.THESIS):
    return P.rank_noise_ceiling_figure(tables[CEILING], lang=lang, style=style)


def _ceiling_expected(tables: Tables) -> np.ndarray:
    return _values(_rows(tables[CEILING], condition="trim40"),
                   ["observed_tau", "ceiling_median", "ceiling_low", "ceiling_high",
                    "cross_median", "cross_low", "cross_high"])


@dataclass(frozen=True)
class Figure:
    """A figure: its file name, the tables it reads (paths relative to the
    root), the function that draws it and the table values it must show."""

    name: str
    sources: tuple[str, ...]
    draw: Callable[..., object]                    # (tables, lang, style=THESIS) -> figure
    expected: Callable[[Tables], np.ndarray]
    # The tolerance of the comparison of the drawn values with the table: an
    # end of an interval is drawn as estimate - (estimate - limit).
    tolerance: float = 1e-9


FIGURES = (
    Figure("ecdf_lead_40", tuple(measurement(split) for split in SPLITS), _ecdf, _ecdf_expected),
    Figure("padding_diff", (PADDING,), _padding, _padding_expected),
    Figure("layers", (SEED_SUMMARY,), _layers, _layers_expected),
    Figure("cross_condition", (CELLS,), _cells, _cells_expected),
    Figure("effects_by_layer", (EFFECTS,), _effects, _effects_expected),
    Figure("per_attack", (PER_ATTACK,), _per_attack, _per_attack_expected),
    Figure("probes_r2", (PROBES,), _probes, _probes_expected),
    Figure("bootstrap_forest", (EFFECTS,), _forest, _forest_expected),
    Figure("padding_three_encoders",
           tuple(table_of(encoder, name) for encoder in PADDING_ENCODERS
                 for name in ("padding_deviation_intervals", "padding_noise_floor_intervals")),
           _padding_encoders, _padding_encoders_expected),
    Figure("effects_by_layer_hubert", (EFFECTS, EFFECTS_REPLICA), _effects_encoders,
           _effects_encoders_expected),
    Figure("rank_noise_ceiling", (CEILING,), _ceiling, _ceiling_expected),
)
NAMES = tuple(figure.name for figure in FIGURES)


def read_sources(root: str, figures: Sequence[Figure] = FIGURES) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Read every table the figures need, once.

    Returns the tables by their path relative to the root, and one row per
    figure and table: figure, table, rows, sha256, sha256_of_meta (the sha256
    that the meta file of the table records, or "" without a meta file) and
    ok (the two are equal, or there is no meta file). A missing table raises.
    """
    tables: dict[str, pd.DataFrame] = {}
    facts: dict[str, dict] = {}
    for figure in figures:
        for name in figure.sources:
            if name in tables:
                continue
            path = os.path.join(root, *name.split("/"))
            if not os.path.exists(path):
                raise FileNotFoundError(f"{figure.name}: table {name} is not under {root}")
            if name in COLUMNS:
                tables[name] = pd.read_csv(path, usecols=COLUMNS[name], float_precision="round_trip")
            else:
                tables[name] = analysis.read_table(path)
            meta = analysis._meta(path)
            digest = provenance.sha256_file(path)
            facts[name] = {"rows": len(tables[name]), "sha256": digest,
                           "sha256_of_meta": meta["sha256"] if meta else "",
                           "ok": meta is None or meta["sha256"] == digest}
    rows = [{"figure": figure.name, "table": name, **facts[name]}
            for figure in figures for name in figure.sources]
    return tables, pd.DataFrame(rows, columns=["figure", "table", "rows", "sha256", "sha256_of_meta", "ok"])


HYPHEN_MINUS = re.compile(r"(?<![A-Za-z0-9)}$^{])-\s*[0-9]|\s-\s")


def texts(fig) -> list[str]:
    """Every visible, non-empty text of a figure, tick labels included, after drawing."""
    from matplotlib.text import Text

    fig.canvas.draw()
    return [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def text_problems(fig, lang: str) -> list[str]:
    """Texts that break the rules of a language: a hyphen used as a minus (both
    languages); in Turkish a decimal point in a tick label or "95%"."""
    found = [f"hyphen as a minus: {text!r}" for text in texts(fig) if HYPHEN_MINUS.search(text)]
    if lang == "tr":
        found += [f"decimal point on an axis: {text!r}" for text in P.tick_texts(fig)
                  if re.search(r"[0-9]\.[0-9]", text)]
        found += [f"percent sign after the number: {text!r}" for text in texts(fig)
                  if re.search(r"[0-9]\s?%", text)]
    return found


def build(tables: Tables, out_dir: str, languages: Sequence[str] = L.LANGUAGES,
          figures: Sequence[Figure] = FIGURES, log: Callable[[str], None] = print) -> pd.DataFrame:
    """Draw every figure in every language from ``tables`` (``read_sources``)
    and save it as PNG and PDF under ``<out_dir>/<lang>/``.

    Returns one row per figure and language: figure, lang, png, pdf,
    width_cm, min_font_pt, n_values (table values the figure must show),
    n_missing (of them, not drawn), same_as_first (the drawn numbers equal
    those of the figure in the first language), text_problems and ok. A
    figure that breaks a rule of ``plots.save_figure`` raises; the other
    checks are reported.
    """
    rows = []
    for figure in figures:
        expected = figure.expected(tables)
        reference = None
        for lang in languages:
            fig = figure.draw(tables, lang)
            drawn = P.drawn_numbers(fig)
            if reference is None:
                reference = drawn
            missing = P.missing_values(fig, expected, figure.tolerance)
            problems = text_problems(fig, lang)
            png, pdf = P.save_figure(fig, os.path.join(out_dir, lang, figure.name))
            same = drawn.shape == reference.shape and bool(np.array_equal(drawn, reference))
            rows.append({"figure": figure.name, "lang": lang, "png": png, "pdf": pdf,
                         "width_cm": round(float(fig.get_size_inches()[0]) * 2.54, 6),
                         "min_font_pt": min(P.font_sizes(fig)), "n_values": int(expected.size),
                         "n_missing": int(missing.size), "same_as_first": same,
                         "text_problems": "; ".join(problems),
                         "ok": missing.size == 0 and same and not problems})
            P.pyplot().close(fig)
            log(f"{figure.name} [{lang}]: {expected.size} values, {missing.size} missing"
                + (f", {len(problems)} text problems" if problems else ""))
    return pd.DataFrame(rows)


# The figures in the format of a journal ---------------------------------------------------------------

@dataclass(frozen=True)
class JournalFigure:
    """A figure of the journal version: its name in the journal ("Fig4"), the
    figure of ``FIGURES`` it is, its width, and its height where the height
    does not follow from the proportion of the figure."""

    label: str
    name: str
    width_mm: float
    height_mm: float | None = None


# The figures of the journal version, in the order of the paper. The
# first figure of the paper is drawn in the manuscript source.
JOURNAL_FIGURES = (
    JournalFigure("Fig2", "ecdf_lead_40", 174.0),
    JournalFigure("Fig3", "padding_three_encoders", 174.0),
    JournalFigure("Fig4", "layers", 174.0),
    JournalFigure("Fig5", "cross_condition", 174.0),
    JournalFigure("Fig6", "effects_by_layer", 174.0),
    JournalFigure("Fig7", "per_attack", 84.0, 96.0),
    JournalFigure("Fig8", "probes_r2", 174.0),
    JournalFigure("FigA1", "bootstrap_forest", 174.0),
    JournalFigure("FigC1", "effects_by_layer_hubert", 174.0),
)
POINTS_PER_MM = 72.0 / P.MM_PER_INCH


def journal_sources(journal: Sequence[JournalFigure] = JOURNAL_FIGURES) -> list[Figure]:
    """The figures of ``FIGURES`` that a journal version shows, in its order."""
    by_name = {figure.name: figure for figure in FIGURES}
    return [by_name[item.name] for item in journal]


def pdf_page_mm(path: str) -> tuple[float, float]:
    """Width and height of the page of a PDF file written by matplotlib, in mm."""
    with open(path, "rb") as fh:
        found = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", fh.read())
    if not found:
        raise ValueError(f"{path}: no page size")
    x0, y0, x1, y1 = (float(value) for value in found.groups())
    return (x1 - x0) / POINTS_PER_MM, (y1 - y0) / POINTS_PER_MM


def pdf_fonts(path: str) -> dict[str, bool]:
    """{font name: embedded} of a PDF file written by matplotlib. A font is
    embedded if the file holds a font program for it."""
    with open(path, "rb") as fh:
        data = fh.read()
    names = {name.decode("latin-1") for name in re.findall(rb"/BaseFont\s*/([^\s/<>\[\]]+)", data)}
    programs = len(re.findall(rb"/FontFile[23]?\s", data))
    descriptors = len(re.findall(rb"/Type\s*/FontDescriptor", data))
    return {name: programs >= descriptors > 0 for name in sorted(names)}


def eps_box_mm(path: str) -> tuple[float, float]:
    """Width and height of the bounding box of an EPS file, in mm."""
    with open(path, "rb") as fh:
        head = fh.read(4096)
    found = (re.search(rb"%%HiResBoundingBox:\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", head)
             or re.search(rb"%%BoundingBox:\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", head))
    if not found:
        raise ValueError(f"{path}: no bounding box")
    x0, y0, x1, y1 = (float(value) for value in found.groups())
    return (x1 - x0) / POINTS_PER_MM, (y1 - y0) / POINTS_PER_MM


def eps_fonts(path: str) -> dict[str, bool]:
    """{font name: embedded as a TrueType font} of an EPS file written by matplotlib."""
    with open(path, "rb") as fh:
        data = fh.read()
    names = {name.decode("latin-1") for name in re.findall(rb"/FontName\s*/([^\s/<>\[\]]+)\s+def", data)}
    embedded = len(re.findall(rb"/FontType\s+42\s+def", data))
    return {name: embedded >= len(names) > 0 for name in sorted(names)}


def is_font(name: str, family: str | None) -> bool:
    """True if a font name of a PDF or EPS file ("ABCDEF+ArialMT", "Arial-ItalicMT-0")
    is a face of ``family`` ("Arial")."""
    return family is not None and name.split("+")[-1].startswith(family.replace(" ", ""))


def build_journal(tables: Tables, out_dir: str, journal: Sequence[JournalFigure] = JOURNAL_FIGURES,
                  style: P.Style = P.JOURNAL, log: Callable[[str], None] = print) -> pd.DataFrame:
    """Draw the figures of a journal version in English, in the size and fonts
    of ``style``, and save each as PDF and EPS under ``out_dir`` twice: under
    its own name and under its name in the journal.

    Returns one row per figure: label, figure, files, width_mm, height_mm,
    min_font_pt, max_font_pt, font (of the figure), pdf_width_mm,
    pdf_height_mm, eps_width_mm, pdf_fonts, eps_fonts, fonts_embedded,
    one_font (every font of both files is the font of the style, the symbols
    of mathtext included), n_values, n_missing, same_as_default (the drawn numbers equal those of
    the figure in the default style) and ok. A figure that breaks a rule of
    the style raises (``plots.check_style``).
    """
    by_name = {figure.name: figure for figure in FIGURES}
    rows = []
    for item in journal:
        figure = by_name[item.name]
        own = style.with_width(item.width_mm)
        expected = figure.expected(tables)
        reference = P.drawn_numbers(figure.draw(tables, "en"))
        fig = figure.draw(tables, "en", own)
        if item.height_mm is not None:
            fig.set_size_inches(item.width_mm / P.MM_PER_INCH, item.height_mm / P.MM_PER_INCH)
        # The figure is drawn only inside the settings of the style: a symbol
        # that mathtext has set once keeps the font it was set in.
        with P.style_context(own):
            drawn = P.drawn_numbers(fig)
            missing = P.missing_values(fig, expected, figure.tolerance)
            problems = text_problems(fig, "en")
            files = P.save_vector_figure(fig, os.path.join(out_dir, item.name), own)
            sizes, fonts = P.font_sizes(fig), P.font_names(fig)
        width, height = (float(v) * P.MM_PER_INCH for v in fig.get_size_inches())
        for path in list(files):
            copy = os.path.join(out_dir, item.label + os.path.splitext(path)[1])
            shutil.copyfile(path, copy)
            files.append(copy)
        pdf, eps = files[0], files[1]
        in_pdf, in_eps = pdf_fonts(pdf), eps_fonts(eps)
        embedded = bool(in_pdf) and all(in_pdf.values()) and bool(in_eps) and all(in_eps.values())
        one_font = all(is_font(name, own.font) for name in list(in_pdf) + list(in_eps))
        page = pdf_page_mm(pdf)
        # The same numbers, each counted once: a style may draw a value twice
        # (the outline of a band repeats the edge of the band).
        same = bool(np.array_equal(np.unique(drawn), np.unique(reference)))
        rows.append({
            "label": item.label, "figure": item.name, "files": "; ".join(os.path.basename(f) for f in files),
            "width_mm": round(width, 3), "height_mm": round(height, 3), "min_font_pt": min(sizes),
            "max_font_pt": max(sizes), "font": ", ".join(fonts), "pdf_width_mm": round(page[0], 3),
            "pdf_height_mm": round(page[1], 3), "eps_width_mm": round(eps_box_mm(eps)[0], 3),
            "pdf_fonts": ", ".join(in_pdf), "eps_fonts": ", ".join(in_eps), "fonts_embedded": embedded, "one_font": one_font,
            "n_values": int(expected.size), "n_missing": int(missing.size), "same_as_default": same,
            "ok": embedded and one_font and missing.size == 0 and same and not problems
                  and abs(page[0] - item.width_mm) < 0.01 and abs(eps_box_mm(eps)[0] - item.width_mm) < 0.5})
        P.pyplot().close("all")
        log(f"{item.label} {item.name}: {width:.1f} x {height:.1f} mm, fonts {min(sizes):g} to {max(sizes):g} pt, "
            f"{', '.join(fonts)}; {expected.size} values, {missing.size} missing")
    return pd.DataFrame(rows)


def main(arguments: Sequence[str] | None = None) -> int:
    """``python -m ssl_silence.paper.figures <root> <out_dir>``: the figures of
    the journal version from the tables under ``root``, written to ``out_dir``."""
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    if len(arguments) != 2:
        print(main.__doc__)
        return 2
    root, out_dir = arguments
    tables, sources = read_sources(root, journal_sources())
    if not sources["ok"].all():
        print(sources[~sources["ok"]].to_string(index=False))
        raise SystemExit("a table does not have the sha256 of its meta file")
    report = build_journal(tables, out_dir, log=lambda line: None)
    report.to_csv(os.path.join(out_dir, "report.csv"), index=False, lineterminator="\n")
    sources.to_csv(os.path.join(out_dir, "sources.csv"), index=False, lineterminator="\n")
    for row in report.itertuples():
        for name in row.files.split("; "):
            print(f"{name:32s} {row.width_mm:6.1f} x {row.height_mm:6.1f} mm   smallest font {row.min_font_pt:g} pt"
                  f"   {row.font}")
    print(f"{len(report)} figures, all ok: {bool(report['ok'].all())}; fonts embedded: "
          f"{bool(report['fonts_embedded'].all())}; no other font in a file: {bool(report['one_font'].all())}; "
          f"tables: {sources['table'].nunique()}")
    return 0 if report["ok"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
