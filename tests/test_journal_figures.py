"""The figures in the format of a journal: size, fonts and vector files.

Nothing but the size of a figure, the size of its texts, the font and the
file format differs from the default style; the pixels of the default style
are guarded by ``test_figure_pixels``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from ssl_silence import plots as P
from ssl_silence.paper import figures as F

import test_paper_figures as R
import test_plots as T


def installed(font: str) -> bool:
    from matplotlib import font_manager

    return any(entry.name == font for entry in font_manager.fontManager.ttflist)


needs_font = pytest.mark.skipif(not installed(P.JOURNAL.font), reason=f"{P.JOURNAL.font} is not installed")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    P.pyplot().close("all")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """(report, folder) of the journal figures drawn from synthetic tables."""
    root = tmp_path_factory.mktemp("root")
    R.write_root(str(root))
    tables, sources = F.read_sources(str(root), F.journal_sources())
    assert sources["ok"].all()
    out = tmp_path_factory.mktemp("journal")
    return F.build_journal(tables, str(out), log=lambda line: None), out


def test_the_styles():
    assert (P.THESIS.width_mm, P.THESIS.font, P.THESIS.is_default) == (130.0, None, True)
    assert (P.JOURNAL.width_mm, P.JOURNAL.font, P.JOURNAL.min_pt, P.JOURNAL.max_pt) == (174.0, "Arial", 8.0, 12.0)
    assert P.JOURNAL.max_height_mm == 234.0 and P.JOURNAL.opaque and P.JOURNAL_WIDTHS_MM == (174.0, 84.0)
    # The default style leaves every size as it is; the journal style adds a point inside its range.
    assert [P.THESIS.pt(size) for size in (6, 7, 7.5, 10)] == [6, 7, 7.5, 10]
    assert [P.JOURNAL.pt(size) for size in (6, 7, 7.5, 8, 9, 10, 11.5, 14)] == [8, 8, 8.5, 9, 10, 11, 12, 12]
    narrow = P.JOURNAL.with_width(84)
    assert (narrow.width_mm, narrow.font, narrow.min_pt, narrow.opaque) == (84.0, "Arial", 8.0, True)


def test_the_journal_figures_in_the_order_of_the_paper():
    assert [(item.label, item.name, item.width_mm) for item in F.JOURNAL_FIGURES] == [
        ("Fig2", "ecdf_lead_40", 174.0), ("Fig3", "padding_three_encoders", 174.0), ("Fig4", "layers", 174.0),
        ("Fig5", "cross_condition", 174.0), ("Fig6", "effects_by_layer", 174.0), ("Fig7", "per_attack", 84.0),
        ("Fig8", "probes_r2", 174.0), ("FigA1", "bootstrap_forest", 174.0),
        ("FigC1", "effects_by_layer_hubert", 174.0)]
    assert all(item.width_mm in P.JOURNAL_WIDTHS_MM for item in F.JOURNAL_FIGURES)
    assert [figure.name for figure in F.journal_sources()] == [item.name for item in F.JOURNAL_FIGURES]
    assert set(item.name for item in F.JOURNAL_FIGURES) <= set(F.NAMES)


def test_the_default_style_does_nothing_to_a_figure():
    fig = P.per_attack_figure(T.attack_table())
    size, sizes = fig.get_size_inches().tolist(), P.font_sizes(fig)
    assert P.restyle(fig, P.THESIS) is fig and P.finish(fig, "en", P.THESIS) is fig
    assert fig.get_size_inches().tolist() == size and P.font_sizes(fig) == sizes
    assert P.math_settings(P.THESIS) == {}


@needs_font
def test_a_style_changes_size_and_fonts_and_no_drawn_value():
    table = T.attack_table()
    default, journal = P.per_attack_figure(table), P.per_attack_figure(table, style=P.JOURNAL)
    assert np.array_equal(P.drawn_numbers(default), P.drawn_numbers(journal))
    assert P.series_styles(default) == P.series_styles(journal)             # colours, line styles, markers
    assert P.figure_colours(default) == P.figure_colours(journal)
    width, height = journal.get_size_inches() * 25.4
    old_width, old_height = default.get_size_inches() * 25.4
    assert width == pytest.approx(174.0) and height / width == pytest.approx(old_height / old_width)
    with P.style_context(P.JOURNAL):
        journal.canvas.draw()
        assert P.font_names(journal) == ["Arial"] and min(P.font_sizes(journal)) >= 8
        assert max(P.font_sizes(journal)) <= 12
        P.check_style(journal, P.JOURNAL)
    assert min(P.font_sizes(default)) == 7 and P.font_names(default) != ["Arial"]
    # The texts are the same.
    assert T.all_texts(default) == T.all_texts(journal)


@needs_font
def test_check_style_names_what_breaks_a_rule():
    table = T.attack_table()
    with P.style_context(P.JOURNAL):
        with pytest.raises(ValueError, match="mm wide"):
            P.check_style(P.per_attack_figure(table, style=P.JOURNAL), P.JOURNAL.with_width(84))
        fig = P.per_attack_figure(table, style=P.JOURNAL)
        fig.set_size_inches(174 / 25.4, 240 / 25.4)
        with pytest.raises(ValueError, match="mm high"):
            P.check_style(fig, P.JOURNAL)
        fig = P.per_attack_figure(table, style=P.JOURNAL)
        fig.axes[0].set_xlabel("x", fontsize=7, fontfamily="Arial")
        with pytest.raises(ValueError, match="fonts outside"):
            P.check_style(fig, P.JOURNAL)
        fig = P.per_attack_figure(table, style=P.JOURNAL)
        fig.axes[0].set_xlabel("x", fontsize=13, fontfamily="Arial")
        with pytest.raises(ValueError, match="fonts outside"):
            P.check_style(fig, P.JOURNAL)
        fig = P.per_attack_figure(table, style=P.JOURNAL)
        fig.axes[0].set_xlabel("x", fontsize=9, fontfamily="DejaVu Sans")
        with pytest.raises(ValueError, match="not Arial alone"):
            P.check_style(fig, P.JOURNAL)
        fig = P.per_attack_figure(table, style=P.JOURNAL)
        fig.axes[0].plot([0, 1], [0, 1], color=P.FSM_TEAL, alpha=0.5)
        with pytest.raises(ValueError, match="transparent"):
            P.check_style(fig, P.JOURNAL)
        fig = P.per_attack_figure(table, style=P.JOURNAL)
        fig.axes[0].plot([0, 1], [0, 1], color="#FF8800")
        with pytest.raises(ValueError, match="outside the palette"):
            P.check_style(fig, P.JOURNAL)


def test_a_transparent_colour_becomes_the_same_colour_on_white():
    assert P.tint(P.FSM_TEAL, 1.0).upper() == P.FSM_TEAL and P.tint(P.FSM_TEAL, 0.0).upper() == P.WHITE
    assert P.tint("#000000", 0.5) == "#808080"
    assert P.see_through(P.FSM_RED, 0.18, P.THESIS) == {"color": P.FSM_RED, "alpha": 0.18}
    assert P.see_through(P.FSM_RED, 0.18, P.JOURNAL) == {"color": P.tint(P.FSM_RED, 0.18)}
    for colour in (P.FSM_TEAL, P.FSM_RED, P.SKY_TEAL):
        for share in (0.18, 0.8):
            assert P.is_palette_tint(P.tint(colour, share))
    assert not P.is_palette_tint("#FF8800") and not P.is_palette_tint("#00FF00")
    default = P.probe_figure(T.probe_table(), print_width=True)
    opaque = P.probe_figure(T.probe_table(), print_width=True, style=P.JOURNAL)
    assert P.has_transparency(default) and not P.has_transparency(opaque)
    assert np.array_equal(np.unique(P.drawn_numbers(default)), np.unique(P.drawn_numbers(opaque)))
    # A band of the journal figure has the colour that the transparent band shows on white.
    band = opaque.axes[0].collections[0].get_facecolor()[0]
    assert P._hex(band) == P.tint(P.FSM_TEAL, 0.18).upper() and band[3] == 1.0


def test_the_opaque_bands_of_the_probe_figure_have_an_outline_above_every_band():
    default = P.probe_figure(T.probe_table(), print_width=True)
    opaque = P.probe_figure(T.probe_table(), print_width=True, style=P.JOURNAL)
    for before, after in zip(default.axes, opaque.axes):
        assert len(before.collections) == 3 and len(after.collections) == 6        # a band and its outline
        fills, edges = after.collections[0::2], after.collections[1::2]
        for fill, edge, colour in zip(fills, edges, (P.FSM_TEAL, P.FSM_RED, P.SKY_TEAL)):
            assert fill.get_linewidth()[0] == 0 and fill.get_facecolor()[0][3] == 1.0
            assert P._hex(fill.get_facecolor()[0]) == P.tint(colour, 0.18).upper()
            # The outline: 0.5 pt, the colour of the series at full opacity, no fill, the same shape.
            assert edge.get_linewidth()[0] == P.BAND_EDGE_PT == 0.5
            assert P._hex(edge.get_edgecolor()[0]) == colour and edge.get_edgecolor()[0][3] == 1.0
            assert edge.get_facecolor().size == 0 or edge.get_facecolor()[0][3] == 0
            assert np.array_equal(edge.get_paths()[0].vertices, fill.get_paths()[0].vertices)
            assert edge.get_zorder() > max(f.get_zorder() for f in fills)
            assert edge.get_zorder() < min(line.get_zorder() for line in after.lines)
    # The default style has no outline, and nothing of it changed.
    assert all(c.get_linewidth()[0] == 0 for ax in default.axes for c in ax.collections)


@needs_font
def test_the_narrow_per_attack_figure_has_a_legend_of_two_columns():
    wide = P.per_attack_figure(T.attack_table(), style=P.JOURNAL)
    narrow = P.per_attack_figure(T.attack_table(), style=P.JOURNAL.with_width(84))
    assert (wide.legends[0]._ncols, narrow.legends[0]._ncols) == (3, 2)
    assert P.per_attack_figure(T.attack_table()).legends[0]._ncols == 3
    assert narrow.get_size_inches()[0] * 25.4 == pytest.approx(84.0)
    assert [label.get_rotation() for label in narrow.axes[0].get_xticklabels()] == [90.0] * 13
    assert [label.get_rotation() for label in wide.axes[0].get_xticklabels()] == [0.0] * 13


@needs_font
def test_every_journal_figure_has_the_width_the_fonts_and_the_files(built):
    report, out = built
    assert report["label"].tolist() == [item.label for item in F.JOURNAL_FIGURES]
    assert report["ok"].all(), report[~report["ok"]].to_string()
    for item, row in zip(F.JOURNAL_FIGURES, report.itertuples()):
        # Final size: exactly the width of the journal, at most its height.
        assert row.width_mm == pytest.approx(item.width_mm, abs=1e-6)
        assert row.pdf_width_mm == pytest.approx(item.width_mm, abs=0.01)
        assert row.eps_width_mm == pytest.approx(item.width_mm, abs=0.5)        # whole points in the EPS header
        assert 0 < row.height_mm <= 234.0 and row.pdf_height_mm == pytest.approx(row.height_mm, abs=0.01)
        # Fonts: 8 to 12 pt, Arial alone, embedded in both files.
        assert row.min_font_pt >= 8.0 and row.max_font_pt <= 12.0 and row.font == "Arial"
        assert row.fonts_embedded and row.one_font
        # Values: every table value is drawn, as in the default style.
        assert row.n_missing == 0 and row.n_values > 0 and row.same_as_default
        names = row.files.split("; ")
        assert names == [f"{item.name}.pdf", f"{item.name}.eps", f"{item.label}.pdf", f"{item.label}.eps"]
        for suffix in ("pdf", "eps"):
            own = (out / f"{item.name}.{suffix}").read_bytes()
            assert len(own) > 1000 and own == (out / f"{item.label}.{suffix}").read_bytes()
    assert report.loc[report["label"] == "Fig7", "height_mm"].iloc[0] == 96.0
    assert sorted(os.listdir(out)) == sorted(name for row in report["files"] for name in row.split("; "))


@needs_font
def test_the_fonts_are_embedded_in_the_pdf_and_the_eps(built):
    _, out = built
    for item in F.JOURNAL_FIGURES:
        pdf, eps = str(out / f"{item.label}.pdf"), str(out / f"{item.label}.eps")
        in_pdf, in_eps = F.pdf_fonts(pdf), F.eps_fonts(eps)
        assert in_pdf and all(in_pdf.values()) and in_eps and all(in_eps.values()), item.label
        assert all(F.is_font(name, "Arial") for name in list(in_pdf) + list(in_eps)), (item.label, in_pdf, in_eps)
        data = open(pdf, "rb").read()
        assert b"/FontFile2" in data and b"/Subtype /TrueType" in data or b"/Subtype /CIDFontType2" in data
        assert b"/Type3" not in data                                # no font as drawn outlines
        text = open(eps, "rb").read()
        assert b"/FontType 42 def" in text and text.startswith(b"%!PS-Adobe-3.0 EPSF-3.0")
        assert F.pdf_page_mm(pdf)[0] == pytest.approx(item.width_mm, abs=0.01)
    # The symbols of mathtext are in the font of the style too.
    assert set(F.pdf_fonts(str(out / "Fig6.pdf"))) != set() and F.is_font("ABCDEF+Arial-ItalicMT", "Arial")
    assert not F.is_font("ABCDEF+DejaVuSans", "Arial") and not F.is_font("ArialMT", None)


def test_the_readers_of_the_file_headers(tmp_path):
    fig, _ = T.simple_figure(width_cm=8.4)
    with P.style_context(P.THESIS):                             # the page has the size of the figure
        fig.savefig(tmp_path / "a.pdf", format="pdf")
        fig.savefig(tmp_path / "a.eps", format="eps")
    width, height = F.pdf_page_mm(str(tmp_path / "a.pdf"))
    assert width == pytest.approx(84.0, abs=0.01) and height == pytest.approx(2.0 * 25.4, abs=0.01)
    assert F.eps_box_mm(str(tmp_path / "a.eps"))[0] == pytest.approx(84.0, abs=0.5)
    (tmp_path / "empty.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="no page size"):
        F.pdf_page_mm(str(tmp_path / "empty.pdf"))
    assert F.pdf_fonts(str(tmp_path / "empty.pdf")) == {}
    (tmp_path / "empty.eps").write_bytes(b"%!PS-Adobe-3.0 EPSF-3.0")
    with pytest.raises(ValueError, match="no bounding box"):
        F.eps_box_mm(str(tmp_path / "empty.eps"))


@needs_font
def test_the_command_prints_every_file_with_its_size_and_font(tmp_path, capsys):
    root = tmp_path / "root"
    R.write_root(str(root))
    out = tmp_path / "figures_paper" / "journal"
    assert F.main([str(root), str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4 * len(F.JOURNAL_FIGURES) + 1
    assert lines[0].split() == ["ecdf_lead_40.pdf", "174.0", "x", "72.3", "mm", "smallest", "font", "8", "pt", "Arial"]
    assert any(line.startswith("Fig7.eps") and " 84.0 x   96.0 mm" in line for line in lines)
    assert lines[-1].startswith("9 figures, all ok: True; fonts embedded: True; no other font in a file: True")
    assert (out / "report.csv").exists() and (out / "sources.csv").exists() and (out / "FigC1.eps").exists()
    assert F.main([]) == 2
