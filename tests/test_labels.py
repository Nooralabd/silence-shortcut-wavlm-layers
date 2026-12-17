"""The texts of the figures: one dictionary, two languages."""

from __future__ import annotations

import re
import string
from pathlib import Path

import pytest

from ssl_silence import labels as L

REPO = Path(__file__).resolve().parents[1]
PLOTS = (REPO / "src" / "ssl_silence" / "plots.py").read_text(encoding="utf-8")
# Keys that the figures build from a value (f"condition_{condition}").
BUILT = ("condition_", "class_", "split_", "panel_", "row_", "cell_set_", "pooling_", "effect_", "forest_",
         "padding_", "probe_", "ceiling_", "bars_", "set_")


def fields(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def test_every_text_has_both_languages_and_the_same_fields():
    assert L.LANGUAGES == ("en", "tr")
    for key, pair in L.TEXT.items():
        assert len(pair) == 2 and all(isinstance(text, str) and text.strip() for text in pair), key
        assert fields(pair[0]) == fields(pair[1]), key
        assert all(text == text.strip() for text in pair), key


def test_the_terms_of_the_turkish_figures():
    tr = {key: L.text(key, "tr", **{name: "x" for name in fields(L.TEXT[key][1])}) for key in L.TEXT}
    assert tr["layer"] == "katman" and tr["encoder_layer"] == "x katmanı"
    assert (tr["pooling_mean_series"], tr["pooling_stats_series"]) == ("ortalama havuzlama", "istatistik havuzlama")
    assert tr["pooling_mean_tick"].split() == ["ortalama", "havuzlama"]
    assert (tr["condition_clean"], tr["condition_trim40"]) == ("temiz", "kırpılmış")
    assert (tr["class_0"], tr["class_1"]) == ("gerçek", "sahte")
    assert "değerlendirme kümesi" in tr["panel_eval"] and "değerlendirme kümesi" in tr["set_eval"]
    assert tr["panel_itw"] == "(b) In-the-Wild" and tr["set_itw"] == "In-the-Wild"
    assert tr["eer_percent"] == "EER (%)" and "EER" in tr["attack_y"]
    assert tr["ci_spk"] == "konuşmacı düzeyinde %95 GA" and tr["bars_spk"].endswith("%95 konuşmacı düzeyinde GA")
    assert tr["probe_scheme_speaker"] == "konuşmacı"
    # The word for "speaker" is "konuşmacı" in every Turkish text.
    assert not [key for key, text in tr.items() if "konuşucu" in text.lower()]
    assert sorted(key for key, text in tr.items() if "konuşmacı" in text) == [
        "bars_spk", "ci_spk", "probe_scheme_speaker"]


def test_the_letters_of_the_conditions_are_the_same_in_both_languages():
    """C is the clean condition and T the trimmed one, as in E(C,T) and in the names of the effects."""
    for lang in L.LANGUAGES:
        assert (L.text("cell_clean_tick", lang), L.text("cell_trimmed_tick", lang)) == ("C", "T")
    assert L.text("cell_x") == "test condition (C = clean, T = trimmed)"
    assert L.text("cell_x", "tr") == "test koşulu (C = temiz, T = kırpılmış)"


def test_the_turkish_texts_that_follow_the_thesis():
    tr = {key: pair[1] for key, pair in L.TEXT.items()}
    assert tr["padding_encoders_y"] == "göreli sapma" and tr["padding_y"] == "göreli ortalama fark"
    assert L.text("padding_encoders_y") == L.text("padding_y") == "relative mean difference"
    assert tr["ceiling_tau"] == "gürültü tavanı $\\tau$" and tr["ceiling_cross"] == "çapraz koşul $\\tau$"
    assert tr["probe_control"] == "karıştırılmış hedef kontrolü"
    assert L.text("probe_thin", "tr", scheme=tr["probe_scheme_random"]) == "ince çizgi = rastgele katlar"
    assert tr["probe_length_in_window"] == "pencere içindeki uzunluk"


def test_minus_and_percent_in_both_languages():
    for key in ("attack_y", "forest_delta_total"):
        for lang in L.LANGUAGES:
            text = L.text(key, lang)
            assert L.MINUS in text and " - " not in text, (key, lang)
    assert L.text("bars_spk") == "bars = 95% speaker-level CI"
    assert L.text("ci_spk") == "speaker-level 95% CI" and L.text("ci_file") == "file-level 95% CI"
    for key, (en, tr) in L.TEXT.items():
        assert not re.search(r"[0-9] %", en), key                       # no space before the percent sign
        assert not re.search(r"[0-9]\s?%", tr), key                     # Turkish: %95
        assert not re.search(r"\s-\s|(?<![A-Za-z0-9])-[0-9]", en + " " + tr), key
        assert not re.search(r"[0-9]\.[0-9]", tr), key                  # Turkish: a decimal comma


def test_text_fills_its_fields_and_rejects_another_language():
    assert L.text("encoder_layer", encoder="WavLM") == "WavLM layer"
    assert L.text("encoder_layer", "tr", encoder="WavLM") == "WavLM katmanı"
    assert L.text("cell_title", layer=4, pooling="stats") == "L4, stats"
    assert L.text("effect_delta_test") == "Test effect, $\\Delta_{\\mathrm{test}}$"
    with pytest.raises(ValueError, match="unknown language"):
        L.text("layer", "de")
    with pytest.raises(KeyError):
        L.text("no such text")
    with pytest.raises(KeyError):
        L.text("encoder_layer")                                         # a field is missing


def test_numbers():
    assert L.number("-0.5") == "−0.5" and L.number("-0.5", "tr") == "−0,5"
    assert L.number("12", "tr") == "12" and L.number("2.50", "tr") == "2,50"
    assert L.number("−1.5", "tr") == "−1,5"
    assert L.thousands(1000) == "1,000" and L.thousands(1000, "tr") == "1.000"
    with pytest.raises(ValueError):
        L.number("1", "de")


def test_every_text_is_used_by_a_figure_and_no_label_is_written_in_the_figures():
    for key in L.TEXT:
        assert f'"{key}"' in PLOTS or key.startswith(BUILT), key
    # No English label is left in a call that writes text on a figure.
    written = re.findall(r"(?:set_xlabel|set_ylabel|set_title|supxlabel|label=|title=)\(?\s*f?\"([^\"]*)\"", PLOTS)
    assert [text for text in written if re.search(r"[A-Za-z]{3,}", text) and "{" not in text] == []
