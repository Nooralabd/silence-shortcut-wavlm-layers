"""Every text of the figures, in English and in Turkish.

The figures of ``ssl_silence.plots`` take a parameter ``lang`` and read all
their labels from ``TEXT``; no label is written in a plotting function. A
text may hold fields (``{layer}``), filled by ``text``.

Rules of the Turkish figures: a decimal comma (0,5), the Unicode minus sign,
"%95" for 95%. "In-the-Wild", "EER", "ASVspoof", "WavLM" and "HuBERT" are
not translated. In both languages a minus is the Unicode minus sign, never
a hyphen.
"""

from __future__ import annotations

LANGUAGES = ("en", "tr")
MINUS = "−"

# key -> (English, Turkish)
TEXT: dict[str, tuple[str, str]] = {
    # Terms
    "layer": ("layer", "katman"),
    "encoder_layer": ("{encoder} layer", "{encoder} katmanı"),
    "pooling_stats": ("stats", "istatistik"),
    "pooling_mean": ("mean", "ortalama"),
    # Under a tick of an axis (two lines in Turkish).
    "pooling_stats_tick": ("stats pooling", "istatistik\nhavuzlama"),
    "pooling_mean_tick": ("mean pooling", "ortalama\nhavuzlama"),
    "pooling_stats_series": ("statistics pooling", "istatistik havuzlama"),
    "pooling_mean_series": ("mean pooling", "ortalama havuzlama"),
    "condition_clean": ("clean", "temiz"),
    "condition_trim40": ("trimmed", "kırpılmış"),
    "condition_trim20": ("trimmed at 20 dB", "20 dB ile kırpılmış"),
    "condition_trim15": ("trimmed at 15 dB", "15 dB ile kırpılmış"),
    "class_0": ("bonafide", "gerçek"),
    "class_1": ("spoof", "sahte"),
    "eer_percent": ("EER (%)", "EER (%)"),
    # Test sets and splits
    "panel_eval": ("(a) ASVspoof 2019 LA eval", "(a) ASVspoof 2019 LA değerlendirme kümesi"),
    "panel_itw": ("(b) In-the-Wild", "(b) In-the-Wild"),
    "set_eval": ("ASVspoof 2019 eval", "ASVspoof 2019 değerlendirme kümesi"),
    # The same names where they stand beside a row of panels (a line break in Turkish).
    "row_eval": ("(a) ASVspoof 2019 LA eval", "(a) ASVspoof 2019 LA\ndeğerlendirme kümesi"),
    "row_itw": ("(b) In-the-Wild", "(b) In-the-Wild"),
    "cell_set_eval": ("ASVspoof 2019 eval", "ASVspoof 2019\ndeğerlendirme kümesi"),
    "cell_set_itw": ("In-the-Wild", "In-the-Wild"),
    "set_itw": ("In-the-Wild", "In-the-Wild"),
    # Titles of the panels of the silence distribution. In Turkish the split
    # names are longer than a panel is wide, so they stand on a second line;
    # a title of one line sits on the line of the split names.
    "split_train": ("ASVspoof train", "ASVspoof\neğitim"),
    "split_dev": ("ASVspoof dev", "ASVspoof\ngeliştirme"),
    "split_eval": ("ASVspoof eval", "ASVspoof\ndeğerlendirme"),
    "split_itw": ("In-the-Wild", "In-the-Wild"),
    # Silence distribution
    "ecdf_x": ("leading silence in file (s)", "dosya başındaki sessizlik (s)"),
    "ecdf_y": ("cumulative fraction of files", "dosyaların birikimli oranı"),
    # EER per layer
    "condition_and_pooling": ("{condition}, {pooling} pooling", "{condition}, {pooling} havuzlama"),
    "dev_marker": ("marker = dev-selected layer", "işaret = geliştirme kümesinde seçilen katman"),
    "panel_of_encoder": ("{panel}, {encoder}", "{panel}, {encoder}"),
    # The four cells
    "trained": ("trained {condition}", "{condition} ile eğitilmiş"),
    "cell_title": ("L{layer}, {pooling}", "Katman {layer}\n{pooling}"),
    "cell_y": ("{test_set}\nEER (%)", "{test_set}\nEER (%)"),
    # The letters of the two conditions are the same in both languages, as in
    # E(C,T) and in the names of the effects.
    "cell_clean_tick": ("C", "C"),
    "cell_trimmed_tick": ("T", "T"),
    "cell_x": ("test condition (C = clean, T = trimmed)", "test koşulu (C = temiz, T = kırpılmış)"),
    # Effects
    "effect_delta_test": ("Test effect, $\\Delta_{{\\mathrm{{test}}}}$",
                          "Test etkisi, $\\Delta_{{\\mathrm{{test}}}}$"),
    "effect_interaction": ("Interaction, $I$", "Etkileşim, $I$"),
    "row_y": ("{row}\nEER difference (pp)", "{row}\nEER farkı (yp)"),
    "bars_spk": ("bars = 95% speaker-level CI", "çubuklar = %95 konuşmacı düzeyinde GA"),
    "bars_file": ("bars = 95% file-level CI", "çubuklar = %95 dosya düzeyinde GA"),
    "forest_delta_total": ("(a) trimmed − clean", "(a) kırpılmış − temiz"),
    "forest_delta_test": ("(b) test trimming, clean-trained model",
                          "(b) testte kırpma, temiz eğitimli model"),
    "forest_delta_test_t": ("(c) test trimming, trimmed-trained model",
                            "(c) testte kırpma, kırpılmış eğitimli model"),
    "forest_interaction": ("(d) interaction", "(d) etkileşim"),
    "forest_title": ("{panel}\n{test_set}", "{panel}\n{test_set}"),
    "forest_config": ("{pooling} / L{layer}", "{pooling} / Katman {layer}"),
    "forest_x": ("EER difference (percentage points)", "EER farkı (yüzde puan)"),
    "ci_file": ("file-level 95% CI", "dosya düzeyinde %95 GA"),
    "ci_spk": ("speaker-level 95% CI", "konuşmacı düzeyinde %95 GA"),
    "circle_stats": ("circle = stats pooling", "daire = istatistik havuzlama"),
    "square_mean": ("square = mean pooling", "kare = ortalama havuzlama"),
    # Per attack
    "attack_series": ("{pooling} pooling, L{layer}", "{pooling} havuzlama, katman {layer}"),
    "attack_x": ("ASVspoof 2019 eval attack", "ASVspoof 2019 değerlendirme kümesi saldırısı"),
    "attack_y": ("EER trimmed − clean (percentage points)", "EER kırpılmış − temiz (yüzde puan)"),
    # Padding
    "padding_no_mask": ("without attention mask", "dikkat maskesi olmadan"),
    "padding_mask": ("with attention mask", "dikkat maskesiyle"),
    "padding_series": ("{condition}, {comparison}", "{condition}, {comparison}"),
    "padding_y": ("relative mean difference", "göreli ortalama fark"),
    # The y axis of the figure of the three encoders (the term of the thesis in Turkish).
    "padding_encoders_y": ("relative mean difference", "göreli sapma"),
    "padding_legend": ("solid = no mask, dotted = mask", "düz = maskesiz, noktalı = maskeli"),
    "padding_floor": ("GPU–CPU noise floor", "GPU–CPU gürültü tabanı"),
    "padding_bars_file": ("bars = 95% file-level CI", "çubuklar = %95 dosya düzeyinde GA"),
    # Probes
    "probe_acoustic": ("acoustic targets", "akustik hedefler"),
    "probe_silence": ("silence targets", "sessizlik hedefleri"),
    "probe_f0_mean_hz": ("mean F0", "ortalama F0"),
    "probe_hnr_mean_db": ("mean HNR", "ortalama HNR"),
    "probe_tilt_db_per_khz": ("spectral tilt", "spektral eğim"),
    "probe_win_lead_40": ("leading silence in window", "penceredeki baş sessizlik"),
    "probe_pad": ("zero-padding", "sıfır dolgu"),
    "probe_length_in_window": ("utterance length in window", "pencere içindeki uzunluk"),
    "probe_series": ("{target} ({scheme} CV)", "{target} ({scheme} ÇD)"),
    "probe_scheme_speaker": ("speaker", "konuşmacı"),
    "probe_scheme_random": ("random", "rastgele"),
    "probe_control": ("shuffled control", "karıştırılmış hedef kontrolü"),
    "probe_y": ("cross-validated R$^2$", "çapraz doğrulamalı R$^2$"),
    "probe_thin": ("thin line = {scheme} folds", "ince çizgi = {scheme} katlar"),
    # Noise ceiling of the rank agreement
    "ceiling_tau": ("split-half ceiling $\\tau$", "gürültü tavanı $\\tau$"),
    "ceiling_cross": ("cross-condition $\\tau$ on the same splits", "çapraz koşul $\\tau$"),
    "ceiling_observed": ("$\\tau$ of all files (clean vs. trimmed)",
                         "tüm dosyaların $\\tau$ değeri (temiz ve kırpılmış)"),
    "ceiling_y": ("Kendall's $\\tau$", "Kendall $\\tau$"),
    "ceiling_bars": ("bars = 2.5th to 97.5th percentile of {n} splits",
                     "çubuklar = {n} bölmenin 2,5 ile 97,5 yüzdelikleri"),
}


def text(key: str, lang: str = "en", **fields) -> str:
    """The text of ``key`` in ``lang``, with its fields filled."""
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}: one of {LANGUAGES}")
    return TEXT[key][LANGUAGES.index(lang)].format(**fields)


def number(value: str, lang: str = "en") -> str:
    """A printed number in ``lang``: the Unicode minus in both languages and
    a decimal comma in Turkish. ``value`` is the number as text ("-0.5")."""
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}: one of {LANGUAGES}")
    value = value.replace("-", MINUS)
    return value.replace(".", ",") if lang == "tr" else value


def thousands(value: int, lang: str = "en") -> str:
    """An integer with its thousands separator: 1,000 in English, 1.000 in Turkish."""
    grouped = f"{int(value):,}"
    return grouped.replace(",", ".") if lang == "tr" else grouped
