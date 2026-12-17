"""The figures of the paper in two languages, built from tables under a root."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from ssl_silence import config as cfg
from ssl_silence import plots as P
from ssl_silence import provenance
from ssl_silence.paper import figures as F

import test_plots as T

LAYERS = T.LAYERS


@pytest.fixture(autouse=True)
def close_figures():
    yield
    P.pyplot().close("all")


def seed_summary() -> pd.DataFrame:
    """Matched and crossed cells of two extractions, as the analysis writes them."""
    rng = np.random.default_rng(10)
    rows = []
    for extraction, frames in (("unpadded", ""), ("padded", "all-frames")):
        for condition in ("clean", "trim40", "trim20"):
            for test_condition in ("clean", condition):
                for pooling in T.POOLINGS:
                    for layer in LAYERS if extraction == "unpadded" else (4,):
                        rows.append({"encoder": "wavlm-base", "extraction": extraction, "frames": frames,
                                     "condition": condition, "test_condition": test_condition,
                                     "pooling": pooling, "layer": layer, "n_seeds": 5,
                                     "dev_eer_mean": rng.uniform(0.2, 3), "eval_eer_mean": rng.uniform(1, 16),
                                     "itw_eer_mean": rng.uniform(15, 30)})
    return pd.DataFrame(rows).drop_duplicates(
        ["extraction", "condition", "test_condition", "pooling", "layer"]).reset_index(drop=True)


def cells_all_layers() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = [{"condition": c, "pooling": p, "layer": k, "train_condition": tr, "test_condition": te,
             "eval_eer_mean": rng.uniform(1, 12), "itw_eer_mean": rng.uniform(14, 22)}
            for c in ("trim40", "trim20") for p in T.POOLINGS for k in LAYERS
            for tr in ("clean", c) for te in ("clean", c)]
    return pd.DataFrame(rows)


def probe_both_conditions() -> pd.DataFrame:
    return pd.concat([T.probe_table().assign(condition="clean"),
                      T.probe_table().assign(condition="trim40", r2_mean=0.5)], ignore_index=True)


def shifted(effects: pd.DataFrame) -> pd.DataFrame:
    """The same effects one point higher, so that the two encoders differ."""
    columns = ["estimate", "file_ci_low", "file_ci_high", "spk_ci_low", "spk_ci_high"]
    return effects.assign(**{column: effects[column] + 1.0 for column in columns})


def write_root(root) -> None:
    """Every table the figures read, with its meta file, under ``root``."""
    intervals, floors = T.encoder_intervals()
    rng = np.random.default_rng(12)
    tables = {
        F.PADDING: T.padding_table(),
        F.SEED_SUMMARY: seed_summary(),
        F.CELLS: cells_all_layers(),
        F.EFFECTS: T.effects_table(),
        F.EFFECTS_REPLICA: shifted(T.effects_table(("hubert-base",))),
        F.PER_ATTACK: pd.concat([T.attack_table(), T.attack_table().assign(condition="trim20")]),
        F.PROBES: probe_both_conditions(),
        F.CEILING: T.ceiling_table(),
    }
    for encoder in F.PADDING_ENCODERS:
        tables[F.table_of(encoder, "padding_deviation_intervals")] = intervals[encoder]
        tables[F.table_of(encoder, "padding_noise_floor_intervals")] = floors[encoder]
    for split in F.SPLITS:
        n = 300
        tables[F.measurement(split)] = pd.DataFrame({
            "audio_id": [f"{split}_{i}" for i in range(n)], "label": (rng.random(n) < 0.7).astype(int),
            "lead_40": rng.integers(0, 30_000, n), "trail_40": rng.integers(0, 30_000, n)})
    for name, table in tables.items():
        provenance.write_table(table, os.path.join(root, *name.split("/")))


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    folder = tmp_path_factory.mktemp("root")
    write_root(str(folder))
    return str(folder)


def test_the_figures_and_their_sources():
    assert F.NAMES == ("ecdf_lead_40", "padding_diff", "layers", "cross_condition", "effects_by_layer",
                       "per_attack", "probes_r2", "bootstrap_forest", "padding_three_encoders",
                       "effects_by_layer_hubert", "rank_noise_ceiling")
    sources = {figure.name: figure.sources for figure in F.FIGURES}
    assert sources["ecdf_lead_40"] == ("measurements/train.csv", "measurements/dev.csv",
                                       "measurements/eval.csv", "measurements/itw.csv")
    assert sources["layers"] == ("tables/wavlm-base/seed_summary.csv",)
    assert sources["bootstrap_forest"] == sources["effects_by_layer"] == ("tables/wavlm-base/effects_2x2.csv",)
    assert sources["effects_by_layer_hubert"] == ("tables/wavlm-base/effects_2x2.csv",
                                                  "tables/hubert-base/effects_2x2.csv")
    assert sources["rank_noise_ceiling"] == ("tables/wavlm-base/rank_noise_ceiling.csv",)
    assert len(sources["padding_three_encoders"]) == 6
    assert {name.split("/")[1] for name in sources["padding_three_encoders"]} == set(F.PADDING_ENCODERS)


def test_read_sources_records_every_table_with_its_sha256(root, tmp_path):
    tables, sources = F.read_sources(root)
    assert list(sources.columns) == ["figure", "table", "rows", "sha256", "sha256_of_meta", "ok"]
    assert len(sources) == sum(len(figure.sources) for figure in F.FIGURES) and sources["ok"].all()
    assert set(tables) == set(sources["table"])
    row = sources[sources["table"] == F.CEILING].iloc[0]
    path = os.path.join(root, "tables", "wavlm-base", "rank_noise_ceiling.csv")
    assert row["sha256"] == provenance.sha256_file(path) == row["sha256_of_meta"] and row["rows"] == 4
    # Of a per-file table only the two columns of the figure are read.
    assert list(tables[F.measurement("eval")].columns) == ["label", "lead_40"]
    # A table that was changed after its meta file was written is reported; a missing one raises.
    other = str(tmp_path / "root")
    write_root(other)
    changed = os.path.join(other, "tables", "wavlm-base", "cells_2x2.csv")
    T.cells_table().assign(eval_eer_mean=1.0).to_csv(changed, index=False)
    _, sources = F.read_sources(other)
    assert sources.loc[sources["table"] == F.CELLS, "ok"].tolist() == [False]
    assert sources.loc[sources["table"] != F.CELLS, "ok"].all()
    os.rename(changed, changed + ".away")
    with pytest.raises(FileNotFoundError, match="cross_condition: table tables/wavlm-base/cells_2x2.csv"):
        F.read_sources(other)


def test_build_draws_every_figure_in_both_languages(root, tmp_path):
    tables, _ = F.read_sources(root)
    lines = []
    report = F.build(tables, str(tmp_path / "figures"), log=lines.append)
    assert report["figure"].tolist() == [name for name in F.NAMES for _ in ("en", "tr")]
    assert report["lang"].tolist() == ["en", "tr"] * len(F.NAMES) and len(lines) == len(report)
    assert report["ok"].all() and (report["n_missing"] == 0).all() and report["same_as_first"].all()
    assert (report["width_cm"] == 13.0).all() and (report["min_font_pt"] >= 7).all()
    assert (report["text_problems"] == "").all() and (report["n_values"] > 0).all()
    for lang in ("en", "tr"):
        files = sorted(os.listdir(tmp_path / "figures" / lang))
        assert files == sorted(f"{name}.{suffix}" for name in F.NAMES for suffix in ("pdf", "png"))
    row = report[(report["figure"] == "layers") & (report["lang"] == "tr")].iloc[0]
    assert row["png"] == str(tmp_path / "figures" / "tr" / "layers.png") and os.path.getsize(row["pdf"]) > 0
    # The values a figure must show are the rows of its table that the paper shows.
    values = dict(zip(report["figure"], report["n_values"]))
    assert values["layers"] == 2 * 2 * 12 * 2                     # clean and trimmed, two poolings, two sets
    assert values["cross_condition"] == 6 * 4 * 2 and values["padding_diff"] == 2 * 2 * 12
    assert values["effects_by_layer"] == 2 * 2 * 2 * 12 * 3 and values["effects_by_layer_hubert"] == 2 * 288
    assert values["bootstrap_forest"] == 4 * 2 * 6 * 5 and values["per_attack"] == 13 * 6 * 3
    assert values["rank_noise_ceiling"] == 4 * 7 and values["ecdf_lead_40"] == 4 * 300
    assert values["padding_three_encoders"] == (12 + 12 + 24) * 4 * 3 + (12 + 12 + 24) * 2


def test_a_value_of_the_table_that_is_not_drawn_is_reported(root, tmp_path):
    tables, _ = F.read_sources(root)
    figure = next(f for f in F.FIGURES if f.name == "per_attack")
    other = F.Figure("per_attack", figure.sources, figure.draw,
                     lambda t: np.append(figure.expected(t), 1234.5))
    report = F.build(tables, str(tmp_path), figures=[other], log=lambda line: None)
    assert report["n_missing"].tolist() == [1, 1] and not report["ok"].any()


def test_the_layers_figure_reads_the_unpadded_matched_cells(root):
    tables, _ = F.read_sources(root)
    summary = F.matched_summary(tables)
    assert set(summary["extraction"]) == {"unpadded"} and set(summary["condition"]) == {"clean", "trim40"}
    assert (summary["condition"] == summary["test_condition"]).all() and len(summary) == 48
    assert set(F.probe_rows(tables)["condition"]) == {"clean"}
    both = F.both_encoders(tables)
    assert list(pd.unique(both["encoder"])) == ["wavlm-base", "hubert-base"]


def test_text_problems():
    fig, ax = T.simple_figure()
    ax.set_ylabel("EER trimmed - clean")
    ax.set_title("-0.5 and 95%")
    assert len(F.text_problems(fig, "en")) == 2
    found = F.text_problems(fig, "tr")
    assert any("decimal point" in problem for problem in found) and any("percent" in problem for problem in found)
    fig, ax = T.simple_figure()
    ax.set_ylabel("EER trimmed − clean")
    ax.set_title("dev-selected, In-the-Wild, GPU–CPU, $10^{-3}$")
    assert F.text_problems(fig, "en") == []
    assert F.text_problems(P.localise(fig, "tr"), "tr") == []
    assert cfg.SAMPLE_RATE == 16_000
