"""The tables that the journal version adds, built from small invented tables."""

from __future__ import annotations

import pandas as pd
import pytest

from ssl_silence.paper import manuscript as M
from ssl_silence.paper import tables as T

EFFECTS = [effect for effect, _ in T.EFFECT_LABELS]


def write(folder, name: str, rows: list[dict]) -> None:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("journal_tables")
    write(out, T.MULTIPLE, [
        {"encoder": "wavlm-base", "condition": condition, "test_set": test_set, "effect": effect,
         "n_interval_excludes_zero": 20 - i - 10 * t, "n_unadjusted": 1, "n_holm": 18 - i - 10 * t,
         "n_bh": 19 - i - 10 * t}
        for condition in ("trim40", "trim20") for t, test_set in enumerate(("eval", "itw"))
        for i, effect in enumerate(EFFECTS)])
    write(out, T.CEILING, [
        {"encoder": "wavlm-base", "condition": "trim40", "test_set": test_set, "pooling": pooling,
         "observed_tau": 0.5758 + t / 10, "ceiling_median": 0.848 + p / 100, "ceiling_low": -0.152,
         "ceiling_high": 0.97, "cross_median": 0.515, "cross_low": 0.0, "cross_high": 0.667}
        for t, test_set in enumerate(("itw", "eval")) for p, pooling in enumerate(("stats", "mean"))])
    outcome = []
    for finding, test_sets in (("effect", ("eval", "itw")), ("rank_agreement", ("eval", "itw")),
                               ("per_attack", ("eval",)), ("duration", ("itw",))):
        for c, condition in enumerate(("trim40", "trim20", "trim15")):
            if finding == "duration" and c:
                continue
            for t, test_set in enumerate(test_sets):
                outcome.append({"finding": finding, "condition": condition, "test_set": test_set,
                                "n_in_rule": 10 + c + t, "n_replicated": 5 + c})
    write(out, T.HUBERT_OUTCOME, outcome)
    write(out, T.HUBERT_CELLS, [
        {"condition": "trim40", "pooling": pooling, "layer": layer, "cell": cell,
         "eval_eer_mean": layer + c / 4 + p, "itw_eer_mean": 20 + layer + c / 4 + p}
        for p, pooling in enumerate(("stats", "mean")) for layer in T.LAYERS
        for c, cell in enumerate(("cc", "ct", "tc", "tt"))])
    write(out, T.HUBERT_SELECTED, [
        {"selection": "dev-selected", "condition": "clean", "pooling": "stats", "layer": 4},
        {"selection": "dev-selected", "condition": "trim40", "pooling": "stats", "layer": 5},
        {"selection": "reference", "condition": "clean", "pooling": "stats", "layer": 7}])
    rank = [{"encoder": encoder, "condition": condition, "test_set": test_set, "pooling": pooling,
             "kendall_tau": 0.4, "tau_ci_low": 0.2, "tau_ci_high": 0.6, "tau_bca_low": 0.1, "tau_bca_high": 0.5,
             "z0_tau": -0.2, "a_tau": 0.011, "tie_share_tau": 0.1, "kendall_p_exact": p}
            for encoder, conditions, p in (("wavlm-base", T.THRESHOLD_CONDITIONS, 0.1164),
                                           ("hubert-base", ("trim40", "trim20"), 0.1164))
            for condition in conditions for test_set in ("eval", "itw") for pooling in T.POOLINGS]
    for row in rank:
        if (row["encoder"], row["condition"], row["test_set"], row["pooling"]) == (
                "hubert-base", "trim40", "itw", "mean"):
            row["kendall_p_exact"] = 0.00049
    write(out, T.RANK, [row for row in rank if row["encoder"] == "wavlm-base"])
    write(out, T.HUBERT_RANK, [row for row in rank if row["encoder"] == "hubert-base"])
    write(out, T.EFFECTS, [
        {"encoder": "wavlm-base", "condition": "trim40", "test_set": test_set, "pooling": pooling,
         "layer": layer, "effect": effect, "estimate": layer + i / 10, "spk_ci_low": layer - 1.0,
         "spk_ci_high": layer + 1.0}
        for test_set in ("eval", "itw") for pooling in T.POOLINGS for layer in T.LAYERS
        for i, effect in enumerate(EFFECTS)])
    return str(out)


def test_the_registries_of_the_journal_version():
    assert set(T.ARTICLE) == (set(T.TABLES) | set(T.JOURNAL_TABLES)) - set(T.ONLINE_RESOURCE) - {"tab:attack"}
    assert list(T.ONLINE_RESOURCE) == ["tab:bca", "tab:effects-other", "tab:effects-mean"]
    assert not set(T.TABLES) & set(T.JOURNAL_TABLES)


def test_multiple_comparisons(folder):
    header, rows = T.build("tab:multiple", folder, registry=T.ARTICLE)
    assert len(header) == 7 and [row[0] for row in rows] == [label for _, label in T.EFFECT_LABELS]
    # The unadjusted count is the number of intervals that exclude zero, at 40 dB.
    assert rows[0][1:] == ["20", "18", "19", "10", "8", "9"] and rows[5][1:] == ["15", "13", "14", "5", "3", "4"]


def test_noise_ceiling(folder):
    _, rows = T.build("tab:ceiling", folder, registry=T.ARTICLE)
    assert [row[:2] for row in rows] == [["Eval", "stats"], ["Eval", "mean"], ["ITW", "stats"], ["ITW", "mean"]]
    assert rows[0][2:] == ["0.85 [$-$0.15, 0.97]", "0.52 [0.00, 0.67]", "0.68"]
    assert rows[3][2:] == ["0.86 [$-$0.15, 0.97]", "0.52 [0.00, 0.67]", "0.58"]


def test_replication_groups_cover_every_unit_once(folder):
    _, rows = T.build("tab:hubert", folder, registry=T.ARTICLE)
    assert len(rows) == len(T.REPLICATION_GROUPS) + 1
    assert rows[0] == ["Effects, eval, 40~dB", "10", "5"] and rows[3] == ["Effects, ITW, 20/15~dB", "25", "13"]
    assert rows[9] == ["Per attack, 20/15~dB", "23", "13"] and rows[10] == ["ITW duration split, 40~dB", "10", "5"]
    assert rows[-1] == ["Total", "181", "95"]
    tables = T.read_tables(folder, [T.HUBERT_OUTCOME])
    extra = pd.DataFrame([{"finding": "other", "condition": "trim40", "test_set": "eval", "n_in_rule": 1,
                           "n_replicated": 1}])
    with pytest.raises(AssertionError):
        T.hubert({T.HUBERT_OUTCOME: pd.concat([tables[T.HUBERT_OUTCOME], extra])})


def test_layers_of_the_second_encoder(folder):
    _, rows = T.build("tab:hubert-layers", folder, registry=T.ARTICLE)
    assert len(rows) == 12 and rows[0] == ["1", "1.00", "1.75", "21.00", "21.75"]
    assert rows[3] == ["4", "\\textbf{4.00}", "4.75", "\\textbf{24.00}", "24.75"]
    assert rows[4] == ["5", "5.00", "\\textbf{5.75}", "25.00", "\\textbf{25.75}"]


def test_tables_of_the_online_resource(folder):
    _, rows = T.build("tab:bca", folder, registry=T.ONLINE_RESOURCE)
    assert len(rows) == 16 and rows[0][-1] == "0.116" and rows[12][-1] == "0.12" and rows[15][-1] == "0.0005"
    assert [row[0] for row in rows[12:]] == ["40~dB", "", "", ""]
    header, rows = T.build("tab:effects-mean", folder, registry=T.ONLINE_RESOURCE)
    wide = T.build("tab:effects-mean", folder)[1]
    assert len(header) == 5 and rows == [row[1:] for row in wide] and rows[0][0] == "1"


def test_a_cell_on_two_lines_is_read_as_one_cell():
    tex = ("\\begin{table}\n\\label{tab:x}\n\\begin{tabular}{@{}lc@{}}\n"
           "Layer & \\begin{tabular}[b]{@{}c@{}}Rank\\\\(a to b)\\end{tabular} \\\\\n\\midrule\n"
           "1 & 6 \\\\\n7--12 & \\begin{tabular}[t]{@{}c@{}}same\\\\order\\end{tabular} \\\\\n"
           "\\end{tabular}\n\\end{table}\n")
    assert M.tabular_rows(tex, "tab:x") == ["1 & 6", "7--12 & same order"]


def test_the_comparison_with_a_journal_source(folder, tmp_path):
    def source(registry):
        text = ""
        for label in registry:
            _, rows = T.build(label, folder, registry=registry)
            body = "\n".join(" & ".join(row) + " \\\\" for row in rows)
            text += ("\\begin{table}\n\\label{%s}\n\\begin{tabular}{l}\nhead \\\\\n\\midrule\n%s\n"
                     "\\end{tabular}\n\\end{table}\n" % (label, body))
        return text

    labels = ("tab:multiple", "tab:ceiling", "tab:hubert", "tab:hubert-layers")
    article = tmp_path / "article.tex"
    article.write_text(source({label: T.ARTICLE[label] for label in labels}), encoding="utf-8")
    assert M.compare_tables(folder, str(article), labels=labels, registry=T.ARTICLE).empty
    article.write_text(article.read_text(encoding="utf-8").replace("Total & 181 & 95", "Total & 181 & 96"),
                       encoding="utf-8")
    report = M.compare_tables(folder, str(article), labels=labels, registry=T.ARTICLE)
    assert len(report) == 1 and tuple(report.iloc[0][["table", "built", "manuscript"]]) == ("tab:hubert", 95, 96)
    resource = tmp_path / "resource.tex"
    resource.write_text(source({label: T.ONLINE_RESOURCE[label] for label in ("tab:bca", "tab:effects-mean")}),
                        encoding="utf-8")
    assert M.compare_tables(folder, str(resource), labels=("tab:bca", "tab:effects-mean"),
                            registry=T.ONLINE_RESOURCE).empty
