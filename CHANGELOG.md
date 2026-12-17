# Changelog

## 2.0 (2026-12-17)

Code and result tables of the journal version of the paper. The first
release is unchanged in what it reports; the 24 tables it published are
byte-identical.

Added result tables (`results/`):

- HuBERT Base (`hubert-base/`): seed summary, cells, effects, rank
  agreement, per-attack effects, In-the-Wild by duration, selected
  configurations, thresholds, fallback counts; the replication tables
  (units, comparison per unit, outcome, findings, absence findings; 538 of
  the 608 units in the rule are replicated); the paired differences to
  WavLM Base.
- Padding deviation with file-level intervals, the test of the attention
  mask and the noise floor for WavLM Base, HuBERT Base (`hubert-base/`) and
  WavLM Large (`wavlm-large/`), and the two predictions about the noise
  floor for WavLM Large.
- Noise ceiling of the rank agreement (`rank_noise_ceiling.csv`,
  `rank_noise_ceiling_splits.csv`).
- WebRTC voice activity detector condition of WavLM Base (`vad/`), with the
  check that the retrained clean models reproduce the existing scores.
- Holm and Benjamini-Hochberg adjustments of the effects at 40 dB
  (`multiple_comparisons_wavlm-base.csv`,
  `multiple_comparisons_summary_wavlm-base.csv`).
- For WavLM Base: the total effect of every layer at 20 and 15 dB
  (`effects_matched_cells.csv`), the difference of tau between thresholds
  and the difference between the duration subsets of In-the-Wild.

Added code:

- `paper/tables.py`: the tables of the journal version (`tab:multiple`,
  `tab:ceiling`, `tab:hubert`, `tab:hubert-layers`) and Tables S1 and S3 of
  Online Resource 1; `pytest --manuscript` takes `--online-resource`.
- `paper/intext.py`: the in-text numbers of the journal version.
- `paper/figures.py`, `labels.py`,
  `notebooks/09_paper_tables_and_figures.ipynb`: every figure from the
  saved tables, in English and in Turkish, and in the format of the
  journal (PDF and EPS).
- `plots.py`: the padding deviation of three encoders, the effects by
  layer of two encoders and the noise ceiling.

Changed:

- `README.md` and `REPRODUCIBILITY.md` map every table and figure of the
  article to its file, function and notebook.
- The manuscript parser reads a cell that holds a tabular of its own.

Not released: audio, features, score files, per-file measurement tables,
and the per-file padding table of WavLM Large (larger than 5 MB).

## 1.0 (2026-11-24)

Code and the 24 result tables of the arXiv version (arXiv:2611.32457).
