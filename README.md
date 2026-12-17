# silence-shortcut-wavlm-layers

Code for the study of the silence shortcut in frozen self-supervised speech
representations for audio deepfake detection.

Nur Elabid and Mahmud Esad Arar, Fatih Sultan Mehmet Vakif University.

Paper: N. Elabid and M. E. Arar, "Do Layer Rankings Survive Silence Trimming?
The Silence Shortcut in Frozen WavLM Representations for Audio Deepfake
Detection", arXiv:2611.32457, 2026, <https://arxiv.org/abs/2611.32457>.
The code and the result tables of the arXiv version are the first release
of this repository, archived on Zenodo: <https://doi.org/10.5281/zenodo.24506386>.
The second release adds the code and the result tables of the journal
version of the paper, which is under review; [CHANGELOG.md](CHANGELOG.md)
lists what it adds.

A frozen encoder (WavLM Base, HuBERT Base) produces the hidden states of every
transformer layer once. They are pooled over time (mean, or mean and standard
deviation) and cached, and a small classifier is trained per layer. Each model
is trained on ASVspoof 2019 LA audio that is either unchanged (`clean`) or
stripped of leading and trailing silence (`trim40`, `trim20`, `trim15`), and
tested on the ASVspoof 2019 LA evaluation set and, zero-shot, on In-the-Wild in
all four train/test combinations.

The journal version reports:

- WavLM Base: all 12 layers, two pooling methods and five seeds, with
  trimming at 40 dB for every layer and at 20 and 15 dB for layers 3 to 5
  in all four cells; Holm and Benjamini-Hochberg adjustments of the effects
  at 40 dB; the noise ceiling of the rank agreement.
- HuBERT Base: the same design, analysed under the pre-registered
  replication rule ([docs/analysis_plan_hubert.md](docs/analysis_plan_hubert.md)).
- A condition in which the WebRTC voice activity detector replaces the
  energy threshold (WavLM Base, layers 3 to 5).
- The deviation of padded from unpadded features for WavLM Base, HuBERT
  Base and WavLM Large, with the noise floor between two extractions.

- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): every table, figure and in-text
  number of the paper with its CSV, function and notebook; library versions.
- [docs/conventions.md](docs/conventions.md): the fixed scientific conventions.
- [docs/analysis_plan_hubert.md](docs/analysis_plan_hubert.md): the
  pre-registered analysis plan for the replication with HuBERT Base and the
  padding check on WavLM Large; [docs/preregistration.md](docs/preregistration.md)
  records when and in which state it was committed.
- [docs/deviations.md](docs/deviations.md): the places where the code interprets the
  analysis plan, with the sentence of the plan and what the code does.
- [docs/decisions.md](docs/decisions.md): the definitions outside the plan that
  were fixed before the code that uses them ran.
- [CITATION.cff](CITATION.cff), [LICENSE](LICENSE) (MIT).

## Layout

```
src/ssl_silence/
  config.py       paths, constants, encoder and experiment configuration
  configs/        encoders.yaml, experiments.yaml
  encoders.py     encoder loading through transformers.AutoModel
  audio.py        loading, mono, 16 kHz, centre crop, peak normalisation
  trimming.py     the silence trimming rule
  silence.py      silence measurements and silence-only baselines
  extraction.py   unpadded and padded feature extraction, pooling
  shards.py       feature shards on disk
  classifier.py   the classifier
  training.py     the single training function, run records, score files
  metrics.py      official ASVspoof EER and tandem t-DCF
  selection.py    per-run metric table, seed summaries, dev-only selection
  bootstrap.py    stratified file- and speaker-level bootstrap
  effects.py      the 2x2 train/test design and its effects
  ranking.py      agreement between layer rankings
  padding.py      deviation of padded from unpadded features
  probes.py       acoustic probes
  plots.py        figures (one function per figure, English or Turkish)
  labels.py       every text of the figures in both languages
  verify.py       comparison of tensors, score files and tables
  paper/          paper tables, figures, manuscript parser, in-text numbers
notebooks/        Colab runners: mount, clone, install, call functions
tests/            pytest, CPU, synthetic data
results/          the CSV tables behind the paper, with MANIFEST.csv (path, rows, sha256)
  *.csv           WavLM Base
  vad/            WavLM Base, voice activity detector in place of the energy threshold
  hubert-base/    HuBERT Base
  wavlm-large/    WavLM Large (padding deviation only)
  measurements/   silence and trimming measurements of the audio (no encoder)
```

## Tables and figures of the article

Numbers are those of the journal version; "S" marks Online Resource 1.
Files are under `results/`. Every table of WavLM Base and HuBERT Base
except the padding tables is written by `notebooks/08_analysis.ipynb`
through `analysis.ScoreTables`; the column "Function" names the function
that computes it. Tables 1 and 2 (prior studies, dataset sizes) and
Figure 1 (pipeline) are not computed from result files.

| Item | File | Function | Notebook |
|---|---|---|---|
| Table 3, silence-only classifier | `measurements/silence_only_baseline.csv` | `silence.silence_only_baselines` | `notebooks/05_silence_measurements.ipynb` |
| Table 4, selected configurations | `seed_summary.csv`, `selected_configs_eer_ci.csv` | `selection.seed_summary`, `effects.selected_configs_eer_ci` | `notebooks/08_analysis.ipynb` |
| Table 5, effects of trimming, statistics pooling | `effects_2x2.csv` | `effects.effects_ci` | `notebooks/08_analysis.ipynb` |
| Table 6, Holm and Benjamini-Hochberg | `multiple_comparisons_summary_wavlm-base.csv`, `multiple_comparisons_wavlm-base.csv` | `multiplicity.write_tables` | run as a module on `effects_2x2.csv` |
| Table 7, rank agreement | `rank_agreement.csv`, `rank_agreement_layers.csv` | `ranking.rank_agreement_ci` | `notebooks/08_analysis.ipynb` |
| Table 8, noise ceiling | `rank_noise_ceiling.csv`, `rank_noise_ceiling_splits.csv` | `ranking.noise_ceiling` | `notebooks/08_analysis.ipynb` |
| Table 9, EER per layer in the matched cells | `cells_2x2.csv` | `effects.cells_table` | `notebooks/08_analysis.ipynb` |
| Table 10, In-the-Wild by duration | `itw_by_duration.csv`, `itw_by_duration_ci.csv` | `effects.itw_by_duration`, `effects.itw_by_duration_ci` | `notebooks/08_analysis.ipynb` |
| Table 11, trimming thresholds | `threshold_summary.csv`, `rank_agreement.csv`, `effects_2x2.csv`, `seed_summary.csv`, `fallback_counts.csv`, `measurements/trim_amount.csv` | `ranking.threshold_summary`, `shards.fallback_counts`, `silence.summarise_removed` | `notebooks/08_analysis.ipynb`, `notebooks/05_silence_measurements.ipynb` |
| Table 12, probes | `probe_r2.csv` | `probes.run_probes` | `notebooks/07_probes.ipynb` |
| Table 13, replication units with HuBERT Base | `hubert-base/replication_outcome.csv` (per unit: `hubert-base/replication_comparison.csv`; units of WavLM Base: `docs/replication_units.csv`) | `replication.compare_units`, `replication.outcome_table` | `notebooks/08_analysis.ipynb` |
| Table 14, EER per layer of HuBERT Base | `hubert-base/cells_2x2.csv`, `hubert-base/selected_configs_eer_ci.csv` | `effects.cells_table`, `effects.selected_configs_eer_ci` | `notebooks/08_analysis.ipynb` |
| Table S1, percentile and BCa intervals of tau | `rank_agreement.csv`, `hubert-base/rank_agreement.csv` | `ranking.rank_agreement_ci` | `notebooks/08_analysis.ipynb` |
| Tables S2 and S3, remaining effects and mean pooling | `effects_2x2.csv` | `effects.effects_ci` | `notebooks/08_analysis.ipynb` |
| Figure 2, leading silence | per-file measurement tables (not released; summary in `measurements/silence_summary.csv`) | `plots.silence_ecdf_figure` | `notebooks/05_silence_measurements.ipynb` |
| Figure 3, padding deviation of three encoders | `padding_deviation_intervals.csv`, `padding_noise_floor_intervals.csv`, and the same two files in `hubert-base/` and `wavlm-large/` | `padding.deviation_intervals`, `padding.noise_floor`; `plots.padding_encoders_figure` | `notebooks/06_padding_deviation.ipynb` |
| Figure 4, EER per layer | `seed_summary.csv` | `plots.layer_eer_figure` | `notebooks/09_paper_tables_and_figures.ipynb` |
| Figure 5, four train/test cells | `cells_2x2.csv` | `plots.cells_figure` | `notebooks/09_paper_tables_and_figures.ipynb` |
| Figure 6, effects by layer | `effects_2x2.csv` | `plots.effects_by_layer_figure` | `notebooks/09_paper_tables_and_figures.ipynb` |
| Figure 7, change per attack | `per_attack_effect.csv` | `effects.per_attack_effect_ci`; `plots.per_attack_figure` | `notebooks/09_paper_tables_and_figures.ipynb` |
| Figure 8, probes | `probe_r2.csv` | `plots.probe_figure` | `notebooks/07_probes.ipynb` |
| Figure S1, effects of six configurations | `effects_2x2.csv` | `plots.effects_forest_figure` | `notebooks/09_paper_tables_and_figures.ipynb` |
| Figure S2, effects by layer of both encoders | `effects_2x2.csv`, `hubert-base/effects_2x2.csv` | `plots.effects_encoders_figure` | `notebooks/09_paper_tables_and_figures.ipynb` |
| Voice activity detector (text) | `vad/effects_2x2.csv`, `vad/effects_vad_and_trim40.csv`, `vad/cells_2x2.csv`, `vad/per_attack_effect.csv`, `vad/fallback_counts.csv`, `vad/removed_amount.csv`, `vad/clean_scores_check.csv` | `vad.side_by_side`, `vad.summarise_removed`, `effects.effects_ci`, `vad.clean_scores_check` | `notebooks/10_vad_condition.ipynb` |
| Padding predictions for WavLM Large (text) | `wavlm-large/padding_floor_predictions.csv`, `wavlm-large/padding_mask_reduces.csv` | `padding.floor_predictions`, `padding.mask_reduces_deviation` | `notebooks/06_padding_deviation.ipynb` |

The table bodies are built from these files by `ssl_silence.paper.tables`
(`TABLES` for the arXiv version, `ARTICLE` and `ONLINE_RESOURCE` for the
journal version), and the numbers of the running text by
`ssl_silence.paper.intext`. [REPRODUCIBILITY.md](REPRODUCIBILITY.md) has
the same map by LaTeX label.

## What can be run from this repository

- **The tests.** They run on a CPU with synthetic data and need no dataset
  (see "Installation"). The tests that compare this package with the
  original analysis code are skipped: that code is not public.
- **The numbers of the paper.** `results/` holds the tables that the paper
  tables and the in-text numbers are computed from.
  `pytest --manuscript <file.tex> --tables results` rebuilds every table of
  the paper and every registered in-text number and compares them with the
  manuscript source (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)). For the
  journal version, `--online-resource <file.tex>` names the source of
  Online Resource 1; the article is then compared on its own tables and
  Tables S1 to S3 with that file. The manuscript sources are not in this
  repository.
- **The functions.** Extraction, training, scoring, the bootstrap and every
  table are functions of `src/ssl_silence`. They read the root folder from
  `SSL_SILENCE_ROOT`, and the notebooks show the order of the calls. Outside
  Colab they were run on synthetic data only (the tests).

What cannot be run as it is:

- **The notebooks.** They are the record of how the results were produced
  on Colab. Each of them reads a mapping file on the Drive root of the
  authors that names the folders of the original outputs, and compares its
  results with those outputs; the mapping file and the original outputs are
  not released. `notebooks/01_environment_check.ipynb` also clones the
  original analysis code, and it and
  `notebooks/02_migrate_wavlm_features.ipynb` read original folders that no
  longer exist ([docs/decisions.md](docs/decisions.md), Section 5).
- **Anything that needs the stored features, score files or check tables.**
  They are on the Drive root of the authors and are not released; the check
  tables that `REPRODUCIBILITY.md` names under `results/checks/` are among
  them. Features and scores are recomputed by the functions from the
  datasets.

The repository holds the tables behind the paper only: no audio, features,
score files or per-file measurement tables, and no file larger than 5 MB.
`wavlm-large/padding_deviation_files.csv` (one row per file and layer) is
not included because of its size (7.3 MB); the per-layer values of Figure 3
are in `padding_deviation_intervals.csv` and
`padding_noise_floor_intervals.csv` of each encoder, which are released.

## Installation (local, CPU, tests)

The tests run in an environment of their own with the pinned versions of
`requirements.txt` (Python 3.13, CPU builds of torch and torchaudio).
`tests/test_environment.py` fails if an installed version differs from its
pin. `torchcodec` is optional on a development machine (it needs FFmpeg;
without it every file is read with soundfile) and is checked where it is
installed.

```bash
python -m venv .venv
```

```bash
.venv/bin/python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

```bash
.venv/bin/python -m pip install --no-deps -e .
```

```bash
.venv/bin/python -m pytest
```

On Windows the interpreter is `.venv/Scripts/python.exe`. With `uv`, the
same four steps are `uv venv --python 3.13 .venv` and
`uv pip install --python .venv ...` with the arguments above.

## Data

The datasets are not redistributed.

- ASVspoof 2019 Logical Access (`LA.zip`, with the CM protocols and the
  official ASV scores): https://datashare.ed.ac.uk/handle/10283/3336
- In-the-Wild (`release_in_the_wild.zip`): https://deepfake-total.com/in_the_wild

The two archives are stored once on the Drive root (`datasets/`) and read
from there. In-the-Wild is downloaded from a pinned revision of its Hugging
Face repository (`mueller91/In-The-Wild`), and its sha256 is checked before
every use. Audio, features, score files and archives are never committed.

## Colab workflow

All outputs are written under `ROOT = /content/drive/MyDrive/ssl_silence`
(environment variable `SSL_SILENCE_ROOT`):

```
features/<encoder>/<extraction>/<condition>/<split>_shard_0000.pt
runs/<encoder>/<extraction>/runs.csv, scores/<run_id>.npz
tables/<encoder>/         analysis tables
measurements/             per-file audio measurements (encoder independent)
figures/  checks/
```

Encoders are `wavlm-base` and `hubert-base`; extractions are `unpadded`
(primary) and `padded` (comparison). The notebooks are numbered in execution
order and take the encoder as a parameter where it applies. Long jobs are
resumable. Every metric is computed from the saved scores; layers and
checkpoints are selected on the development set only.

| Notebook | Runtime | Purpose |
|---|---|---|
| `notebooks/01_environment_check.ipynb` | T4 | library versions, tests, reference checks on real files |
| `notebooks/02_migrate_wavlm_features.ipynb` | T4 | copy and verify the existing WavLM Base features |
| `notebooks/03_extract_features.ipynb` | T4 | feature extraction of HuBERT Base, one condition per run, after a short check; re-extraction check of WavLM Base |
| `notebooks/04_train.ipynb` | T4 | classifier training and scoring of one encoder, a pilot of two runs and then the grid; HuBERT Base: checks of the runs, score sets and run records; WavLM Base: comparison with the original scores |
| `notebooks/05_silence_measurements.ipynb` | CPU | silence and trimming measurements of every file, silence-only classifiers, compared with the original tables (gate A5) |
| `notebooks/06_padding_deviation.ipynb` | T4 | deviation of padded from unpadded features of one encoder, with file-level intervals and the noise floor, after a check of the pre-registered files; WavLM Base: comparison with the original table; WavLM Large: the two predictions about the noise floor |
| `notebooks/07_probes.ipynb` | CPU (high RAM, all cores) | acoustic probes of WavLM Base, compared with the original tables (gate A6) |
| `notebooks/08_analysis.ipynb` | T4 (GPU not used) | metrics, intervals, effects, rank agreement and units of one encoder; WavLM Base: comparison with the original tables; HuBERT Base: the tables of the analysis plan, the paired differences to WavLM Base and the replication rule, after a check of the pre-registered files |
| `notebooks/09_paper_tables_and_figures.ipynb` | CPU | the figures of the paper from the saved tables, in English and in Turkish (`figures/en/`, `figures/tr/`), each checked against its table; the tables of the paper are built by `ssl_silence.paper.tables` |
| `notebooks/10_vad_condition.ipynb` | T4 | supplementary condition of WavLM Base, not in the analysis plan: leading and trailing non-speech removed by the WebRTC voice activity detector; extraction, 60 runs for layers 3 to 5, effects next to the condition trimmed at 40 dB |

## Citation

```bibtex
@misc{elabid2026silence,
  title         = {Do Layer Rankings Survive Silence Trimming? The Silence Shortcut in Frozen {WavLM} Representations for Audio Deepfake Detection},
  author        = {Elabid, Nur and Arar, Mahmud Esad},
  year          = {2026},
  eprint        = {2611.32457},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  doi           = {10.48550/arXiv.2611.32457},
  url           = {https://arxiv.org/abs/2611.32457}
}
```
