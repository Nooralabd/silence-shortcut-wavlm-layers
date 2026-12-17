"""The figures of the default style are drawn pixel for pixel as recorded.

``tests/figure_pixels.json`` holds the sha256 of the rendered pixels of every
figure of ``test_plots.every_figure`` in both languages, recorded before the
figure functions were given a style argument. A change to a figure function
that moves one pixel of a figure in the default style fails here.

The pixels depend on the build of matplotlib and of FreeType and on the
platform, so the comparison runs where these are the recorded ones and is
skipped elsewhere. To record again after a deliberate change, run this file
once with SSL_SILENCE_WRITE_FIGURE_PIXELS=1.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from ssl_silence import plots as P

import test_plots as T

RECORD = Path(__file__).with_name("figure_pixels.json")
WRITE = os.environ.get("SSL_SILENCE_WRITE_FIGURE_PIXELS") == "1"
LANGUAGES = ("en", "tr")


def environment() -> dict:
    import matplotlib
    from matplotlib import ft2font

    return {"matplotlib": matplotlib.__version__, "freetype": ft2font.__freetype_version__,
            "platform": sys.platform}


def pixels(fig) -> str:
    """sha256 of the rendered RGBA buffer of a figure, with its size in pixels."""
    fig.canvas.draw()
    buffer = fig.canvas.buffer_rgba()
    return hashlib.sha256(bytes(buffer)).hexdigest() + f" {buffer.shape[1]}x{buffer.shape[0]}"


def rendered() -> dict[str, str]:
    found = {}
    for lang in LANGUAGES:
        for name, fig in T.every_figure(lang).items():
            found[f"{lang}/{name}"] = pixels(fig)
        P.pyplot().close("all")
    return found


def test_the_figures_of_the_default_style_are_drawn_as_recorded():
    if WRITE:
        RECORD.write_text(json.dumps({"environment": environment(), "pixels": rendered()}, indent=1,
                                     sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        pytest.skip(f"recorded the pixels of the figures in {RECORD.name}")
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    assert len(record["pixels"]) == 22 and {key.split("/")[0] for key in record["pixels"]} == set(LANGUAGES)
    if record["environment"] != environment():
        pytest.skip(f"the pixels were recorded with {record['environment']}, this is {environment()}")
    found = rendered()
    assert sorted(found) == sorted(record["pixels"])
    different = sorted(key for key in found if found[key] != record["pixels"][key])
    assert not different, f"figures of the default style that are drawn differently: {different}"


def test_the_same_figure_is_drawn_twice_with_the_same_pixels():
    first = pixels(P.per_attack_figure(T.attack_table()))
    assert first == pixels(P.per_attack_figure(T.attack_table()))
    assert first != pixels(P.per_attack_figure(T.attack_table(), lang="tr"))
