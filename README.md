# mapgen

Turn a song into a four-key chart for Quaver, osu!mania or StepMania. You can play it in the browser, download it, or regenerate a few bars that feel off.

[Play or make a map](https://playmapgen.pages.dev) · [Download the weights on Hugging Face](https://huggingface.co/xdLawless/mapgen) · [Train the model](docs/training.md) · [Read the benchmarks](docs/evaluation.md)

[![The Mapgen player with three difficulties for In the Hall of the Mountain King](docs/player.png)](https://playmapgen.pages.dev/?map=in-the-hall-of-the-mountain-king)

Press **Enter** to start and **A S K L** to play. To try your own song, open **Make map**, upload audio or paste a YouTube link, then leave **Auto** selected or choose **Easy**, **Hard** or **Custom**. Choose **Output** to save the charts in your library or download a pack.

On the [hosted player](https://playmapgen.pages.dev), select a generated chart and choose **Share → Create link**. The link includes the recording and all difficulties. It expires after seven days. Only share audio you have permission to distribute.

## Generate charts locally

Already have `mapgen.pt`? Keep it. The faster generator ships in mapgen 0.8.2. The same seed can produce a different pattern after this update.

You'll need Linux, an NVIDIA GPU, FFmpeg, a C++17 compiler and [uv](https://docs.astral.sh/uv/). We tested the generator on an RTX 3060 with 12 GB of VRAM and an RTX 5090.

```bash
git clone https://github.com/adonis-singh/mapgen-4k.git
cd mapgen-4k
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cu128 'torch==2.11.0' 'torchaudio==2.11.0' -e .
uvx --from huggingface_hub hf download xdLawless/mapgen mapgen.pt --local-dir .
```

Replace `song.mp3` with the path to your recording.

```bash
mapgen song.mp3 --checkpoint ./mapgen.pt --format all --out-dir out
```

You'll find three files in `out/`. Each contains the recording and your chart.

| Game | File | Export just this format |
| --- | --- | --- |
| Quaver | `.qp` | `--format qp` |
| osu!mania | `.osz` | `--format osz` |
| StepMania or Etterna | `.zip` with a `.sm` chart | `--format sm` |

The first run downloads [HTDemucs](https://huggingface.co/adefossez/HTDemucs), [Basic Pitch](https://github.com/spotify/basic-pitch) and [Beat This!](https://github.com/CPJKU/beat_this). To skip `--checkpoint` on future runs, put `mapgen.pt` in `~/models/mapgen/`. The package named `mapgen` on PyPI belongs to a different project.

## Adjust the chart

**Auto** picks a pattern that follows the recording and reports its measured difficulty. Use `--difficulty easy` for a lighter arrangement or `--difficulty hard` for more detail. These levels are relative to the song.

Use `--difficulty 12` for a numeric target or `--difficulties 9,12.5,15` to get three charts in one pack. The level names show the requested ratings. The player displays the measured ratings.

When the beat is unclear, mapgen checks whether a pitch continues before choosing a hold. On voice-dominant clips with a weak beat, Auto, Easy and Hard use [Wav2Vec2](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.html) to locate words and the isolated voice to time syllables and pauses. The first such run downloads the English speech model into the Torch cache. Recognition runs locally and saves no transcript. Background music and other languages can reduce accuracy.

| To change | Option |
| --- | --- |
| Maximum simultaneous presses | `--max-chord 2` |
| Tempo and first beat | `--bpm 146 --offset-ms 90` |
| Pattern density | `--nps`, `--burst`, `--stamina` |
| Holds and repeated notes | `--holds`, `--chords`, `--jacks`, `--layering` |
| Pattern mix | `--tech`, `--consistency`, `--jumpstream`, `--rolls`, `--handstream` |
| Sampling | `--seed`, `--candidates`, `--group`, `--rewrites`, `--alternatives` |

For targets from 7 to 18, mapgen uses comfortable mode by default. It favors consistent rhythms and gives each finger more recovery time. Use `--no-comfortable` to turn it off. Run `mapgen --help` for the full list of options.

### Replace eight bars

Extract the `.qua` file for one difficulty from a Quaver pack. This example replaces bars 17 through 24 and keeps the original tempo changes, surrounding notes and holds that cross either boundary. Bar numbers start at 1.

```bash
mapgen song.mp3 --checkpoint ./mapgen.pt --edit-qua original.qua \
  --difficulty 12 --bar 17 --bars 8 --format qp --out-dir revision
```

## Develop and test

- [Build the browser player](player/README.md) or run a generation server.
- [Train mapgen](docs/training.md) from charts, audio and playtest preferences.
- [Compare the results](docs/evaluation.md) against human charts and the earlier model.

Run `python -m unittest discover -s tests` from the repository root. The [player tests](player/README.md#build-and-test) run separately.

## Licenses

| Component | Terms |
| --- | --- |
| Python and C++ code | [Apache 2.0](LICENSE) |
| Browser player | [MPL 2.0](player/LICENSE) and [Quaver attribution](player/NOTICE) |
| [Model weights](https://huggingface.co/xdLawless/mapgen) | [CC BY-NC 4.0](https://huggingface.co/xdLawless/mapgen/blob/main/LICENSE) |
| Demo recordings and charts | [Credits and terms for each track](player/demo/demo.txt) |

The [training guide](docs/training.md#data-sources) lists the source restrictions and third-party models. Only share packs containing music you have permission to distribute.
