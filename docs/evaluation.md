# Evaluation

We asked mapgen to generate one chart per recording for 192 held-out songs. We chose the checkpoint and search settings on a separate development set. The [benchmark data](../benchmark.json) includes the checkpoint hash, request selections and paired confidence intervals.

## Difficulty targets from 9 to 16

Both models ran on an RTX 3060 with 12 GB of VRAM. Each estimated timing from audio and generated 32 candidates per request in groups of four. We allowed up to five eight-bar revisions with 16 alternatives each. Comfortable mode limited chords to two notes. We used the same seeds for both models and opened the human charts after generation.

| Metric | Earlier model (v7 Layers) | mapgen |
| --- | ---: | ---: |
| Charts within one difficulty point | 185/192 | 182/192 |
| Mean absolute difficulty error | 0.192 | 0.170 |
| Mean difficulty of the hardest 15 seconds above target | 1.352 | 1.317 |
| Note onset F1 | 66.79% | 67.19% |
| Secondary accent F1 | 56.18% | 56.19% |
| Hold start F1 | 17.91% | 17.13% |
| Hold release F1 | 10.08% | 9.30% |
| Three presses on one finger within 420 ms, total | 45 | 23 |
| Charts that violated spacing or chord limits | 0 | 0 |

We counted distinct timestamps within 35 ms of the human chart as matches. The secondary accent score focuses on bass, vocals and accompaniment when the drums are quiet. Each song has one reference arrangement. Other playable arrangements can score poorly against it.

Onset F1 improved by 0.40 percentage points. The 95% paired bootstrap interval was +0.06 to +0.78 points across 20,000 resamples. Intervals for secondary accents, hold starts, releases and mean difficulty error all included zero.

## Easier and harder charts

On a separate 96-song test, we requested 24 charts in each of four difficulty ranges (4–7, 18–22, 22–28 and 28–36). Both models landed within one point on every song. Onset F1 rose from 74.03% to 74.27%. Hold start F1 fell from 20.99% to 19.25% and release F1 fell from 13.04% to 11.65%. The largest drop came at difficulties 22–28.

## Single samples

We also generated one candidate per request on 160 songs across difficulties 4–36. We skipped candidate selection and passage edits. Mean absolute difficulty error fell from 1.63 to 1.42. Onset F1 fell from 72.73% to 72.09%. The hardest 15 seconds averaged 3.79 points above target, up from 3.30. This test and the full search use different difficulty distributions.

## Repeating the evaluation

The [training guide](training.md#package-and-evaluate) includes the evaluation commands. The standard test selection contains 96 requests in the primary difficulty range. We evaluated another 96 disjoint recording groups for the combined result. The benchmark predates the inference optimizations in the current package. It uses the same [checkpoint](https://huggingface.co/xdLawless/mapgen). Sampling can produce different charts across GPU models and software versions.
