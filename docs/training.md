# Training mapgen

To generate charts with the [trained model](https://huggingface.co/xdLawless/mapgen), follow the [installation instructions](../README.md#generate-charts-locally). This guide covers the training run behind that checkpoint. You’ll need your own recordings, charts and playtest votes.

## Data sources

We used [Etterna packs](https://etternaonline.com/packs), [ranked Quaver charts](https://quavergame.com/playlists/1297) and the [osu! beatmap archive](https://huggingface.co/datasets/project-riz/osu-beatmaps/blob/b82117a5de13b7df5290482aed7cffc49cb76e6d/README.md). The osu! archive specifies research use only. Check the [Quaver terms](https://quavergame.com/docs/legal/terms), [Etterna terms](https://community.etternaonline.com/tos) and permissions for the underlying music and charts before collecting or transferring data.

| Training source | Charts with audio |
| --- | ---: |
| Etterna | 50,562 |
| osu!mania | 16,020 |
| Quaver | 5,658 |
| Total | 72,240 |

The audio split covers 40,486 recordings and 80,567,484 events. Another 114 charts contributed to chart pretraining. We used Chromaprint fingerprints, song metadata and note hashes to keep related recordings together. The full split had 72,354 training charts, 2,182 validation charts, 2,320 test charts and 21 reserved playtest charts. Different encodings of a recording can share a group.

Audio preprocessing uses [HTDemucs](https://github.com/adefossez/demucs#license), [Basic Pitch](https://github.com/spotify/basic-pitch) and [Beat This!](https://github.com/CPJKU/beat_this). The Demucs maintainer flags uncertainty about the pretrained weights. These models have separate terms.

## Prepare the corpus

Install the [Python project](../README.md#generate-charts-locally), `curl` and Chromaprint’s `fpcalc`. Run the Bash commands from the repository root. Start in an empty training directory. The source commands download large archives. Run only the commands for sources you have permission to use.

```bash
root="${AI_MODELS_ROOT:-$HOME/models}/mapgen"
run="$root/training"
cache="$run/cache"
weights="$run/weights"
votes="$run/metrics/votes.json"
mkdir -p "$run/metrics" "$run/holdout" "$weights"
python -m mapgen.sources_v7 quaver "$run/raw"
python -m mapgen.sources_v7 osu "$run/raw"
python -m mapgen.sources_v7 etterna "$run/raw"
python -m mapgen.corpus_v7 "$run" -j 8
```

Put any playtest packs you want to reserve in `$run/holdout`. Each `.qp` should contain `audio.mp3`. Create the development and test selections once. Use the development songs to choose checkpoints.

```bash
python -m mapgen.split_v7 "$cache" --holdout "$run/holdout"
python -m mapgen.prepare_v7 "$cache" -j 8
python -m mapgen.benchmark_v7 "$cache" --split val
python -m mapgen.benchmark_v7 "$cache" --split test
python -m mapgen.transcribe_v7 "$cache" -j 8
python -m mapgen.pulse_v7 "$cache" --weights "$weights" --count 5000
python -m mapgen.stage_v7 plan "$cache" --prefix s
```

The sampling commands assume a corpus large enough for each difficulty band and 5,000 distinct training charts for beat extraction. See [benchmark selection](../mapgen/benchmark_v7.py) and [beat extraction](../mapgen/pulse_v7.py) for the selection rules.

## Extract audio features

For local extraction, create a tar archive for each list of recordings in the queue. The `--consume` option deletes the temporary tar files after extraction. The original recordings stay in the cache.

```bash
mkdir -p "$run/incoming"
for list in "$cache"/queue/s*.txt; do
  name=$(basename "$list" .txt)
  tar -C "$cache" -cf "$run/incoming/$name.tar" -T "$list"
done
python -m mapgen.features_v7 "$run/incoming" "$cache/recordings" --songs 4 --chunks 14 --consume
```

With Colab, install the package on the GPU runtime and run the extractor there instead.

```bash
mkdir -p /content/incoming
python -m mapgen.features_v7 /content/incoming /content/recordings \
  --songs 4 --chunks 14 --wait 3600 --consume
```

On the source machine, set `session` to the Colab CLI session ID. Run the collector and sender in separate shells with the same `cache` and `session` values. Leave the collector running until every recording has returned.

```bash
python -m mapgen.stage_v7 collect "$cache" "$session" --idle 3600
python -m mapgen.stage_v7 send "$cache" "$session" --prefix s --incoming incoming
```

## Record playtest preferences

Play two charts for the same recording. Put the preferred pack first. Each pair must contain identical audio. To vote on the entire mapset, omit the difficulty and time range. Repeating a comparison replaces the earlier vote.

```bash
python -m mapgen.preferences_v7 "$votes" preferred.qp other.qp \
  --weights "$weights" --difficulty 12 --start-ms 32000 --end-ms 48000
```

GRPO and packaging both use this file. The published checkpoint contains aggregate preferences from two comparisons. You’ll need to collect new votes to train another model.

## Train the policy and scorers

We trained the policy on an RTX 5090. The supervised stage reserved up to 21.69 GB of GPU memory. Start with a complete cache. To resume, use `--resume` in the same output directory with the original budget and accumulation settings. Omit `--init` and `--listener` when resuming.

```bash
runs="$run/runs"
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m mapgen.train_v7 "$cache" "$runs/charts" --size xl --phase charts --epochs 1 --lr .000105 --budget 11500 --accumulate 2
python -m mapgen.train_listener "$cache" "$runs/listener" --budget 7200 --epochs 6 --workers 10
python -m mapgen.train_v7 "$cache" "$runs/audio" --size xl --phase audio --epochs 7 --lr .00006 --init "$runs/charts/best.pt" \
  --listener "$runs/listener/best.pt" --budget 11500 --accumulate 4 --workers 6 --warmup 600 --val-limit 0 --save-every 1600 --vram-fraction .725
python -m mapgen.critic_v7 "$cache" "$runs/critic" --epochs 3 --budget 42000 --workers 4 --val-limit 1024
grpo=("$cache" "$runs/audio/best.pt" "$runs/critic/best.pt" "$votes" "$runs/grpo"
      --group 16 --updates 2 --microbatch 8 --max-events 12288 --replay-budget 12288 --lr .00000055 --kl .15 --target-kl .012)
python -m mapgen.grpo_v7 "${grpo[@]}" --steps 2000 --evaluate-every 200 --vram-fraction .725
python -m mapgen.layers_v7 "$cache" "$run/layers/data" --workers 10
python -m mapgen.train_layers_v7 "$run/layers/data" "$run/layers/run" --epochs 16 --batch 256
python -m mapgen.train_accents_v7 prepare "$cache" "$run/layers2/frames"
python -m mapgen.train_accents_v7 train "$run/layers2/frames" "$run/layers2/clock" --epochs 12
python -m mapgen.train_accents_v7 prepare "$cache" "$run/layers2/aligned" --align
python -m mapgen.train_accents_v7 train "$run/layers2/aligned" "$run/layers2/refined" --epochs 6 --init "$run/layers2/clock/best.pt"
```

The [audio encoder](../mapgen/listener.py) learned to predict note starts, releases, chords and phrase density from human charts. We trained it for six passes before fine-tuning it with the chart policy. The policy trained for 43,753 updates over seven balanced passes. We selected pass six using validation loss and the score on 24 development songs.

The decoder places presses and releases on a grid of 48 ticks per beat with small timing adjustments. During group relative policy optimization (GRPO), we sampled 16 complete charts for each request and scored their timing, patterns and playability. Each group supplied two updates to the decoder. We chose the checkpoint at step 1,400 of 2,000.

The [instrument planner](../mapgen/train_layers_v7.py) predicts presses, holds, releases and jumps at sixteenth notes. The [acoustic scorer](../mapgen/accents_v7.py) makes predictions every 10 ms without a tempo grid. It helps rank passages where the bass, vocals or accompaniment stand out over quiet drums. The [critic](../mapgen/critic_v7.py) learns to recognize eight types of deliberately introduced chart defects.

## Package and evaluate

```bash
python -m mapgen.release_v7 "$runs/grpo/best.pt" "$runs/critic/best.pt" "$run/layers/run/best.pt" "$run/layers2/refined/best.pt" "$votes" "$run/mapgen.pt"
python -m mapgen.evaluate_v7 "$cache" "$run/mapgen.pt" "$cache/test.json" "$run/metrics/test-result.json" --split test
python -m mapgen.evaluate_release "$cache" "$run/mapgen.pt" "$cache/test.json" "$run/metrics/playable.json" --split test
```

The first evaluation samples a single chart for each request. The second runs the full search for targets from 9 to 16. The published [benchmark](evaluation.md) includes an additional disjoint set of 96 songs. Source archives can change, so a new split may contain different songs.
