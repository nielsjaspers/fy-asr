# Does adding Dutch speech help Frisian subtitles?

Eight hours of Dutch parliamentary speech made Whisper much better at transcribing parliamentary speech. We saw little change in Frisian subtitles and no clear improvement on Dutch words in Frisian interviews after a full fine-tune.

These are exploratory follow-ups. We had already seen the original test results. The [published model](https://huggingface.co/nielsjaspers/whisper-large-v3-turbo-fy) is unchanged.

## Full fine-tune

Both models started from Whisper large-v3-turbo and trained for two epochs on Common Voice 22 Frisian and FRIS, with FRIS repeated twice per epoch. The new run added eight hours from the Dutch training split of [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli). This changed the order of the examples and increased the number of optimizer steps from 3,285 to 3,581. We ran this recipe once.

Word error rate in percent, lower is better. Both models used the Dutch language token and the same decoding settings. Decoding was greedy unless specified.

| Test | Published | With Dutch |
|---|---:|---:|
| Common Voice 22 Frisian | 9.92 | 9.80 |
| FRIS short clips | 20.52 | 20.17 |
| FRIS full recordings | 19.28 | 19.37 |
| FRIS full recordings, beam size 5 | 18.92 | 18.92 |
| Boarnsterhim Corpus 2.0, Frisian interviews | 34.51 | 34.84 |
| VoxPopuli, Dutch parliamentary speech | 75.11 | 14.12 |
| Boarnsterhim Corpus 2.0, Dutch interviews | 75.03 | 70.65 |

On 24 full recordings, beam search produced just three fewer errors across 48,872 words. Greedy decoding produced a long repetition in one new subtitle. A single clip where the published model generated too many words accounts for the apparent gain on short FRIS clips.

VoxPopuli uses a filtered test subset with 39 speakers excluded from training. Transfer to the seven Dutch interview speakers was uncertain. The paired 95% interval for the change in interview WER was −7.84 to +0.40 percentage points.

## Dutch words inside Frisian interviews

We counted substitutions and deletions on 265 words marked by transcribers after filtering fillers and likely overlapping speech. One of nine speakers supplied 118 of those words. The new model fixed 14 errors and introduced eight, taking the total from 199 to 193. Five of the six net fixes came from one speaker.

We also compared marked words with unmarked words of similar length and training frequency. Unmarked words can include Dutch. With exact matching, the excess error rate on marked words fell from 13.11 to 10.91 percentage points. The paired 95% interval for the change was −5.07 to +4.74 points. Resampling speakers measures uncertainty across speakers for these fitted models and fixed labels. It does not account for training variation.

The scoring rule matters. When we accepted substitutions whose English Wiktionary definitions overlap in both groups, the gaps were 4.14 and 1.13 points. Shared definitions alone cannot establish that the speaker meant the same thing in context.

## Smaller LoRA experiments

Each run continued the same Frisian adapter for 745 steps with 32 hours of shared Frisian speech and eight hours from one additional source.

- **A and B** compared more Frisian read speech with Dutch parliamentary speech. Marked errors fell from 207 to 195 with seed 17 and from 209 to 194 with seed 73. The average reduction was 5.09 percentage points. On the 78 marked occurrences whose words appeared in neither extra set, one run made one more error and the other made one fewer.
- **C and D** compared Frisian and Dutch interviews matched by speaker and recording period. Marked errors fell from 194 to 130. Dutch interview WER improved from 68.94% to 35.63%, but Frisian interview WER rose from 28.83% to 55.92%. A model that writes more Dutch can score better on the marked words while making the rest of the transcript worse.

## Reproduce the comparison

Run these commands from the repository root in Bash on Apple silicon. Use a fresh checkout for a new experiment. The scripts cache checkpoints and predictions. Prepare the [Boarnsterhim Corpus 2.0](../../README.md#boarnsterhim-optional-restricted) archive first. The shared preparation and evaluation steps require licensed access. Only C and D train on that corpus. Keep those models, interview data, predictions and review files private.

```bash
set -e
uv sync
uv run fy-asr prepare
uv run hf download openai/whisper-large-v3-turbo --revision "$(cat experiments/dutch/base_revision)"
uv run hf download facebook/voxpopuli --repo-type dataset \
  --revision 42f01879c780b4a2e90ec0b4f616c2ece526e4f1 \
  --include 'nl/train-*.parquet' --include 'nl/test-*.parquet' --local-dir data/raw/voxpopuli
mkdir -p data/point2
ln -s ../raw/voxpopuli/nl data/point2/vox
exp=experiments/dutch
uv run python "$exp/prepare.py"
uv run python "$exp/vox.py"
uv run python "$exp/pack_data.py"
uv run python "$exp/audit_lora.py"
```

For the full comparison, use the same shell and run the following. If training or evaluation exits with status 75, recharge and repeat that command.

```bash
uv run hf download nielsjaspers/whisper-large-v3-turbo-fy \
  --revision 2641470d86014ac6a145afa1fbe91c1c899f76b7 --local-dir data/full-dutch/baseline
uv run python "$exp/audit_full.py"
uv run python "$exp/fit_full.py"
uv run python "$exp/measure.py"
uv run python "$exp/analyze.py"
uv run python "$exp/cues.py"
```

For LoRA, first train the original adapter if needed. Run each continuation separately. The last three commands print aggregate results, checks for excess output and sensitivity to scoring choices.

```bash
uv run fy-asr train --out models/open-lora
for run in A17 B17 C17 D17 A73 B73; do
  uv run python "$exp/fit_lora.py" "${run%??}" "${run#?}"
done
runs=(orig A17 B17 C17 D17 A73 B73)
for run in "${runs[@]}" base; do
  uv run python "$exp/decode.py" "$run"
done
uv run python "$exp/report.py" "${runs[@]}" base
uv run python "$exp/overrun.py" "${runs[@]}" base
uv run python "$exp/sensitivity.py" "${runs[@]}"
```
