# fy-asr

Speech recognition for West Frisian (Frysk), tuned for long recordings of spontaneous speech. The main result is [`whisper-large-v3-turbo-fy`](https://huggingface.co/nielsjaspers/whisper-large-v3-turbo-fy), a fine-tune of [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) on read and conversational Frisian. The repo contains the code to prepare the data, train and evaluate the model, and transcribe audio or video files to text or SRT subtitles. Everything runs locally on Apple Silicon.

| Model | Training data | Method | Can be published |
|---|---|---|---|
| `open-full` ([`whisper-large-v3-turbo-fy`](https://huggingface.co/nielsjaspers/whisper-large-v3-turbo-fy)) | Common Voice 22 + FRIS | all weights | yes; the recommended model |
| `open-lora` | Common Voice 22 + FRIS | LoRA adapters | yes |
| `private-lora` | `open-lora`, continued with Boarnsterhim | LoRA adapters | no (see [Boarnsterhim](#boarnsterhim-optional-restricted)) |

On 4.6 hours of held-out doctor-patient conversations, `open-full` reaches 19.3% WER (18.9% with beam search), against 58 to 62% for four public models with Frisian support ([results](#results)).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and ffmpeg (`brew install ffmpeg`).

```sh
uv sync
uv run fy-asr transcribe recording.mp4 --beams 5
```

This writes `recording.srt` next to the input (`-o` sets another path). The default model is [`nielsjaspers/whisper-large-v3-turbo-fy`](https://huggingface.co/nielsjaspers/whisper-large-v3-turbo-fy), which is downloaded from Hugging Face on first use (1.6 GB). `--model` takes a model you trained yourself (such as `models/whisper-large-v3-turbo-fy/model`, see [Training](#training)) or any other Whisper or wav2vec2 CTC checkpoint. `--beams 5` lowers WER from 19.3% to 18.9% on the FRIS long-form test and is about 3 times slower.

## How it works

1. ffmpeg decodes the input to 16 kHz mono.
2. Silero VAD finds speech. Neighboring segments are merged into chunks of up to 30 s when the pause between them is under 10 s, which matches the 30 s windows the model is trained on.
3. Whisper transcribes each chunk. Output is cased and punctuated. Word times come from Whisper's cross-attention, and a word after a pause starts at the next speech onset the VAD found.
4. Words become subtitle cues of at most two lines of 42 characters and 6 s. Cues end at a sentence end where possible, then at a pause or comma. Fillers such as "uh" are left out of the subtitles.

## Data

```sh
uv run fy-asr prepare
```

This downloads two corpora at pinned revisions (about 8 GB) into `data/raw/` and writes JSONL manifests to `data/prepared/`. Text keeps its casing and punctuation; evaluation lowercases it and removes punctuation.

- [`LokaalHub/frisian-asr-cv22`](https://huggingface.co/datasets/LokaalHub/frisian-asr-cv22): Common Voice 22 Frisian, read sentences. Train, dev and test share no speakers or sentences.
- [`Juvoly/Frisian-dialogue`](https://huggingface.co/datasets/Juvoly/Frisian-dialogue) (FRIS): spontaneous doctor-patient conversations. The upstream splits share every speaker, so `prepare` regroups recordings by shared caregiver or patient and assigns whole groups to test (3.9 h) and dev (2.0 h). Their speakers never appear in train. The coordinator who announces each recording and unknown speakers can't be checked, so their clips are left out of the short dev and test sets.

| Manifest | Contents |
|---|---|
| `train.jsonl`, `dev.jsonl`, `test.jsonl` | short utterances from both corpora |
| `longform_dev.jsonl`, `longform_test.jsonl` | complete held-out FRIS recordings with their Frisian transcripts |

### Boarnsterhim (optional, restricted)

> **This corpus is optional and is not needed for the published model.** Its license allows personal, non-commercial use only. A model trained on it must not be published or shared without written permission from the Instituut voor de Nederlandse Taal (INT), license articles 4.2 and 8. `open-lora` and `open-full` contain no Boarnsterhim data.

The [Boarnsterhim Corpus 2.0](https://taalmaterialen.ivdnt.org/download/boarnsterhim-corpus-2_0/) (Fryske Akademy, distributed by the INT) holds Frisian and Dutch speech of bilingual speakers at home, recorded in 1982-1984 and again 35 years later. After accepting its license, put `BoarnsterhimCorpus_2.0.zip` in `data/raw/boarnsterhim/` and run `prepare` again. It adds `train_bhc.jsonl` (49.9 h of Frisian, 103 speakers) and `test_bhc.jsonl` (3.1 h of spontaneous speech from 9 other speakers). `train.jsonl` never contains Boarnsterhim data.

Results on the Boarnsterhim test set are reported with the full name of the corpus (see [Credits and license](#credits-and-license)), as article 4.3 of its license requires. The test set is never used to choose or tune an open model.

## Training

```sh
uv run fy-asr train --full --lr 1e-5 --out models/whisper-large-v3-turbo-fy   # open-full
uv run fy-asr train --out models/open-lora                                     # open-lora
uv run fy-asr train --train data/prepared/train.jsonl --train data/prepared/train_bhc.jsonl \
  --init models/open-lora/adapter --epochs 1 --lr 2e-4 --fris-repeat 1 --out models/private-lora-1
uv run fy-asr train --train data/prepared/train.jsonl --train data/prepared/train_bhc.jsonl \
  --init models/private-lora-1/adapter --epochs 1 --lr 1e-4 --warmup 50 --out models/private-lora
```

The trained model is written to `<out>/model`. A checkpoint is written every 250 steps, and a stopped run continues with the same command plus `--resume`.

- Utterances are packed into windows of up to 30 s, because Whisper pads every input to that length. FRIS and Boarnsterhim utterances stay in recording order with their real pauses, so a window holds a stretch of real conversation. FRIS is packed twice per epoch by default (`--fris-repeat`).
- Whisper has no Frisian language token, so training and decoding use the Dutch one (`nl`).
- Boarnsterhim transcripts have no punctuation. Their windows get an unscored style prompt ("sûnder ynterpunksje") in Whisper's previous-text slot, so normal decoding stays punctuated.
- Batch size 1 with 8 accumulation steps, bf16 autocast, linear warmup and decay, 2 epochs by default. The checkpoint with the lowest dev loss is kept. LoRA uses rank 32 on all attention and feed-forward layers; `--full` trains all 809M weights in fp32 with gradient checkpointing.
- Measured on an M5 Pro with 48 GB: `open-lora` uses about 16 GB and takes about 7.5 h, `open-full` about 19 GB and 9 h. Each process is capped at 75% of the memory Metal recommends, so a run that does not fit stops with an out-of-memory error instead of swapping. Run one training job at a time.

## Evaluation

```sh
uv run fy-asr eval data/prepared/test.jsonl
uv run fy-asr eval data/prepared/longform_test.jsonl --long-form --beams 5
uv run fy-asr eval data/prepared/test.jsonl --model bartelds/whisper-large-v3-turbo-fy-cv22 --language auto
```

`--long-form` runs the full transcription pipeline on each recording. `-n` limits the number of items per source. `--language auto` lets Whisper detect the language instead of forcing `nl`. `--save` writes each transcript to a JSONL file.

### Dutch words in Frisian speech

```sh
uv run fy-asr eval data/prepared/test.jsonl --save fris.jsonl
uv run fy-asr codeswitch report data/prepared/test.jsonl fris.jsonl --source fris
uv run fy-asr codeswitch check --manifest data/prepared/test.jsonl --source fris
```

`codeswitch report` splits the errors in a saved file by language. A word counts as Dutch-origin when it is in the OpenTaal Dutch word list and not in the Frisian word list of the Fryske Akademy, apart from a short hand-checked list of exceptions. For each group it gives the share of reference words that are substituted or deleted, with a 95% interval from resampling whole recordings. It compares Dutch and Frisian words before and after matching them on length and frequency in the training data, and sorts the errors by what the model wrote instead: nothing, a word from the Frisian list, the Dutch list, both or neither. For Dutch-list and code-switch words it also counts likely Frisian equivalents (such as `toen` > `doe`): substitutions where the English glosses of the two words in Wiktionary overlap. This check is approximate, and it covers only words that Wiktionary has. It does this for all utterances and again for only the utterances that contain both groups; `--sentences` treats each reference sentence of a long-form item as an utterance. On Boarnsterhim it also scores the Dutch forms (Dutchisms) that the transcribers marked with square brackets, per speaker as well; `prepare` keeps these as word indices in the `bracketed` field of the manifest, and `--drop-speaker` leaves a speaker out. `codeswitch sample` writes a random sample of code-switch errors with these labels to a CSV file, for checking by hand. `codeswitch check` tests the tagger on the gold language labels of the UD Frisian-Dutch FAME treebank, and `--exceptions-csv` writes the hand-made word decisions and the most frequent Dutch-tagged words for review. The word lists, the treebank and the Wiktionary extracts (about 260 MB) are downloaded to `data/raw/wordlists/` on first use.

To review substitutions, add `--pairs-csv data/pairs.csv` to `codeswitch report`. Save a separate copy with one row per ordered word pair and set `verdict` to `equivalent`, `not equivalent` or `unsure`. For equivalent pairs, set `kind` to `other language`, `spelling variant` or `other inflection`. Run the report again with `--verdicts data/reviewed.csv`. A verdict applies to every occurrence of the pair. Keep files with interview excerpts private.

## Results

Word error rate / character error rate in percent, on held-out test sets with unseen speakers, after lowercasing and removing punctuation. Greedy decoding. All choices for the open models were made on the dev sets. Retraining `open-lora` and `private-lora` with the same recipe changed their WER by up to 0.7 and 1.1 points, so bold marks the lowest WER on each test set and every model within 1.1 points of it.

| Test set | Whisper large-v3-turbo | wav2vec2 baseline | Amooie et al. | Bartelds | Meta Omnilingual | `open-lora` | [`whisper-large-v3-turbo-fy`](https://huggingface.co/nielsjaspers/whisper-large-v3-turbo-fy) (`open-full`) | `private-lora` |
|---|---|---|---|---|---|---|---|---|
| Common Voice 17, 3,171 clips (read) | 82.0 / 35.1 | 14.8 / 4.0 | 13.4 / 3.6 | n/a | 14.2 / 4.0 | **10.3** / 3.1 | **10.0** / 3.0 | **9.4** / 2.7 |
| Common Voice 22, 3,173 clips (read) | 81.6 / 34.8 | 14.7 / 4.0 | 13.3 / 3.6 | n/a | 14.1 / 4.0 | **10.3** / 3.1 | **9.9** / 2.9 | **9.4** / 2.8 |
| FRIS, 1,770 clips (conversation) | 77.0 / 42.6 | 59.8 / 31.0 | 57.8 / 29.9 | 66.1 / 43.9 | 54.1 / 28.7 | **20.5** / 12.3 | **20.5** / 12.6 | **19.5** / 11.7 |
| FRIS long-form, 24 recordings, 4.6 h | 74.2 / 40.4 | 59.3 / 30.1 | 62.4 / 31.8 | 58.2 / 37.4 | 57.8 / 35.9 | **20.0** / 11.6 | **19.3** / 11.2 | **19.1** / 11.2 |
| Boarnsterhim, 9 speakers, 3.1 h (home interviews) | 83.0 / 48.2 | 58.7 / 29.0 | 64.9 / 33.4 | 74.2 / 50.4 | 55.3 / 28.5 | 33.9 / 18.6 | 34.5 / 19.6 | **22.7** / 12.5 |

With beam search (`--beams 5`), `open-full` reaches 18.9% WER on FRIS long-form.

The best publishable model is `whisper-large-v3-turbo-fy` (`open-full`). The three models in this repo are about level on Common Voice and FRIS. `private-lora` is clearly better only on Boarnsterhim, the corpus it is trained on, and it cannot be published (see [Boarnsterhim](#boarnsterhim-optional-restricted)).

- **Whisper large-v3-turbo:** [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) without fine-tuning, the base model of the Whisper models here. Whisper has no Frisian token, so it is decoded with the Dutch token (`nl`) that the fine-tuned models also use; with `--language auto` it scores the same or worse on every test set (on long-form it detects Dutch in every window).

- **wav2vec2 baseline:** [`greenw0lf/wav2vec2-large-xls-r-1b-frisian`](https://huggingface.co/greenw0lf/wav2vec2-large-xls-r-1b-frisian), XLS-R 1B fine-tuned on Common Voice Frisian.
- **Amooie et al.:** [`Reihaneh/wav2vec2_fy_nl_best_frisian_1`](https://huggingface.co/Reihaneh/wav2vec2_fy_nl_best_frisian_1), XLS-R 1B fine-tuned on Frisian and Dutch ([Amooie et al., 2025](https://arxiv.org/abs/2502.04883), which reports 13.1% on Common Voice 17). The model starts every transcript with a `[FY-NL]` language-ID tag, a label from its training setup rather than spoken words; the transcriber removes it. With the tag removed, its Common Voice 17 result matches the 13.1% the paper reports.
- **Bartelds:** [`bartelds/whisper-large-v3-turbo-fy-cv22`](https://huggingface.co/bartelds/whisper-large-v3-turbo-fy-cv22), the same Whisper base fine-tuned on Common Voice 22, decoded with its own language detection (`--language auto`). Its training data includes every sentence of the Common Voice test sets, so it is not scored there.
- **Meta Omnilingual:** [`omniASR_LLM_7B_v2`](https://github.com/facebookresearch/omnilingual-asr), the largest supervised model of Meta's Omnilingual ASR (7.8B parameters), decoded in BF16 with the West Frisian language code (`fry_Latn`). Its dependencies conflict with this repo's, so it was run with Meta's own inference pipeline and scored with the same test sets and normalization. Long-form recordings were cut into the same 30 s VAD windows as the Whisper models. Its Common Voice CER (4.0%) matches the Frisian CER that Meta reports. On conversation it often writes Dutch forms, such as "heel" for "hiel", and "het" and "wel", which do not occur in the FRIS references.
- The Common Voice 17 test set comes from the [`fsicoli/common_voice_17_0`](https://huggingface.co/datasets/fsicoli/common_voice_17_0) mirror and is not part of `prepare`. It shares 98% of its clips with the Common Voice 22 test set. None of its clips or speakers are in the training data of the models in this repo or of Amooie et al.; apart from 8 everyday phrases such as "dat wit ik net", neither are its sentences.
- Public models with Frisian support but without Frisian conversation in their training data stay between 54 and 66% on conversation. The models in this repo, trained with FRIS conversations, reach about 20%. `open-lora` and `open-full` also do better on Boarnsterhim, a corpus of spontaneous speech they never saw (33.9 and 34.5% against 55.3 to 74.2%). Training all weights instead of LoRA adapters makes no difference beyond run-to-run variance; Boarnsterhim data helps most on speech like its own.

### Follow-up experiments with Dutch speech

Adding eight hours of Dutch parliamentary speech reduced Dutch parliamentary WER from 75.11% to 14.12%. Frisian long-form WER with beam search stayed at 18.92%. [The Dutch training experiments](experiments/dutch/README.md) cover the full comparison, six LoRA runs and how scoring translations changes the results.

## Development

```sh
uv run pytest
uv run ruff check && uv run ruff format --check
uv run pyright src tests
```

## Credits and license

The code is released under the [MIT license](LICENSE).

- Base model: [Whisper](https://github.com/openai/whisper) (`whisper-large-v3-turbo`), OpenAI, MIT license.
- [Common Voice](https://commonvoice.mozilla.org/) Frisian, Mozilla Foundation, CC0, via [`LokaalHub/frisian-asr-cv22`](https://huggingface.co/datasets/LokaalHub/frisian-asr-cv22). The Common Voice terms forbid re-hosting the dataset and trying to identify speakers.
- [Project FRIS Frisian dialogue corpus](https://huggingface.co/datasets/Juvoly/Frisian-dialogue), Juvoly, CC BY-SA 4.0. Because of this license, the published models (`open-full`, `open-lora`) are released under CC BY-SA 4.0.
- Boarnsterhim Corpus (Version 2.0) (2025) [Data set]. Available at the Dutch Language Institute: http://hdl.handle.net/10032/tm-a3-c6. Fryske Akademy. Used only for `private-lora` and the Boarnsterhim test set, under its non-commercial license.
- [Silero VAD](https://github.com/snakers4/silero-vad), MIT license.
- Word lists for `codeswitch`, downloaded on first use: the [OpenTaal Dutch word list](https://github.com/OpenTaal/opentaal-wordlist) (BSD-3-Clause or CC BY 3.0) and the Frisian word list of the [Fryske Akademy](https://fryske-akademy.nl), via [`PanderMusubi/frisian`](https://github.com/PanderMusubi/frisian) (GPL-3.0).
- Wiktionary (CC BY-SA 4.0), via the West Frisian and Dutch extracts of [kaikki.org](https://kaikki.org) (Ylonen, 2022), used for the approximate translation check in `codeswitch`. These extracts are updated weekly and are not pinned.
- [UD Frisian-Dutch FAME treebank](https://github.com/UniversalDependencies/UD_Frisian_Dutch-Fame), Braggaar and van der Goot (2021), with language labels from the FAME! corpus (Yilmaz et al., 2016), CC BY-SA 4.0. Used only to test the `codeswitch` tagger.
- Comparison models: [`greenw0lf/wav2vec2-large-xls-r-1b-frisian`](https://huggingface.co/greenw0lf/wav2vec2-large-xls-r-1b-frisian), [`Reihaneh/wav2vec2_fy_nl_best_frisian_1`](https://huggingface.co/Reihaneh/wav2vec2_fy_nl_best_frisian_1), [`bartelds/whisper-large-v3-turbo-fy-cv22`](https://huggingface.co/bartelds/whisper-large-v3-turbo-fy-cv22), [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) (`omniASR_LLM_7B_v2`).

**AI assistance:** this project was developed with support from AI coding assistants: Claude Code (Anthropic) and Codex (OpenAI). They were used for writing code and documentation, literature and data research, and code review. All experiments were run, and all results measured, locally on the hardware described above. All code, documentation and results went through human review before publication.
