import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from transformers import AutoConfig

from fy_asr import codeswitch
from fy_asr.asr import Transcriber
from fy_asr.audio import load_audio
from fy_asr.corpora import Utterance, prepare, read_manifest
from fy_asr.evaluate import score, score_by_source
from fy_asr.evaluate import transcribe as transcribe_item
from fy_asr.subtitles import build_cues, to_srt
from fy_asr.train import TrainConfig, train
from fy_asr.whisper import LANGUAGE, WhisperTranscriber

MPS_MEMORY_FRACTION = 0.75
DEFAULT_MODEL = "nielsjaspers/whisper-large-v3-turbo-fy"


def _transcriber(
    model_id: str, beams: int, language: str
) -> Transcriber | WhisperTranscriber:
    if AutoConfig.from_pretrained(model_id).model_type == "whisper":
        return WhisperTranscriber(
            model_id, beams, None if language == "auto" else language
        )
    return Transcriber(model_id)


def _first_per_source(
    utterances: list[Utterance], limit: int | None
) -> list[Utterance]:
    if limit is None:
        return utterances
    sources = dict.fromkeys(u.source for u in utterances)
    return [
        u
        for source in sources
        for u in islice((u for u in utterances if u.source == source), limit)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(prog="fy-asr")
    commands = parser.add_subparsers(dest="command", required=True)

    transcribe = commands.add_parser(
        "transcribe", help="write SRT subtitles for an audio or video file"
    )
    transcribe.add_argument("input", type=Path)
    transcribe.add_argument("-o", "--output", type=Path)

    prepare_cmd = commands.add_parser(
        "prepare", help="download the corpora and write train/dev/test manifests"
    )
    prepare_cmd.add_argument("--data-dir", type=Path, default=Path("data"))

    eval_cmd = commands.add_parser("eval", help="WER/CER on a JSONL manifest")
    eval_cmd.add_argument("manifest", type=Path)
    eval_cmd.add_argument("-n", "--limit", type=int, help="max items per source")
    eval_cmd.add_argument(
        "--long-form", action="store_true", help="items are full recordings"
    )
    eval_cmd.add_argument(
        "--save", type=Path, help="write each transcript to this JSONL file"
    )

    switch_cmd = commands.add_parser(
        "codeswitch", help="error rates on Dutch and Frisian words"
    )
    switch_cmd.add_argument("--data-dir", type=Path, default=Path("data"))
    switch_actions = switch_cmd.add_subparsers(dest="action", required=True)
    check_cmd = switch_actions.add_parser(
        "check", help="test the word-list tagger on the UD Frisian-Dutch FAME treebank"
    )
    check_cmd.add_argument(
        "--manifest",
        type=Path,
        action="append",
        default=[],
        help="also list the words it tags Dutch here (repeatable)",
    )
    check_cmd.add_argument(
        "--exceptions-csv",
        type=Path,
        help="write the hand-made word decisions and top Dutch-tagged words here",
    )
    check_cmd.add_argument("--top", type=int, default=50)
    report_cmd = switch_actions.add_parser(
        "report", help="score transcripts written by eval --save"
    )
    report_cmd.add_argument("manifest", type=Path)
    report_cmd.add_argument("predictions", type=Path, nargs="+")
    report_cmd.add_argument(
        "--sentences",
        action="store_true",
        help="treat each reference sentence as an utterance (for long-form items)",
    )
    sample_cmd = switch_actions.add_parser(
        "sample", help="write a random sample of code-switch errors to label by hand"
    )
    sample_cmd.add_argument("manifest", type=Path)
    sample_cmd.add_argument("predictions", type=Path)
    sample_cmd.add_argument("--out", type=Path, required=True)
    sample_cmd.add_argument("-n", type=int, default=100)
    sample_cmd.add_argument("--seed", type=int, default=0)
    for command in (check_cmd, report_cmd, sample_cmd):
        command.add_argument("--source", action="append", help="keep only this source")
    for command in (report_cmd, sample_cmd):
        command.add_argument(
            "--drop-speaker", action="append", default=[], help="leave out this speaker"
        )
    report_cmd.add_argument(
        "--train",
        type=Path,
        default=Path("data/prepared/train.jsonl"),
        help="manifest for word frequencies",
    )
    report_cmd.add_argument("--examples", type=int, default=4)
    report_cmd.add_argument(
        "--pairs-csv",
        type=Path,
        help="write the candidate pairs for lenient scoring here, for review",
    )
    report_cmd.add_argument(
        "--verdicts",
        type=Path,
        help="CSV of reviewed pairs (reference_word, output_word, verdict, kind)",
    )

    for command in (transcribe, eval_cmd):
        command.add_argument(
            "--model",
            default=DEFAULT_MODEL,
            help="Whisper or wav2vec2 CTC checkpoint (default: %(default)s)",
        )
        command.add_argument(
            "--beams", type=int, default=1, help="beam size for Whisper decoding"
        )
        command.add_argument(
            "--language",
            default=LANGUAGE,
            help="Whisper language token, or 'auto' to detect it (default: %(default)s)",
        )

    train_cmd = commands.add_parser(
        "train", help="LoRA fine-tune Whisper on a train manifest"
    )
    train_cmd.add_argument(
        "--train",
        type=Path,
        action="append",
        help="train manifest, repeatable (default data/prepared/train.jsonl)",
    )
    train_cmd.add_argument("--dev", type=Path, default=Path("data/prepared/dev.jsonl"))
    train_cmd.add_argument("--out", type=Path, required=True)
    train_cmd.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    train_cmd.add_argument("--lr", type=float, default=TrainConfig.lr)
    train_cmd.add_argument(
        "--base", default=TrainConfig.base, help="Whisper checkpoint"
    )
    train_cmd.add_argument(
        "--init",
        type=Path,
        help="LoRA adapter (with --full: a full Whisper model) to continue from",
    )
    train_cmd.add_argument(
        "--full", action="store_true", help="train all weights instead of LoRA"
    )
    train_cmd.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run from its last checkpoint in --out",
    )
    train_cmd.add_argument(
        "--warmup", type=int, default=TrainConfig.warmup_steps, help="warmup steps"
    )
    train_cmd.add_argument(
        "--fris-repeat",
        type=int,
        default=dict(TrainConfig.repeat)["fris"],
        help="times FRIS is packed per epoch",
    )

    args = parser.parse_args()
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(MPS_MEMORY_FRACTION)

    if args.command == "prepare":
        for name, count in prepare(args.data_dir).items():
            print(f"{name}: {count}")
        return

    if args.command == "codeswitch":
        tagger = codeswitch.Tagger.load(args.data_dir / "raw" / "wordlists")
        sources = set(args.source) if args.source else None
        if args.action == "check":
            fame = codeswitch.download(args.data_dir / "raw" / "wordlists")
            lines = codeswitch.tagger_check(tagger, fame["fame-ud-test.conllu"])
            manifests = {
                str(path): [
                    u
                    for u in read_manifest(path)
                    if sources is None or u.source in sources
                ]
                for path in args.manifest
            }
            for name, utterances in manifests.items():
                lines.append(
                    f"most frequent words tagged nl in {name}: "
                    + codeswitch.most_frequent(utterances, tagger, "nl", args.top)
                )
            if args.exceptions_csv:
                n = codeswitch.write_exceptions(
                    args.exceptions_csv, manifests, tagger, args.top
                )
                lines.append(f"wrote {n} words to {args.exceptions_csv}")
            print("\n".join(lines))
            return
        if args.action == "sample":
            utterances, hypotheses = codeswitch.load_predictions(
                args.manifest, args.predictions, sources, set(args.drop_speaker)
            )
            toks = codeswitch.tokens(utterances, hypotheses, tagger)
            n = codeswitch.sample_switch_errors(
                utterances,
                hypotheses,
                toks,
                tagger,
                codeswitch.Glosses.load(args.data_dir / "raw" / "wordlists"),
                args.out,
                args.n,
                args.seed,
            )
            print(f"wrote {n} errors to {args.out}")
            return
        counts = codeswitch.training_counts(args.train)
        glosses = codeswitch.Glosses.load(args.data_dir / "raw" / "wordlists")
        print("\n".join(f"Wiktionary {v}" for v in glosses.versions))
        if (
            args.pairs_csv
            and args.verdicts
            and args.pairs_csv.resolve() == args.verdicts.resolve()
        ):
            raise SystemExit("--pairs-csv would overwrite the --verdicts file")
        verdicts = codeswitch.read_verdicts(args.verdicts) if args.verdicts else None
        first: set[str] | None = None
        runs = {}
        for predictions in args.predictions:
            utterances, hypotheses = codeswitch.load_predictions(
                args.manifest, predictions, sources, set(args.drop_speaker)
            )
            audio = {u.audio for u in utterances}
            first = audio if first is None else first
            if audio != first:
                print(f"warning: {predictions} covers other items than the first file")
            toks = codeswitch.tokens(utterances, hypotheses, tagger, args.sentences)
            runs[predictions.stem] = (utterances, toks)
            lines = codeswitch.report(
                f"{predictions.stem} ({len(utterances)} items)",
                toks,
                tagger,
                glosses,
                counts,
                args.examples,
                verdicts,
            )
            if any(t.bracket for t in toks) and predictions == args.predictions[0]:
                lines = codeswitch.bracket_agreement(toks) + lines
            print("\n".join(lines), flush=True)
        if args.pairs_csv:
            n = codeswitch.write_pairs(
                args.pairs_csv,
                runs,
                codeswitch.Equivalence(tagger, glosses, verdicts),
            )
            print(f"wrote {n} word pairs to {args.pairs_csv}")
        return

    if args.command == "train":
        model = train(
            TrainConfig(
                tuple(args.train or [Path("data/prepared/train.jsonl")]),
                args.dev,
                args.out,
                base=args.base,
                epochs=args.epochs,
                repeat=(("fris", args.fris_repeat),),
                lr=args.lr,
                warmup_steps=args.warmup,
                init=args.init,
                resume=args.resume,
                full=args.full,
            )
        )
        print(f"wrote {model}")
        return

    transcriber = _transcriber(args.model, args.beams, args.language)

    if args.command == "transcribe":
        words = transcriber.long_form(load_audio(args.input))
        output = args.output or args.input.with_suffix(".srt")
        output.write_text(to_srt(build_cues(words)), encoding="utf-8")
        print(f"wrote {output}")
        return

    utterances = _first_per_source(read_manifest(args.manifest), args.limit)
    hypotheses: list[str] = []
    saved = args.save.open("w", encoding="utf-8") if args.save else None
    for utterance in utterances:
        hypotheses.append(transcribe_item(transcriber, utterance, args.long_form))
        if saved:
            row = {"audio": str(Path(utterance.audio).resolve()), "hyp": hypotheses[-1]}
            saved.write(json.dumps(row, ensure_ascii=False) + "\n")
            saved.flush()
        if args.long_form:
            print(
                f"{Path(utterance.audio).name}: {score([utterance.text], hypotheses[-1:])}"
            )
    if saved:
        saved.close()
    for source, result in score_by_source(utterances, hypotheses).items():
        print(f"{source:>5}: {result}")
