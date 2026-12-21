"""Command line: run the whole pipeline or one step.

    arsynth run                          # every step, in order
    arsynth run --from filter            # resume from a step (earlier outputs are reused)
    arsynth run --to chunk               # stop after a step (e.g. to inspect chunks first)
    arsynth generate --set generation.max_chunks=5
    arsynth review                       # sample for human review -> review_sample.csv
    arsynth review --score FILE.csv      # pass rates of the filled-in sample (+ quality.md)
    python -m arsynth.<step>             # same as "arsynth <step>"
"""
import argparse
import importlib
import json
import logging
import sys
import time
from pathlib import Path

import yaml

from arsynth.config import load_config

# Step name -> module that defines run(cfg). The order is the pipeline order.
STEPS = {
    "dialect": "arsynth.dialect",  # does nothing unless dialect_filter.enabled is true
    "extract": "arsynth.extract",
    "clean": "arsynth.clean",
    "chunk": "arsynth.chunk",
    "generate": "arsynth.generate",
    "filter": "arsynth.filters",
    "negatives": "arsynth.negatives",
    "export": "arsynth.export",
    "stats": "arsynth.stats",
}

log = logging.getLogger("arsynth")


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/default.yaml", help="YAML settings file")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="override a setting, e.g. --set generation.model=gpt-4o (repeatable)",
    )


def run_steps(names: list[str], cfg: dict) -> None:
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save the exact settings of this run next to its outputs, for reproducibility.
    with open(out_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    for name in names:
        log.info("=== %s ===", name)
        start = time.time()
        importlib.import_module(STEPS[name]).run(cfg)
        log.info("=== %s done in %.1fs ===", name, time.time() - start)


# Libraries that log every HTTP request or model file check at INFO level.
NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "huggingface_hub", "sentence_transformers", "transformers")


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def run_single(name: str) -> None:
    """Entry point of "python -m arsynth.<step>"."""
    parser = argparse.ArgumentParser(prog=f"python -m {STEPS[name]}", description=f"Run the {name} step.")
    add_config_arguments(parser)
    args = parser.parse_args()
    setup_logging()
    run_steps([name], load_config(args.config, args.set))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="arsynth", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="run the pipeline (all steps by default)")
    add_config_arguments(run_parser)
    run_parser.add_argument("--from", dest="start", choices=STEPS, default=next(iter(STEPS)))
    run_parser.add_argument("--to", dest="end", choices=STEPS, default=list(STEPS)[-1])
    for name in STEPS:
        add_config_arguments(commands.add_parser(name, help=f"run only the {name} step"))
    review_parser = commands.add_parser("review", help="write a sample for human review, or score one")
    add_config_arguments(review_parser)
    review_parser.add_argument("--score", metavar="FILE.csv", help="score a filled-in review sheet")

    args = parser.parse_args(argv)
    setup_logging()
    if args.command == "review" and args.score:
        from arsynth.review import score_markdown, score_sheet

        result = score_sheet(Path(args.score))
        print(json.dumps(result, indent=2))
        sheet = Path(args.score)
        # review_sample.csv -> quality.md; any other sheet gets its own report, e.g. human_review_eval_quality.md
        report = sheet.with_name("quality.md" if sheet.stem == "review_sample" else f"{sheet.stem}_quality.md")
        report.write_text(score_markdown(result), encoding="utf-8")
        print(f"Wrote {report}")
        return
    cfg = load_config(args.config, args.set)
    if args.command == "review":
        from arsynth.review import run as run_review

        run_review(cfg)
        return
    names = list(STEPS)
    if args.command == "run":
        first, last = names.index(args.start), names.index(args.end)
        if first > last:
            parser.error("--from must come before --to")
        names = names[first : last + 1]
    else:
        names = [args.command]
    try:
        run_steps(names, cfg)
    except FileNotFoundError as error:
        # Usually an earlier step has not been run yet.
        sys.exit(f"Missing file: {error.filename}\nRun the earlier steps first, e.g. arsynth run --to {names[0]}")
