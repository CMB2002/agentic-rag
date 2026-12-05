"""CLI: ``agrag ask`` (agent trace), ``agrag eval`` (ablations), ``agrag ui`` (web console)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import Settings, build_components
from .evaluation import PIPELINES, evaluate, format_report, load_questions, relative_gain
from .graph import AgenticRAG


def _quiet_model_logs() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def _settings(args: argparse.Namespace) -> Settings:
    overrides = {"embedder": args.embedder} if args.embedder else {}
    return Settings(**overrides)


def _ask(args: argparse.Namespace) -> int:
    retriever, reasoner = build_components(_settings(args))
    state = AgenticRAG(retriever, reasoner).ask(args.question)
    if args.trace:
        for step in state["trace"]:
            details = {k: v for k, v in step.items() if k not in {"node", "ms"}}
            summary = json.dumps(details, default=str)[:180]
            print(f"  [{step['node']:>9}] {step['ms']:>7.1f} ms  {summary}")
        print()
    print(state["answer"].text)
    return 0


def _eval(args: argparse.Namespace) -> int:
    settings = _settings(args)
    retriever, reasoner = build_components(settings)
    questions = load_questions(settings.eval_file)
    scores = evaluate(retriever, reasoner, questions, PIPELINES)
    report = format_report(scores, embedder=retriever.embedder.name, reasoner=reasoner.name)
    gains = "\n".join(
        f"- {metric}: {relative_gain(scores, metric, 'dense', 'agentic (full)'):+.0%} "
        "vs dense-only baseline"
        for metric in ("ndcg@5", "full_recall@5", "answer_acc")
    )
    output = f"{report}\n\n**Full agentic pipeline vs dense-only RAG**\n\n{gains}\n"
    print(output)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(output)
        print(f"Saved to {args.out}", file=sys.stderr)
    return 0


def _ui(args: argparse.Namespace) -> int:
    import uvicorn

    from .ui import create_app

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            f"warning: the console has no authentication and is exposed on {args.host}",
            file=sys.stderr,
        )
    shown = "localhost" if args.host == "127.0.0.1" else args.host
    print(f"Agentic RAG console: http://{shown}:{args.port} (loading models...)")
    uvicorn.run(create_app(_settings(args)), host=args.host, port=args.port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    _quiet_model_logs()
    parser = argparse.ArgumentParser(prog="agrag", description="Agentic RAG with LangGraph")
    parser.add_argument("--embedder", choices=["st", "hashing"], help="override AGRAG_EMBEDDER")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--trace", action="store_true", help="print every agent step")
    ask.set_defaults(func=_ask)

    ev = sub.add_parser("eval", help="run the ablation evaluation")
    ev.add_argument("--out", help="write the Markdown report here")
    ev.set_defaults(func=_eval)

    ui = sub.add_parser("ui", help="run the web console")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8095)
    ui.set_defaults(func=_ui)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
