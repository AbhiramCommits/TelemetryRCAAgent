"""Run the rule and the language-model agent on the same cases."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from telemetry_rca.agent.evidence import Scene
from telemetry_rca.agent.graph import investigate
from telemetry_rca.agent.llm import ChatClient
from telemetry_rca.agent.rules import loudest, rank
from telemetry_rca.config import settings
from telemetry_rca.eval.scoring import score

# The number is how many tool calls the model has to make before it may answer.
AGENTS = {"loudest": None, "rule": None, "llm": 0, "llm_tools": 3}


def parser(description: str | None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--store", choices=["sqlite", "cassandra"], default="sqlite")
    ap.add_argument("--agents", nargs="+", choices=list(AGENTS), default=["loudest", "rule"])
    ap.add_argument("--limit", type=int, default=None)
    return ap


def save(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n")


def run_agents(cases: list[tuple[dict, Scene]], args: argparse.Namespace, name: str) -> None:
    cases = cases[: args.limit]
    for agent in args.agents:
        rows, chat = [], ChatClient()
        for about, scene in cases:
            started = time.perf_counter()
            tools = AGENTS[agent]
            simple = loudest if agent == "loudest" else rank
            found = simple(scene) if tools is None else investigate(scene, chat, tools)
            seconds = time.perf_counter() - started
            rows.append(about | found | {"seconds": round(seconds, 3)})
            scene.store.write_incident(f"{about['id']}-{agent}", scene.start, rows[-1])
            if tools is not None:
                hit = about["root"] in found["ranking"][:1] if about["root"] else "false alarm"
                print(about["id"], hit, found["fault"], found["ranking"], flush=True)
        report = {"agent": agent, "scores": score(rows)}
        times = [r["seconds"] for r in rows]
        report["seconds_per_case"] = {
            "median": float(np.median(times)),
            "p95": float(np.percentile(times, 95)),
        }
        if AGENTS[agent] is not None:
            report["model"] = settings.llm_model
            report["usage"] = vars(chat.usage)
            report["mean_tool_calls"] = float(
                np.mean([sum("tool" in s for s in r["steps"]) for r in rows])
            )
            report["unusable_replies"] = sum("error" in s for r in rows for s in r["steps"])
        save(args.out / f"{name}_{agent}.json", report | {"cases": rows})
        print(agent, json.dumps(report), flush=True)
