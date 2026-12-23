#!/usr/bin/env python3
"""Run independent LSD B0 trajectories sequentially through run_simulator.py.

Run from the project root:
    python run_20_trajectories.py

Defaults: 20 runs, seeds 2027..2046, 50 agents, 1 period, 100 particles,
5 seed agents. Each run receives its own output root and log file.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REQUIRED_OUTPUTS = (
    "observable_preinteraction.csv",
    "behavior_observations_t1.csv",
    "private_evaluation_labels.csv",
    "pf_event_predictions.csv",
    "runtime_manifest.json",
    "manifest.json",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Run multiple independent LSD trajectories with distinct seeds."
    )
    p.add_argument("--count", type=int, default=20,
                   help="Number of trajectories to run (default: 20).")
    p.add_argument("--start-seed", type=int, default=2027,
                   help="First seed; subsequent runs use consecutive integers (default: 2027).")
    p.add_argument("--scenario-type", choices=("Generic", "Selective", "Generative"),
                   default="Generic")
    p.add_argument("--agents",  type=int, default=50)
    p.add_argument("--data-title", choices=("localbiz", "SharedSkillSpaces", "LocalElections"), default="localbiz")
    p.add_argument("--periods", type=int, default=1)
    p.add_argument("--particles", type=int, default=100)
    p.add_argument("--seed-agents", type=int, default=5)
    p.add_argument("--output-root", default="data/evaluation_b0_validation/trajectory_batch_2027_2046",
                   help="Parent folder for this batch.")
    p.add_argument("--resume", action="store_true",
                   help="Skip runs that already have a complete, matching manifest and output set.")
    p.add_argument("--continue-on-error", action="store_true",
                   help="Continue to the next seed if a run fails.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands and write no simulations.")
    return p.parse_args(argv)


def find_run_folder(run_root: Path) -> Path | None:
    manifests = list(run_root.rglob("manifest.json"))
    if len(manifests) != 1:
        return None
    return manifests[0].parent


def inspect_completed_run(run_root: Path, expected_seed: int, expected_agents: int,
                           expected_seed_agents: int) -> dict[str, Any]:
    folder = find_run_folder(run_root)
    if folder is None:
        return {"valid": False, "reason": "Expected exactly one manifest.json under run output root."}

    missing = [name for name in REQUIRED_OUTPUTS if not (folder / name).is_file()]
    if missing:
        return {"valid": False, "reason": f"Missing output files: {missing}", "folder": str(folder)}

    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        runtime = json.loads((folder / "runtime_manifest.json").read_text(encoding="utf-8"))
    except Exception as exc:
        return {"valid": False, "reason": f"Cannot parse manifest JSON: {exc}", "folder": str(folder)}

    checks = {
        "manifest_seed": manifest.get("random_seed") == expected_seed,
        "runtime_seed": runtime.get("random_seed_effective") == expected_seed,
        "agent_count": runtime.get("agent_num_actual") == expected_agents,
        "seed_count": runtime.get("seed_count_actual") == expected_seed_agents,
        "pair_id_present": bool(manifest.get("pair_id")),
        "pair_id_matches": manifest.get("pair_id") == runtime.get("pair_id"),
    }
    failed = [key for key, passed in checks.items() if not passed]
    return {
        "valid": not failed,
        "reason": None if not failed else f"Manifest checks failed: {failed}",
        "folder": str(folder),
        "pair_id": manifest.get("pair_id"),
        "random_seed": manifest.get("random_seed"),
        "event_count": runtime.get("event_count"),
        "seed_count_actual": runtime.get("seed_count_actual"),
        "checks": checks,
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.count < 1:
        raise SystemExit("--count must be >= 1")
    if args.agents < 2 or args.periods < 1 or args.particles < 10:
        raise SystemExit("agents must be >=2, periods >=1, particles >=10")
    if args.seed_agents < 1 or args.seed_agents > args.agents:
        raise SystemExit("seed-agents must be >=1 and <= agents")

    project_root = Path(__file__).resolve().parent
    simulator = project_root / "run_simulator.py"
    if not simulator.is_file():
        raise FileNotFoundError(
            f"Cannot find {simulator}. Put this launcher beside your existing run_simulator.py "
            "in the project root."
        )

    output_root = (project_root / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    logs_dir = output_root / "_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    batch_manifest_path = output_root / "batch_manifest.json"

    batch: dict[str, Any] = {
        "created_at_utc": utc_now(),
        "project_root": str(project_root),
        "scenario_type": args.scenario_type,
        "data_title": args.data_title,
        "agents": args.agents,
        "periods": args.periods,
        "particles": args.particles,
        "seed_agents": args.seed_agents,
        "requested_count": args.count,
        "seed_values": list(range(args.start_seed, args.start_seed + args.count)),
        "output_root": str(output_root),
        "split_group": "pair_id",
        "runs": [],
    }

    pair_ids: set[str] = set()
    failures = 0

    for index, seed in enumerate(batch["seed_values"], start=1):
        run_name = f"trajectory_{index:02d}_seed_{seed}"
        run_root = output_root / run_name
        log_path = logs_dir / f"{run_name}.log"

        if run_root.exists():
            existing = inspect_completed_run(run_root, seed, args.agents, args.seed_agents)
            if args.resume and existing.get("valid"):
                pair_id = existing.get("pair_id")
                if pair_id in pair_ids:
                    raise RuntimeError(f"Duplicate pair_id encountered while resuming: {pair_id}")
                pair_ids.add(pair_id)
                batch["runs"].append({
                    "index": index, "seed": seed, "status": "skipped_existing_complete",
                    "output_root": str(run_root), "log": str(log_path), **existing,
                })
                write_json_atomic(batch_manifest_path, batch)
                print(f"[{index}/{args.count}] seed={seed}: existing complete run skipped")
                continue
            if any(run_root.iterdir()):
                raise FileExistsError(
                    f"Output folder already exists and is not a complete matching run: {run_root}. "
                    "Use a fresh --output-root or remove/rename this incomplete folder."
                )
        else:
            run_root.mkdir(parents=True, exist_ok=True)

        command = [
            sys.executable, str(simulator),
            "--scenario-type", args.scenario_type,
            "--data_title", args.data_title,
            "--agents", str(args.agents),
            "--periods", str(args.periods),
            "--seed", str(seed),
            "--particles", str(args.particles),
            "--seed-agents", str(args.seed_agents),
            "--output-root", str(run_root),
        ]
        record: dict[str, Any] = {
            "index": index,
            "seed": seed,
            "status": "dry_run" if args.dry_run else "running",
            "command": command,
            "output_root": str(run_root),
            "log": str(log_path),
            "started_at_utc": utc_now(),
        }
        batch["runs"].append(record)
        write_json_atomic(batch_manifest_path, batch)

        print(f"[{index}/{args.count}] Starting trajectory with seed={seed}")
        if args.dry_run:
            print(subprocess.list2cmdline(command))
            record["status"] = "dry_run"
            record["finished_at_utc"] = utc_now()
            write_json_atomic(batch_manifest_path, batch)
            continue

        with log_path.open("w", encoding="utf-8") as log:
            log.write("COMMAND: " + subprocess.list2cmdline(command) + "\n\n")
            log.flush()
            result = subprocess.run(
                command,
                cwd=str(project_root),
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )

        record["return_code"] = result.returncode
        record["finished_at_utc"] = utc_now()
        if result.returncode == 0:
            verification = inspect_completed_run(run_root, seed, args.agents, args.seed_agents)
            record.update(verification)
            if verification.get("valid"):
                pair_id = verification.get("pair_id")
                if pair_id in pair_ids:
                    record["status"] = "failed_duplicate_pair_id"
                    record["reason"] = f"Duplicate pair_id: {pair_id}"
                else:
                    pair_ids.add(pair_id)
                    record["status"] = "completed"
            else:
                record["status"] = "failed_output_check"
                failures += 1
        else:
            record["status"] = "failed_process"
            record["reason"] = f"run_simulator.py exited with code {result.returncode}"
            failures += 1

        write_json_atomic(batch_manifest_path, batch)
        print(f"[{index}/{args.count}] seed={seed}: {record['status']}")
        if record["status"] not in ("completed",) and not args.continue_on_error:
            print(f"Stopping after failure. See log: {log_path}")
            break

    completed = sum(1 for r in batch["runs"] if r["status"] in ("completed", "skipped_existing_complete"))
    batch["finished_at_utc"] = utc_now()
    batch["completed_count"] = completed
    batch["failure_count"] = failures
    batch["unique_pair_id_count"] = len(pair_ids)
    batch["overall_status"] = "completed" if completed == args.count and failures == 0 else "incomplete_or_failed"
    write_json_atomic(batch_manifest_path, batch)

    print(json.dumps({
        "batch_manifest": str(batch_manifest_path),
        "requested": args.count,
        "completed_or_resumed": completed,
        "failures": failures,
        "unique_pair_ids": len(pair_ids),
        "status": batch["overall_status"],
    }, ensure_ascii=False, indent=2))
    return 0 if batch["overall_status"] == "completed" or args.dry_run else 1


if __name__ == "__main__":
    raise SystemExit(main())
