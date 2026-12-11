#!/usr/bin/env python3
"""Offline importer: migrate saved Route Replay JSON routes into the spatial Turn Bank.

Usage:
  python3 tools/scripts/import_routes_to_turn_bank.py \
    --routes-dir /data/media/0/route_replay/routes \
    --bank-dir /data/media/0/route_replay/turn_bank
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import (
  DEFAULT_ROUTES_DIR,
  RecordedRoute,
)
from openpilot.sunnypilot.selfdrive.controls.lib.turn_bank import (
  DEFAULT_TURN_BANK_DIR,
  TurnBankStore,
)


def _dir_size_bytes(path: Path) -> int:
  if not path.exists():
    return 0
  return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def import_routes_dir(
  routes_dir: Path | str = DEFAULT_ROUTES_DIR,
  bank_dir: Path | str = DEFAULT_TURN_BANK_DIR,
  *,
  clear_first: bool = False,
) -> dict[str, Any]:
  """Import all valid RecordedRoute JSON files in `routes_dir` into `bank_dir`."""
  rdir = Path(routes_dir)
  bdir = Path(bank_dir)
  store = TurnBankStore(bank_dir=bdir)
  if clear_first:
    store.clear_bank()

  routes_processed = 0
  routes_skipped = 0
  raw_turns_seen = 0
  turns_imported = 0
  per_route: list[dict[str, Any]] = []

  if rdir.exists():
    for fp in sorted(rdir.glob("*.json")):
      if fp.name in ("state.json", "index.json") or fp.name.endswith(".tmp"):
        continue
      try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "turns" not in raw or "route_id" not in raw:
          routes_skipped += 1
          continue
        route = RecordedRoute.from_dict(raw)
      except Exception:
        routes_skipped += 1
        continue

      n_raw = len(route.turns)
      n_imp = store.import_recorded_route(route)
      routes_processed += 1
      raw_turns_seen += n_raw
      turns_imported += n_imp
      per_route.append({
        "file": fp.name,
        "route_id": route.route_id,
        "name": route.name,
        "distance_m": round(route.total_distance_m, 1),
        "raw_turns": n_raw,
        "imported": n_imp,
      })

  st = store.stats()
  return {
    "routes_processed": routes_processed,
    "routes_skipped": routes_skipped,
    "raw_turns_seen": raw_turns_seen,
    "turns_imported": turns_imported,
    "bank_turns": int(st["turns"]),
    "bank_cells": int(st["cells"]),
    "disk_bytes": _dir_size_bytes(bdir),
    "per_route": per_route,
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Import saved Route Replay JSON routes into the Turn Bank.")
  parser.add_argument("--routes-dir", type=Path, default=DEFAULT_ROUTES_DIR, help="Directory with saved route JSONs")
  parser.add_argument("--bank-dir", type=Path, default=DEFAULT_TURN_BANK_DIR, help="Output Turn Bank directory")
  parser.add_argument("--clear", action="store_true", help="Clear existing Turn Bank before importing")
  args = parser.parse_args(argv)

  summary = import_routes_dir(args.routes_dir, args.bank_dir, clear_first=args.clear)
  for item in summary["per_route"]:
    print(
      f"  {item['file']}: {item['name']} ({item['distance_m'] / 1000.0:.2f} km, "
      + f"{item['raw_turns']} raw -> {item['imported']} imported)"
    )
  kb = summary["disk_bytes"] / 1024.0
  print(
    f"Imported {summary['routes_processed']} routes ({summary['routes_skipped']} skipped): "
    + f"{summary['raw_turns_seen']} raw turns -> {summary['bank_turns']} unique bank turns "
    + f"across {summary['bank_cells']} cells ({kb:.1f} KB)"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
