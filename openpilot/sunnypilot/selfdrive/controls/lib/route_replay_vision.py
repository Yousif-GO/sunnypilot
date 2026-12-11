"""Lightweight Visual Scene Fingerprint & Road-Edge Corner Calibration Helpers.

Zero-overhead 2D Camera + GPS localization support shared between `modeld_v2` (20 Hz publisher,
only active while Route Replay is recording or armed) and `controlsd` / `route_replay`
(online longitudinal + multi-pass map calibration). Pure Python + NumPy only.
"""
from __future__ import annotations

import bisect
from collections.abc import Sequence
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

ROUTE_REPLAY_VISION_FP_PATH = Path("/dev/shm/route_replay_vision_fp.json")
DEFAULT_REPLAY_STATE_PATH = Path("/data/media/0/route_replay/state.json")
VISION_FP_DIM = 32


@lru_cache(maxsize=8)
def _proj_matrix(in_dim: int, out_dim: int = VISION_FP_DIM) -> np.ndarray:
  rng = np.random.default_rng(4201 + in_dim * 17 + out_dim)
  signs = rng.choice((-1.0, 1.0), size=(in_dim, out_dim))
  return (signs / math.sqrt(float(in_dim))).astype(np.float32)


def compress_vision_hidden_state(vec: np.ndarray, dim: int = VISION_FP_DIM) -> tuple[int, ...] | None:
  """Project and L2-quantize a driving_vision hidden_state vector into 32 signed int8 values."""
  arr = np.asarray(vec, dtype=np.float32).reshape(-1)
  if arr.size == 0 or not np.all(np.isfinite(arr)):
    return None
  centered = arr - float(np.mean(arr))
  proj = centered @ _proj_matrix(int(arr.size), int(dim))
  norm = float(np.linalg.norm(proj))
  if not math.isfinite(norm) or norm < 1e-6:
    return None
  scaled = np.clip(np.rint((proj / norm) * 127.0), -127.0, 127.0)
  return tuple(int(v) for v in scaled)


def cosine_similarity_int8(a: Sequence[int], b: Sequence[int]) -> float:
  """Exact cosine similarity between two quantized int8 fingerprint vectors."""
  n = len(a)
  if n == 0 or n != len(b):
    return 0.0
  dot = 0.0
  na = 0.0
  nb = 0.0
  for va, vb in zip(a, b, strict=True):
    fa = float(va)
    fb = float(vb)
    dot += fa * fb
    na += fa * fa
    nb += fb * fb
  denom = math.sqrt(na * nb)
  if denom < 1e-9:
    return 0.0
  return max(-1.0, min(1.0, dot / denom))


def average_vision_fps(fp_a: Sequence[int], fp_b: Sequence[int], weight_b: float) -> tuple[int, ...]:
  """Blend two quantized fingerprints and re-normalize back to 32 signed int8 values."""
  if not fp_a or len(fp_a) != len(fp_b):
    return tuple(int(v) for v in fp_a)
  w = max(0.0, min(1.0, float(weight_b)))
  blended = [(1.0 - w) * float(a) + w * float(b) for a, b in zip(fp_a, fp_b, strict=True)]
  norm = math.sqrt(sum(v * v for v in blended))
  if norm < 1e-6:
    return tuple(int(v) for v in fp_a)
  return tuple(int(max(-127, min(127, round((v / norm) * 127.0)))) for v in blended)


def match_vision_keyframes(live_fp: Sequence[int], s_gps: float,
                           kf_s: Sequence[float], kf_fps: Sequence[Sequence[int]],
                           *, search_window_m: float = 5.0,
                           min_sim: float = 0.72,
                           min_margin: float = 0.05) -> tuple[float | None, float]:
  """Match a live vision fingerprint against GPS-windowed recorded approach keyframes.

  Returns `(matched_s_rel, best_similarity)` with sub-bin parabolic peak interpolation, or
  `(None, best_similarity)` when the match is weak or ambiguous (e.g., featureless wall).
  """
  n = min(len(kf_s), len(kf_fps))
  cands: list[tuple[float, float]] = []
  for i in range(n):
    si = float(kf_s[i])
    if abs(si - float(s_gps)) <= search_window_m:
      cands.append((si, cosine_similarity_int8(live_fp, kf_fps[i])))

  if len(cands) < 3:
    best_only = max((c[1] for c in cands), default=0.0)
    return None, float(best_only)

  cands.sort(key=lambda item: item[0])
  k = max(range(len(cands)), key=lambda idx: cands[idx][1])
  best_s, best_sim = cands[k]
  sims_sorted = sorted(c[1] for c in cands)
  med_sim = sims_sorted[len(sims_sorted) // 2]

  if best_sim < min_sim or (best_sim - med_sim) < min_margin:
    return None, float(best_sim)

  # Require an interior local peak so clipped window/bank endpoints cannot bias estimates toward zero.
  if k <= 0 or k >= len(cands) - 1:
    return None, float(best_sim)

  s_prev, y_prev = cands[k - 1]
  s_cur, y_cur = cands[k]
  s_next, y_next = cands[k + 1]
  s_peak = best_s
  denom = y_prev - 2.0 * y_cur + y_next
  if denom < -1e-6 and s_next > s_prev:
    offset_norm = max(-0.5, min(0.5, 0.5 * (y_prev - y_next) / denom))
    step = 0.5 * (s_next - s_prev)
    s_peak = s_cur + offset_norm * step

  return float(s_peak), float(best_sim)


def vision_bank_contrast(kf_s: Sequence[float], kf_fps: Sequence[Sequence[int]], *, span_m: float = 4.0) -> float:
  """Measure self-distinctiveness (`1 - cos`) across `span_m` separations in an approach bank."""
  n = min(len(kf_s), len(kf_fps))
  if n < 3:
    return 0.0
  lo = max(0.5, float(span_m) - 0.6)
  hi = float(span_m) + 0.6
  diffs: list[float] = []
  for i in range(n):
    si = float(kf_s[i])
    for j in range(i + 1, n):
      ds = abs(float(kf_s[j]) - si)
      if lo <= ds <= hi:
        diffs.append(1.0 - cosine_similarity_int8(kf_fps[i], kf_fps[j]))
  if len(diffs) < 3:
    return 0.0
  return sum(diffs) / float(len(diffs))


def match_vision_sequence(
  live_s: Sequence[float],
  live_fps: Sequence[Sequence[int]],
  kf_s: Sequence[float],
  kf_fps: Sequence[Sequence[int]],
  *,
  max_shift_m: float = 3.0,
  step_m: float = 0.25,
  min_frames: int = 5,
  min_span_m: float = 5.0,
  min_sim: float = 0.74,
  min_margin: float = 0.04,
  min_bank_contrast: float = 0.16,
) -> tuple[float | None, float]:
  """Estimate longitudinal GPS bias (`s_gps - s_true`) via whole-sequence visual correlation."""
  if (
    len(live_s) != len(live_fps)
    or len(live_s) < min_frames
    or len(kf_s) != len(kf_fps)
    or len(kf_s) < 5
  ):
    return None, 0.0

  l_xs = [float(s) for s in live_s]
  if (max(l_xs) - min(l_xs)) < min_span_m:
    return None, 0.0

  if vision_bank_contrast(kf_s, kf_fps) < min_bank_contrast:
    return None, 0.0

  rec_pairs = sorted(zip(kf_s, kf_fps, strict=True), key=lambda item: float(item[0]))
  r_xs = [float(p[0]) for p in rec_pairs]
  r_fps = [p[1] for p in rec_pairs]

  n_steps = int(round((2.0 * max_shift_m) / max(step_m, 1e-3))) + 1
  shift_sims: list[tuple[float, float]] = []

  for idx in range(n_steps):
    shift = -max_shift_m + idx * step_m
    sim_sum = 0.0
    cnt = 0
    for ls, lfp in zip(l_xs, live_fps, strict=True):
      q = ls - shift
      if q < r_xs[0] or q > r_xs[-1]:
        continue
      j = bisect.bisect_right(r_xs, q)
      if j == 0:
        j = 1
      elif j >= len(r_xs):
        j = len(r_xs) - 1
      gap = r_xs[j] - r_xs[j - 1]
      if gap > 2.2:
        continue
      t = (q - r_xs[j - 1]) / max(gap, 1e-6)
      s0 = cosine_similarity_int8(lfp, r_fps[j - 1])
      s1 = cosine_similarity_int8(lfp, r_fps[j])
      sim_sum += (1.0 - t) * s0 + t * s1
      cnt += 1
    if cnt >= min_frames:
      shift_sims.append((shift, sim_sum / float(cnt)))

  if len(shift_sims) < 5:
    return None, 0.0

  best_idx = max(range(len(shift_sims)), key=lambda i: shift_sims[i][1])
  best_shift, best_sim = shift_sims[best_idx]
  if best_idx <= 0 or best_idx >= len(shift_sims) - 1:
    return None, float(best_sim)

  med_sim = sorted(s for _, s in shift_sims)[len(shift_sims) // 2]
  if best_sim < min_sim or (best_sim - med_sim) < min_margin:
    return None, float(best_sim)

  _, y_prev = shift_sims[best_idx - 1]
  s_cur, y_cur = shift_sims[best_idx]
  _, y_next = shift_sims[best_idx + 1]
  shift_peak = best_shift
  denom = y_prev - 2.0 * y_cur + y_next
  if denom < -1e-6:
    offset_norm = max(-0.5, min(0.5, 0.5 * (y_prev - y_next) / denom))
    shift_peak = s_cur + offset_norm * step_m

  return float(shift_peak), float(best_sim)


def _interp_profile(xs: Sequence[float], ys: Sequence[float], q: float) -> float | None:
  if not xs or q < float(xs[0]) or q > float(xs[-1]):
    return None
  if q <= float(xs[0]):
    return float(ys[0])
  if q >= float(xs[-1]):
    return float(ys[-1])
  for i in range(1, len(xs)):
    x0, x1 = float(xs[i - 1]), float(xs[i])
    if x0 <= q <= x1:
      span = max(x1 - x0, 1e-6)
      t = (q - x0) / span
      return (1.0 - t) * float(ys[i - 1]) + t * float(ys[i])
  return None


def match_edge_opening_profile(live_s: Sequence[float], live_delta: Sequence[float],
                               rec_s: Sequence[float], rec_delta: Sequence[float],
                               *, max_shift_m: float = 3.5,
                               step_m: float = 0.25,
                               min_span_m: float = 2.2) -> tuple[float | None, float]:
  """Estimate longitudinal GPS bias (`s_gps - s_true`) from road-edge corner opening curves."""
  if len(live_s) < 4 or len(live_s) != len(live_delta) or len(rec_s) < 5 or len(rec_s) != len(rec_delta):
    return None, math.inf

  l_ys = [float(y) for y in live_delta]
  if (max(l_ys) - min(l_ys)) < 1.2:
    return None, math.inf

  rec_pairs = sorted(zip(rec_s, rec_delta, strict=True), key=lambda item: float(item[0]))
  r_xs = [float(p[0]) for p in rec_pairs]
  r_ys = [float(p[1]) for p in rec_pairs]
  if (max(r_ys) - min(r_ys)) < min_span_m:
    return None, math.inf
  # Reject gradual widening ramps whose baseline already shifts substantially before the corner flare
  k_early = max(3, len(r_ys) // 3)
  if (max(r_ys[:k_early]) - min(r_ys[:k_early])) > 0.85:
    return None, math.inf

  n_steps = int(round((2.0 * max_shift_m) / max(step_m, 1e-3))) + 1
  shift_errs: list[tuple[float, float]] = []

  for idx in range(n_steps):
    shift = -max_shift_m + idx * step_m
    err_sum = 0.0
    cnt = 0
    for ls, ld in zip(live_s, l_ys, strict=True):
      pred = _interp_profile(r_xs, r_ys, float(ls) - shift)
      if pred is not None:
        err_sum += abs(ld - pred)
        cnt += 1
    if cnt >= 4:
      shift_errs.append((shift, err_sum / float(cnt)))

  if not shift_errs:
    return None, math.inf

  best_idx = min(range(len(shift_errs)), key=lambda i: shift_errs[i][1])
  best_shift, best_err = shift_errs[best_idx]
  if best_idx <= 0 or best_idx >= len(shift_errs) - 1:
    return None, float(best_err)

  med_err = sorted(e for _, e in shift_errs)[len(shift_errs) // 2]
  if best_err <= 0.90 and (med_err - best_err) >= 0.25:
    return float(best_shift), float(best_err)
  return None, float(best_err)


class VisionFingerprintPublisher:
  """Low-rate atomic publisher for compressed driving_vision embeddings (active only during Replay)."""

  def __init__(self, fp_path: Path = ROUTE_REPLAY_VISION_FP_PATH,
               state_path: Path = DEFAULT_REPLAY_STATE_PATH,
               period_s: float = 0.10,
               state_poll_s: float = 1.0) -> None:
    self.fp_path = Path(fp_path)
    self.state_path = Path(state_path)
    self.period_s = float(period_s)
    self.state_poll_s = float(state_poll_s)
    self._last_state_poll_t = -math.inf
    self._last_state_sig: tuple[int, int, int] | None = None
    self._enabled = False
    self._last_pub_t = -math.inf

  def _is_replay_enabled(self, now: float) -> bool:
    if (now - self._last_state_poll_t) < self.state_poll_s:
      return self._enabled
    self._last_state_poll_t = now
    try:
      if not self.state_path.exists():
        self._last_state_sig = None
        self._enabled = True  # auto_learn defaults True on fresh device
        return self._enabled
      st_stat = self.state_path.stat()
      sig = (st_stat.st_mtime_ns, st_stat.st_ino, st_stat.st_size)
      if sig != self._last_state_sig:
        self._last_state_sig = sig
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        rec = bool(raw.get("recording", False))
        mode = str(raw.get("mode", "off")).strip()
        auto_learn = bool(raw.get("auto_learn", True))
        self._enabled = bool(rec or mode != "off" or auto_learn)
    except Exception:
      self._last_state_sig = None
      self._enabled = False
    return self._enabled

  def maybe_publish(self, hidden_state: np.ndarray | None, now: float | None = None) -> bool:
    t_now = time.monotonic() if now is None else float(now)
    if hidden_state is None or not self._is_replay_enabled(t_now):
      return False
    if (t_now - self._last_pub_t) < self.period_s:
      return False
    fp = compress_vision_hidden_state(hidden_state)
    if fp is None:
      return False
    payload: dict[str, Any] = {"t": round(t_now, 3), "fp": list(fp)}
    self.fp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = self.fp_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, self.fp_path)
    self._last_pub_t = t_now
    return True


class VisionFingerprintReader:
  """Stat-mtime cached reader for live compressed vision fingerprints."""

  def __init__(self, fp_path: Path = ROUTE_REPLAY_VISION_FP_PATH) -> None:
    self.fp_path = Path(fp_path)
    self._last_sig: tuple[int, int, int] | None = None
    self._cached_t = -math.inf
    self._cached_fp: tuple[int, ...] | None = None

  def read(self, max_age_s: float = 0.50, now: float | None = None) -> tuple[int, ...] | None:
    t_now = time.monotonic() if now is None else float(now)
    try:
      st = self.fp_path.stat()
      sig = (st.st_mtime_ns, st.st_ino, st.st_size)
      if sig != self._last_sig:
        self._last_sig = sig
        data = json.loads(self.fp_path.read_text(encoding="utf-8"))
        self._cached_t = float(data.get("t", -math.inf))
        raw_fp = data.get("fp")
        if isinstance(raw_fp, list) and len(raw_fp) == VISION_FP_DIM:
          self._cached_fp = tuple(int(v) for v in raw_fp)
        else:
          self._cached_fp = None
    except Exception:
      self._cached_fp = None
      return None

    if self._cached_fp is None or not math.isfinite(self._cached_t):
      return None
    if (t_now - self._cached_t) > max_age_s or (t_now - self._cached_t) < -1.0:
      return None
    return self._cached_fp


_DEFAULT_FP_READER = VisionFingerprintReader()


def read_replay_vision_fp(path: Path = ROUTE_REPLAY_VISION_FP_PATH,
                           max_age_s: float = 0.50,
                           now: float | None = None) -> tuple[int, ...] | None:
  if path == ROUTE_REPLAY_VISION_FP_PATH:
    return _DEFAULT_FP_READER.read(max_age_s=max_age_s, now=now)
  return VisionFingerprintReader(path).read(max_age_s=max_age_s, now=now)
