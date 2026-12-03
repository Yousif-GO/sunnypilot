"""Zero-dependency NTRIP v1/v2 RTCM3 client and CRC-24Q framer for u-blox NEO-M8P.

Pure Python standard library implementation safe for comma four (Snapdragon 845).
"""
from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
from datetime import datetime, UTC
import json
import math
from pathlib import Path
import queue
import socket
import threading
import time
from typing import Callable

try:
  from openpilot.common.swaglog import cloudlog
except Exception:  # pragma: no cover - standalone fallback
  class _FallbackLog:
    def info(self, msg: str) -> None: pass
    def warning(self, msg: str) -> None: pass
    def error(self, msg: str) -> None: pass
    def debug(self, msg: str) -> None: pass
  cloudlog = _FallbackLog()  # type: ignore[assignment]

DEFAULT_NTRIP_CONFIG_PATH = Path("/data/media/0/osm/ntrip_config.json")


def _build_crc24q_table() -> tuple[int, ...]:
  table: list[int] = []
  for i in range(256):
    crc = i << 16
    for _ in range(8):
      crc <<= 1
      if crc & 0x1000000:
        crc ^= 0x1864CFB
    table.append(crc & 0xFFFFFF)
  return tuple(table)


_CRC24Q_TABLE = _build_crc24q_table()


def rtcm3_crc24q(data: bytes) -> int:
  """Compute exact RTCM 10403.3 CRC-24Q (polynomial 0x1864CFB, init 0)."""
  crc = 0
  for b in data:
    crc = ((crc << 8) ^ _CRC24Q_TABLE[((crc >> 16) ^ b) & 0xFF]) & 0xFFFFFF
  return crc


@dataclass(frozen=True)
class NtripConfig:
  enabled: bool = False
  host: str = ""
  port: int = 2101
  mountpoint: str = ""
  username: str = ""
  password: str = ""
  ntrip_version: int = 2
  send_gga: bool = True
  gga_period_s: float = 5.0


def load_ntrip_config(path: Path = DEFAULT_NTRIP_CONFIG_PATH) -> NtripConfig | None:
  """Load active NTRIP configuration; return None if absent, disabled, or incomplete."""
  p = Path(path)
  if not p.exists():
    return None
  try:
    raw = json.loads(p.read_text(encoding="utf-8"))
  except Exception:
    return None
  if not isinstance(raw, dict) or not bool(raw.get("enabled", False)):
    return None
  host = str(raw.get("host", "")).strip()
  mount = str(raw.get("mountpoint", "")).strip().lstrip("/")
  if not host or not mount:
    return None
  try:
    port = int(raw.get("port", 2101))
  except (TypeError, ValueError):
    port = 2101
  port = max(1, min(65535, port))
  try:
    ver = 1 if int(raw.get("ntrip_version", 2)) == 1 else 2
  except (TypeError, ValueError):
    ver = 2
  try:
    gga_period = max(1.0, float(raw.get("gga_period_s", 5.0)))
  except (TypeError, ValueError):
    gga_period = 5.0
  return NtripConfig(
    enabled=True,
    host=host,
    port=port,
    mountpoint=mount,
    username=str(raw.get("username", "")),
    password=str(raw.get("password", "")),
    ntrip_version=ver,
    send_gga=bool(raw.get("send_gga", True)),
    gga_period_s=gga_period,
  )


def format_gpgga(
  lat_deg: float,
  lon_deg: float,
  alt_m: float = 0.0,
  utc_dt: datetime | None = None,
  num_sv: int = 12,
  hdop: float = 0.9,
) -> bytes:
  """Format a valid NMEA $GPGGA sentence with XOR checksum for VRS casters."""
  dt = datetime.now(UTC) if utc_dt is None else utc_dt
  t_str = f"{dt.hour:02d}{dt.minute:02d}{dt.second:02d}.{dt.microsecond // 10000:02d}"

  ns = "N" if lat_deg >= 0.0 else "S"
  ew = "E" if lon_deg >= 0.0 else "W"
  abs_lat = abs(float(lat_deg))
  abs_lon = abs(float(lon_deg))

  lat_d = int(abs_lat)
  lat_m = round((abs_lat - lat_d) * 60.0, 4)
  if lat_m >= 60.0:
    lat_m -= 60.0
    lat_d += 1

  lon_d = int(abs_lon)
  lon_m = round((abs_lon - lon_d) * 60.0, 4)
  if lon_m >= 60.0:
    lon_m -= 60.0
    lon_d += 1

  sv_clamped = max(0, min(99, int(num_sv)))
  alt_val = float(alt_m) if math.isfinite(alt_m) else 0.0
  hdop_val = float(hdop) if math.isfinite(hdop) else 1.0

  body = (
    f"GPGGA,{t_str},{lat_d:02d}{lat_m:07.4f},{ns},{lon_d:03d}{lon_m:07.4f},{ew},"
    f"1,{sv_clamped:02d},{hdop_val:.1f},{alt_val:.1f},M,0.0,M,,"
  )
  cs = 0
  for ch in body:
    cs ^= ord(ch)
  return f"${body}*{cs:02X}\r\n".encode("ascii")


class Rtcm3Framer:
  """Incremental RTCM3 byte stream framer verifying exact CRC-24Q."""

  PREAMBLE = 0xD3

  def __init__(self, max_buf_bytes: int = 65536) -> None:
    self._buf = bytearray()
    self._max_buf_bytes = max_buf_bytes

  def reset(self) -> None:
    self._buf.clear()

  def feed(self, data: bytes) -> list[tuple[int, bytes]]:
    out: list[tuple[int, bytes]] = []
    if data:
      self._buf.extend(data)
    if len(self._buf) > self._max_buf_bytes:
      del self._buf[:len(self._buf) - self._max_buf_bytes]

    while len(self._buf) >= 6:
      idx = self._buf.find(self.PREAMBLE)
      if idx < 0:
        self._buf.clear()
        break
      if idx > 0:
        del self._buf[:idx]
      if len(self._buf) < 6:
        break

      if (self._buf[1] & 0xFC) != 0:
        del self._buf[:1]
        continue

      length = ((self._buf[1] & 0x03) << 8) | self._buf[2]
      total = 3 + length + 3
      if len(self._buf) < total:
        break

      frame = bytes(self._buf[:total])
      expected_crc = rtcm3_crc24q(frame[:-3])
      actual_crc = (frame[-3] << 16) | (frame[-2] << 8) | frame[-1]
      if expected_crc == actual_crc:
        msg_type = ((frame[3] << 4) | (frame[4] >> 4)) if length >= 2 else 0
        out.append((msg_type, frame))
        del self._buf[:total]
      else:
        del self._buf[:1]

    return out


class _HttpChunkedDecoder:
  """Incremental HTTP/1.1 Transfer-Encoding: chunked body decoder."""

  def __init__(self) -> None:
    self._buf = bytearray()
    self.eof = False

  def feed(self, data: bytes) -> bytes:
    if self.eof or not data:
      return b""
    self._buf.extend(data)
    out = bytearray()
    while True:
      crlf = self._buf.find(b"\r\n")
      if crlf < 0:
        break
      size_line = self._buf[:crlf].split(b";", 1)[0].strip()
      if not size_line:
        del self._buf[:crlf + 2]
        continue
      try:
        chunk_len = int(size_line, 16)
      except ValueError:
        del self._buf[:crlf + 2]
        continue
      if chunk_len == 0:
        self.eof = True
        self._buf.clear()
        break
      needed = crlf + 2 + chunk_len + 2
      if len(self._buf) < needed:
        break
      start = crlf + 2
      out.extend(self._buf[start:start + chunk_len])
      del self._buf[:needed]
    return bytes(out)


class NtripRtcmClient:
  """Non-blocking background NTRIP v1/v2 client queuing CRC-verified RTCM3 frames."""

  def __init__(
    self,
    config: NtripConfig,
    *,
    initial_position: tuple[float, float, float] | None = None,
    network_ready_fn: Callable[[], bool] | None = None,
  ) -> None:
    self.config = config
    self._network_ready_fn = network_ready_fn
    self._lock = threading.Lock()
    self._stop_event = threading.Event()
    self._thread: threading.Thread | None = None
    self._sock: socket.socket | None = None
    self._queue: queue.Queue[bytes] = queue.Queue(maxsize=64)
    self._framer = Rtcm3Framer()

    self._pos: tuple[float, float, float] | None = None
    if initial_position is not None:
      self.update_position(*initial_position)

    self._connected = False
    self._frames_received = 0
    self._bytes_received = 0
    self._last_msg_types: deque[int] = deque(maxlen=16)

  @property
  def connected(self) -> bool:
    with self._lock:
      return self._connected

  @property
  def frames_received(self) -> int:
    with self._lock:
      return self._frames_received

  @property
  def bytes_received(self) -> int:
    with self._lock:
      return self._bytes_received

  @property
  def last_msg_types(self) -> tuple[int, ...]:
    with self._lock:
      return tuple(self._last_msg_types)

  def update_position(self, lat: float, lon: float, alt: float = 0.0) -> None:
    if not (math.isfinite(lat) and math.isfinite(lon)):
      return
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
      return
    if abs(lat) < 1e-4 and abs(lon) < 1e-4:
      return
    alt_val = float(alt) if math.isfinite(alt) else 0.0
    with self._lock:
      self._pos = (float(lat), float(lon), alt_val)

  def _get_position(self) -> tuple[float, float, float] | None:
    with self._lock:
      return self._pos

  def start(self) -> None:
    if not self.config.enabled:
      return
    if self._thread is not None and self._thread.is_alive():
      return
    self._stop_event.clear()
    self._thread = threading.Thread(target=self._run, name="ntrip_rtcm", daemon=True)
    self._thread.start()

  def stop(self, timeout: float = 2.0) -> None:
    self._stop_event.set()
    with self._lock:
      sock = self._sock
      self._sock = None
      self._connected = False
    if sock is not None:
      try:
        sock.shutdown(socket.SHUT_RDWR)
      except OSError:
        pass
      try:
        sock.close()
      except OSError:
        pass
    if self._thread is not None:
      self._thread.join(timeout=timeout)
      self._thread = None

  def pop_frames(self, max_frames: int = 4) -> list[bytes]:
    frames: list[bytes] = []
    for _ in range(max_frames):
      try:
        frames.append(self._queue.get_nowait())
      except queue.Empty:
        break
    return frames

  def _enqueue_frame(self, msg_type: int, frame: bytes) -> None:
    if self._queue.full():
      try:
        self._queue.get_nowait()
      except queue.Empty:
        pass
    try:
      self._queue.put_nowait(frame)
    except queue.Full:
      return
    with self._lock:
      self._frames_received += 1
      self._bytes_received += len(frame)
      self._last_msg_types.append(msg_type)

  def _build_request(self, version: int) -> bytes:
    cfg = self.config
    lines = [
      f"GET /{cfg.mountpoint} HTTP/{'1.1' if version >= 2 else '1.0'}",
      f"Host: {cfg.host}:{cfg.port}",
      "User-Agent: NTRIP sunnypilot-pigeond/1.0",
    ]
    if version >= 2:
      lines.append("Ntrip-Version: Ntrip/2.0")
    if cfg.username or cfg.password:
      tok = base64.b64encode(f"{cfg.username}:{cfg.password}".encode("utf-8")).decode("ascii")
      lines.append(f"Authorization: Basic {tok}")
    if version >= 2 and cfg.send_gga:
      pos = self._get_position()
      if pos is not None:
        gga_line = format_gpgga(pos[0], pos[1], pos[2]).decode("ascii").strip()
        lines.append(f"Ntrip-GGA: {gga_line}")
    if version == 1:
      lines.append("Accept: */*")
    lines.append("")
    lines.append("")
    return "\r\n".join(lines).encode("ascii")

  def _connect_and_stream(self, version: int) -> tuple[bool, bool]:
    """Connect and stream once. Returns (was_healthy_session, retry_v1)."""
    cfg = self.config
    sock: socket.socket | None = None
    chunked = False
    chunk_dec = _HttpChunkedDecoder()
    self._framer.reset()
    session_start = time.monotonic()
    frames_in_session = 0

    try:
      sock = socket.create_connection((cfg.host, cfg.port), timeout=6.0)
      with self._lock:
        self._sock = sock
      sock.settimeout(5.0)
      sock.sendall(self._build_request(version))

      # Read response header until \r\n\r\n (or ICY 200 OK\r\n)
      hdr_buf = bytearray()
      leftover = b""
      while len(hdr_buf) < 8192 and not self._stop_event.is_set():
        chunk = sock.recv(2048)
        if not chunk:
          return False, False
        hdr_buf.extend(chunk)
        sep = hdr_buf.find(b"\r\n\r\n")
        if sep >= 0:
          header_bytes = bytes(hdr_buf[:sep])
          leftover = bytes(hdr_buf[sep + 4:])
          break
        if hdr_buf.startswith(b"ICY 200 OK\r\n"):
          eol = hdr_buf.find(b"\r\n")
          header_bytes = bytes(hdr_buf[:eol])
          leftover = bytes(hdr_buf[eol + 2:])
          break
      else:
        return False, False

      header_text = header_bytes.decode("latin1", "replace")
      status_line = header_text.splitlines()[0] if header_text else ""
      is_ok = ("200 OK" in status_line) or ("ICY 200 OK" in status_line)
      if not is_ok:
        cloudlog.warning(f"NTRIP {cfg.host}:{cfg.port}/{cfg.mountpoint} rejected v{version}: {status_line}")
        if version >= 2 and any(code in status_line for code in ("400", "406", "501", "505")):
          return False, True
        return False, False

      for line in header_text.splitlines()[1:]:
        if line.lower().startswith("transfer-encoding:") and "chunked" in line.lower():
          chunked = True

      with self._lock:
        self._connected = True
      cloudlog.info(f"NTRIP connected ({cfg.host}:{cfg.port}/{cfg.mountpoint}, v{version}, chunked={chunked})")

      sock.settimeout(2.0)
      last_gga_t = -math.inf
      # Send immediate GGA if NTRIP v1 (since Ntrip-GGA header isn't in v1)
      if cfg.send_gga and version == 1:
        pos = self._get_position()
        if pos is not None:
          sock.sendall(format_gpgga(pos[0], pos[1], pos[2]))
          last_gga_t = time.monotonic()

      if leftover:
        payload = chunk_dec.feed(leftover) if chunked else leftover
        for mtype, frame in self._framer.feed(payload):
          self._enqueue_frame(mtype, frame)
          frames_in_session += 1

      last_data_t = time.monotonic()
      while not self._stop_event.is_set():
        now = time.monotonic()
        if cfg.send_gga and (now - last_gga_t) >= cfg.gga_period_s:
          pos = self._get_position()
          if pos is not None:
            sock.sendall(format_gpgga(pos[0], pos[1], pos[2]))
            last_gga_t = now

        try:
          raw = sock.recv(4096)
        except socket.timeout:
          if time.monotonic() - last_data_t > 20.0:
            break
          continue

        if not raw:
          break
        last_data_t = time.monotonic()
        payload = chunk_dec.feed(raw) if chunked else raw
        for mtype, frame in self._framer.feed(payload):
          self._enqueue_frame(mtype, frame)
          frames_in_session += 1
        if chunked and chunk_dec.eof:
          break

      healthy = frames_in_session > 0 or (time.monotonic() - session_start) > 10.0
      return healthy, False
    except OSError as e:
      if not self._stop_event.is_set():
        cloudlog.debug(f"NTRIP socket error: {e}")
      healthy = frames_in_session > 0 or (time.monotonic() - session_start) > 10.0
      return healthy, False
    finally:
      with self._lock:
        if self._sock is sock:
          self._sock = None
        self._connected = False
      if sock is not None:
        try:
          sock.close()
        except OSError:
          pass

  def _run(self) -> None:
    backoff = 2.0
    version = self.config.ntrip_version
    while not self._stop_event.is_set():
      if self._network_ready_fn is not None:
        try:
          if not self._network_ready_fn():
            self._stop_event.wait(1.0)
            continue
        except Exception:
          pass

      healthy, retry_v1 = self._connect_and_stream(version)
      if self._stop_event.is_set():
        break
      if retry_v1 and version >= 2:
        version = 1
        continue
      if healthy:
        backoff = 2.0
      else:
        backoff = min(60.0, backoff * 2.0)
      self._stop_event.wait(backoff if not healthy else 2.0)
