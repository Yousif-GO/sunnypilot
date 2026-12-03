#!/usr/bin/env python3
from pathlib import Path
import json
import math
import sys
import time
import signal
import struct
import threading
import requests
import urllib.parse
from datetime import datetime, UTC

from openpilot.cereal import log, messaging
from openpilot.common.api import Api
from openpilot.common.time_helpers import system_time_valid
from openpilot.common.params import Params
from openpilot.common.serial import Serial
from openpilot.common.swaglog import cloudlog
from openpilot.common.hardware import COMMA_HARDWARE
from openpilot.common.gpio import gpio_init, gpio_set
from openpilot.common.hardware.comma.pins import GPIO
from openpilot.system.ubloxd.ntrip_client import NtripRtcmClient, load_ntrip_config

DEFAULT_GNSS_CONFIG_PATH = Path("/data/media/0/osm/gnss_config.json")

UBLOX_TTY = "/dev/ttyHS0"

UBLOX_ACK = b"\xb5\x62\x05\x01\x02\x00"
UBLOX_NACK = b"\xb5\x62\x05\x00\x02\x00"
UBLOX_SOS_ACK = b"\xb5\x62\x09\x14\x08\x00\x02\x00\x00\x00\x01\x00\x00\x00"
UBLOX_SOS_NACK = b"\xb5\x62\x09\x14\x08\x00\x02\x00\x00\x00\x00\x00\x00\x00"
UBLOX_BACKUP_RESTORE_MSG = b"\xb5\x62\x09\x14\x08\x00\x03"
UBLOX_ASSIST_ACK = b"\xb5\x62\x13\x60\x08\x00"

def set_power(enabled: bool) -> None:
  gpio_init(GPIO.UBLOX_SAFEBOOT_N, True)
  gpio_init(GPIO.GNSS_PWR_EN, True)
  gpio_init(GPIO.UBLOX_RST_N, True)

  gpio_set(GPIO.UBLOX_SAFEBOOT_N, True)
  gpio_set(GPIO.GNSS_PWR_EN, enabled)
  gpio_set(GPIO.UBLOX_RST_N, enabled)

def add_ubx_checksum(msg: bytes) -> bytes:
  A = B = 0
  for b in msg[2:]:
    A = (A + b) % 256
    B = (B + A) % 256
  return msg + bytes([A, B])


def load_gnss_config(path: Path = DEFAULT_GNSS_CONFIG_PATH) -> dict:
  cfg = {"min_elev_deg": 10, "constellation": "gps_glo"}
  p = Path(path)
  if not p.exists():
    return cfg
  try:
    raw = json.loads(p.read_text(encoding="utf-8"))
  except Exception:
    return cfg
  if not isinstance(raw, dict):
    return cfg
  if "min_elev_deg" in raw:
    try:
      cfg["min_elev_deg"] = max(5, min(20, int(raw["min_elev_deg"])))
    except (TypeError, ValueError):
      pass
  const = str(raw.get("constellation", "gps_glo")).strip().lower()
  if const in ("gps_glo", "gps_bds", "default"):
    cfg["constellation"] = "gps_glo" if const == "default" else const
  return cfg


def build_cfg_prt_uart1(baudrate: int = 460800, enable_rtcm3_in: bool = True) -> bytes:
  in_proto = 0x0021 if enable_rtcm3_in else 0x0001
  payload = struct.pack("<BBHIIHHHH", 1, 0, 0, 0x000008C0, int(baudrate), in_proto, 0x0001, 0, 0)
  return add_ubx_checksum(b"\xb5\x62\x06\x00" + struct.pack("<H", len(payload)) + payload)


def build_cfg_nav5(dyn_model: int = 4, fix_mode: int = 3, min_elev_deg: int = 10) -> bytes:
  payload = struct.pack("<HBBiIb23s", 0x0007, int(dyn_model), int(fix_mode), 0, 0, int(min_elev_deg), b"\x00" * 23)
  return add_ubx_checksum(b"\xb5\x62\x06\x24" + struct.pack("<H", len(payload)) + payload)


def build_cfg_dgnss(mode: int = 3) -> bytes:
  payload = struct.pack("<B3s", int(mode), b"\x00\x00\x00")
  return add_ubx_checksum(b"\xb5\x62\x06\x70" + struct.pack("<H", len(payload)) + payload)


def build_cfg_gnss(mode: str = "gps_glo") -> bytes | None:
  m = str(mode).strip().lower()
  if m in ("gps_glo", "default"):
    return None
  if m != "gps_bds":
    raise ValueError(f"Unsupported GNSS constellation mode: {mode}")
  # NEO-M8P-0 (HPG 1.40ROV, 28 tracking channels): GPS + BeiDou + QZSS (GLONASS off)
  blocks = (
    (0, 8, 16, 0, 0x01010001),
    (3, 8, 16, 0, 0x01010001),
    (5, 0,  3, 0, 0x01010001),
    (6, 8, 14, 0, 0x01010000),
  )
  payload = bytearray(struct.pack("<BBBB", 0, 28, 28, len(blocks)))
  for gid, res_ch, max_ch, res1, flags in blocks:
    payload.extend(struct.pack("<BBBBI", gid, res_ch, max_ch, res1, flags))
  return add_ubx_checksum(b"\xb5\x62\x06\x3e" + struct.pack("<H", len(payload)) + bytes(payload))

def get_assistnow_messages() -> list[bytes]:
  params = Params()
  if token := params.get('AssistNowToken'):
    cloudlog.warning("Downloading AssistNow data directly from u-blox")
    r = requests.get("https://online-live2.services.u-blox.com/GetOnlineData.ashx", params=urllib.parse.urlencode({
      'token': token,
      'gnss': 'gps,glo',
      'datatype': 'eph,alm,aux',
    }, safe=':,'), timeout=5)
  elif dongle_id := params.get('DongleId'):
    cloudlog.warning("Downloading AssistNow data from comma's AGPS proxy")
    api = Api(dongle_id)
    r = api.get(f"v1/{dongle_id}/assist", access_token=api.get_token(), timeout=5)
  else:
    raise RuntimeError("Neither AssistNowToken nor DongleId is configured")

  r.raise_for_status()
  dat = r.content

  # split up messages
  msgs = []
  while len(dat) > 0:
    assert dat[:2] == b"\xB5\x62"
    msg_len = 6 + (dat[5] << 8 | dat[4]) + 2
    # Skip MGA-INI messages; time from proxyserver is a stale cache
    if dat[2:4] != b"\x13\x40":
      msgs.append(dat[:msg_len])
    dat = dat[msg_len:]
  return msgs


class TTYPigeon:
  def __init__(self):
    self.tty = Serial(UBLOX_TTY, baudrate=9600, timeout=0)

  def send(self, dat: bytes) -> None:
    self.tty.write(dat)

  def receive(self) -> bytes:
    dat = b''
    while len(dat) < 0x1000:
      d = self.tty.read(0x40)
      dat += d
      if len(d) == 0:
        break
    return dat

  def set_baud(self, baud: int) -> None:
    self.tty.baudrate = baud

  def wait_for_ack(self, ack: bytes = UBLOX_ACK, nack: bytes = UBLOX_NACK, timeout: float = 0.5) -> bool:
    dat = b''
    st = time.monotonic()
    while True:
      dat += self.receive()
      if ack in dat:
        cloudlog.debug("Received ACK from ublox")
        return True
      elif nack in dat:
        cloudlog.error("Received NACK from ublox")
        return False
      elif time.monotonic() - st > timeout:
        cloudlog.error("No response from ublox")
        raise TimeoutError('No response from ublox')
      time.sleep(0.001)

  def send_with_ack(self, dat: bytes, ack: bytes = UBLOX_ACK, nack: bytes = UBLOX_NACK) -> bool:
    self.send(dat)
    return self.wait_for_ack(ack, nack)

  def wait_for_backup_restore_status(self, timeout: float = 1.) -> int:
    dat = b''
    st = time.monotonic()
    while True:
      dat += self.receive()
      position = dat.find(UBLOX_BACKUP_RESTORE_MSG)
      if position >= 0 and len(dat) >= position + 11:
        return dat[position + 10]
      elif time.monotonic() - st > timeout:
        cloudlog.error("No backup restore response from ublox")
        raise TimeoutError('No response from ublox')
      time.sleep(0.001)

  def reset_device(self) -> bool:
    # deleting the backup does not always work on first try (mostly on second try)
    for _ in range(5):
      # device cold start
      self.send(b"\xb5\x62\x06\x04\x04\x00\xff\xff\x00\x00\x0c\x5d")
      time.sleep(1) # wait for cold start
      init_baudrate(self)

      # clear configuration
      self.send_with_ack(b"\xb5\x62\x06\x09\x0d\x00\x1f\x1f\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x17\x71\xd7")

      # clear flash memory (almanac backup)
      self.send_with_ack(b"\xB5\x62\x09\x14\x04\x00\x01\x00\x00\x00\x22\xf0")

      # try restoring backup to verify it got deleted
      self.send(b"\xB5\x62\x09\x14\x00\x00\x1D\x60")
      # 1: failed to restore, 2: could restore, 3: no backup
      status = self.wait_for_backup_restore_status()
      if status == 1 or status == 3:
        return True
    return False

def send_time(pigeon: TTYPigeon) -> None:
  if not system_time_valid():
    return

  cloudlog.warning("Sending current time to ublox")

  # UBX-MGA-INI-TIME_UTC
  t_now = datetime.now(UTC).replace(tzinfo=None)
  msg = add_ubx_checksum(b"\xB5\x62\x13\x40\x18\x00" + struct.pack("<BBBBHBBBBBxIHxxI",
    0x10,
    0x00,
    0x00,
    0x80,
    t_now.year,
    t_now.month,
    t_now.day,
    t_now.hour,
    t_now.minute,
    t_now.second,
    t_now.microsecond * 1000,
    30,
    0
  ))
  pigeon.send_with_ack(msg, ack=UBLOX_ASSIST_ACK)

def save_almanac(pigeon: TTYPigeon) -> None:
  # store almanac in flash
  pigeon.send(b"\xB5\x62\x09\x14\x04\x00\x00\x00\x00\x00\x21\xEC")
  try:
    if pigeon.wait_for_ack(ack=UBLOX_SOS_ACK, nack=UBLOX_SOS_NACK):
      cloudlog.info("Done storing almanac")
    else:
      cloudlog.error("Error storing almanac")
  except TimeoutError:
    pass

def init_baudrate(pigeon: TTYPigeon):
  # ublox default setting on startup is 9600 baudrate
  pigeon.set_baud(9600)

  # $PUBX,41,1,0007,0003,460800,0*15\r\n
  pigeon.send(b"\x24\x50\x55\x42\x58\x2C\x34\x31\x2C\x31\x2C\x30\x30\x30\x37\x2C\x30\x30\x30\x33\x2C\x34\x36\x30\x38\x30\x30\x2C\x30\x2A\x31\x35\x0D\x0A")
  time.sleep(0.1)
  pigeon.set_baud(460800)


def send_position(pigeon: TTYPigeon) -> None:
  if not (position := Params().get("LastGPSPosition")):
    return

  with log.Event.from_bytes(position) as evt:
    gps = evt.gpsLocationExternal
    if datetime.now(UTC).timestamp() - gps.unixTimestampMillis / 1000 > 7 * 24 * 3600:
      return
    cloudlog.warning("Sending last position to ublox")

    # UBX-MGA-INI-POS_LLH
    msg = add_ubx_checksum(b"\xB5\x62\x13\x40\x14\x00" + struct.pack("<BB2xiiiI",
      0x01, 0x00,
      round(gps.latitude * 1e7),
      round(gps.longitude * 1e7),
      round(gps.altitude * 100),
      100_000 * 100,
    ))
  pigeon.send_with_ack(msg, ack=UBLOX_ASSIST_ACK)


def init_pigeon(pigeon: TTYPigeon) -> bool:
  gnss_cfg = load_gnss_config()
  # try initializing a few times
  for _ in range(10):
    try:

      # setup port config (enable UBX + RTCM3 input on UART1 for NEO-M8P hardware RTK)
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x14\x00\x03\xFF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x01\x00\x00\x00\x00\x00\x1E\x7F")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x14\x00\x00\xFF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x19\x35")
      pigeon.send_with_ack(build_cfg_prt_uart1(460800, enable_rtcm3_in=True))
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x14\x00\x04\xFF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x1D\x85")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x00\x00\x06\x18")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x01\x00\x01\x08\x22")
      pigeon.send_with_ack(b"\xb5\x62\x06\x00\x01\x00\x03\x0A\x24")

      # UBX-CFG-RATE (0x06 0x08)
      pigeon.send_with_ack(b"\xB5\x62\x06\x08\x06\x00\x64\x00\x01\x00\x00\x00\x79\x10")

      # UBX-CFG-NAV5 (0x06 0x24): automotive model + proper elevation mask (fixes minElev=0 multipath bug)
      pigeon.send_with_ack(build_cfg_nav5(dyn_model=4, fix_mode=3, min_elev_deg=gnss_cfg["min_elev_deg"]))

      # UBX-CFG-DGNSS (0x06 0x70): RTK Fixed with automatic Float/DGNSS/Standalone fallback on HPG
      try:
        if not pigeon.send_with_ack(build_cfg_dgnss(3)):
          cloudlog.warning("CFG-DGNSS NACKed (receiver may not support HPG RTK)")
      except TimeoutError:
        cloudlog.warning("CFG-DGNSS timed out (ignoring on non-HPG receiver)")

      # Optional UBX-CFG-GNSS constellation switch (e.g. gps_bds vs default gps_glo)
      cfg_gnss = build_cfg_gnss(gnss_cfg["constellation"])
      if cfg_gnss is not None:
        pigeon.send_with_ack(cfg_gnss)
        time.sleep(0.5)

      # UBX-CFG-ODO (0x06 0x1E)
      pigeon.send_with_ack(b"\xB5\x62\x06\x1E\x14\x00\x00\x00\x00\x00\x01\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x3C\x37")
      pigeon.send_with_ack(b"\xB5\x62\x06\x39\x08\x00\xFF\xAD\x62\xAD\x1E\x63\x00\x00\x83\x0C")
      pigeon.send_with_ack(b"\xB5\x62\x06\x23\x28\x00\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x56\x24")

      # UBX-CFG-NAV5 (0x06 0x24)
      pigeon.send_with_ack(b"\xB5\x62\x06\x24\x00\x00\x2A\x84")
      pigeon.send_with_ack(b"\xB5\x62\x06\x23\x00\x00\x29\x81")
      pigeon.send_with_ack(b"\xB5\x62\x06\x1E\x00\x00\x24\x72")
      pigeon.send_with_ack(b"\xB5\x62\x06\x39\x00\x00\x3F\xC3")

      # UBX-CFG-MSG (set message rate)
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x01\x07\x01\x13\x51")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x02\x15\x01\x22\x70")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x02\x13\x01\x20\x6C")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x0A\x09\x01\x1E\x70")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x0A\x0B\x01\x20\x74")
      pigeon.send_with_ack(b"\xB5\x62\x06\x01\x03\x00\x01\x35\x01\x41\xAD")
      cloudlog.debug("pigeon configured")

      # try restoring almanac backup
      pigeon.send(b"\xB5\x62\x09\x14\x00\x00\x1D\x60")
      restore_status = pigeon.wait_for_backup_restore_status()
      if restore_status == 2:
        cloudlog.warning("almanac backup restored")
      elif restore_status == 3:
        cloudlog.warning("no almanac backup found")
      else:
        cloudlog.error(f"failed to restore almanac backup, status: {restore_status}")

      cloudlog.warning(f"Pigeon GPS on! (constellation={gnss_cfg['constellation']}, minElev={gnss_cfg['min_elev_deg']}deg, rtcm3_in=True)")
      break
    except TimeoutError:
      cloudlog.warning("Initialization failed, trying again!")
  else:
    cloudlog.warning("Failed to initialize pigeon")
    return False
  return True

_active_ntrip_client: NtripRtcmClient | None = None

def deinitialize_and_exit(pigeon: TTYPigeon | None):
  if _active_ntrip_client is not None:
    _active_ntrip_client.stop(timeout=1.0)
  if pigeon is not None:
    # controlled GNSS stop
    pigeon.send(b"\xB5\x62\x06\x04\x04\x00\x00\x00\x08\x00\x16\x74")

  # turn off power and exit cleanly
  set_power(False)
  sys.exit(0)

def _load_initial_gps_pos() -> tuple[float, float, float] | None:
  try:
    pos_bytes = Params().get("LastGPSPosition")
    if not pos_bytes:
      return None
    with log.Event.from_bytes(pos_bytes) as evt:
      gps = evt.gpsLocationExternal
      if math.isfinite(gps.latitude) and math.isfinite(gps.longitude) and (abs(gps.latitude) > 1e-4 or abs(gps.longitude) > 1e-4):
        alt = float(gps.altitude) if math.isfinite(gps.altitude) else 0.0
        return float(gps.latitude), float(gps.longitude), alt
  except Exception:
    pass
  return None

def init(pigeon: TTYPigeon) -> None:
  # register exit handler
  signal.signal(signal.SIGINT, lambda sig, frame: deinitialize_and_exit(pigeon))

  # power cycle ublox
  set_power(False)
  time.sleep(0.1)
  set_power(True)
  time.sleep(0.5)

  init_baudrate(pigeon)
  init_pigeon(pigeon)

  if system_time_valid():
    try:
      send_time(pigeon)
      send_position(pigeon)
    except Exception:
      cloudlog.exception("failed to send time and position to ublox")

def run_receiving(duration: int = 0):
  global _active_ntrip_client
  pm = messaging.PubMaster(['ubloxRaw'])

  pigeon = TTYPigeon()
  init(pigeon)

  start_time = time.monotonic()
  last_almanac_save = time.monotonic()
  assist_lock = threading.Lock()
  assist_pending: list[bytes] | None = None
  cached_assist_messages: list[bytes] | None = None
  net_online = True
  net_state_seen = False

  ntrip_cfg = load_ntrip_config()
  ntrip_client: NtripRtcmClient | None = None
  if ntrip_cfg is not None:
    ntrip_client = NtripRtcmClient(
      ntrip_cfg,
      initial_position=_load_initial_gps_pos(),
      network_ready_fn=lambda: (not net_state_seen) or net_online,
    )
    _active_ntrip_client = ntrip_client
    ntrip_client.start()

  stop_bg = threading.Event()

  def network_and_assist_worker() -> None:
    nonlocal assist_pending, cached_assist_messages, net_online, net_state_seen
    sm = messaging.SubMaster(['deviceState', 'gpsLocationExternal'])
    last_assist_t = -math.inf
    last_retry_t = -math.inf
    while not stop_bg.is_set():
      sm.update(500)
      if sm.alive['deviceState']:
        net_state_seen = True
        net_online = sm['deviceState'].networkType != log.DeviceState.NetworkType.none
      if ntrip_client is not None and sm.updated['gpsLocationExternal'] and sm.valid['gpsLocationExternal']:
        gps = sm['gpsLocationExternal']
        if gps.hasFix and math.isfinite(gps.latitude) and math.isfinite(gps.longitude):
          ntrip_client.update_position(gps.latitude, gps.longitude, gps.altitude)

      now_bg = time.monotonic()
      need_assist = (cached_assist_messages is None) or ((now_bg - last_assist_t) >= 2 * 3600)
      if need_assist and (now_bg - last_retry_t) >= 10.0:
        if system_time_valid() and ((not net_state_seen) or net_online):
          last_retry_t = now_bg
          try:
            msgs = get_assistnow_messages()
            with assist_lock:
              cached_assist_messages = msgs
              assist_pending = list(msgs)
            last_assist_t = now_bg
          except Exception:
            cloudlog.warning("failed to get AssistNow messages")

  bg_thread = threading.Thread(target=network_and_assist_worker, daemon=True)
  bg_thread.start()

  try:
    while (duration == 0) or (time.monotonic() - start_time < duration):
      msgs_to_send = None
      with assist_lock:
        if assist_pending is not None:
          msgs_to_send = assist_pending
          assist_pending = None
      if msgs_to_send is not None:
        try:
          for msg in msgs_to_send:
            pigeon.send_with_ack(msg, ack=UBLOX_ASSIST_ACK)
          send_time(pigeon)
          cloudlog.warning("AssistNow messages sent")
        except Exception:
          cloudlog.warning("failed to send AssistNow messages")

      if ntrip_client is not None:
        for rtcm_frame in ntrip_client.pop_frames(4):
          pigeon.send(rtcm_frame)

      dat = pigeon.receive()
      if len(dat) > 0:
        if dat[0] == 0x00:
          cloudlog.warning("received invalid data from ublox, re-initing!")
          init(pigeon)
          with assist_lock:
            if cached_assist_messages is not None:
              assist_pending = list(cached_assist_messages)
          continue

        # send out to socket
        msg = messaging.new_message('ubloxRaw', len(dat), valid=True)
        msg.ubloxRaw = dat[:]
        pm.send('ubloxRaw', msg)

        # save almanac every 5 minutes
        if (time.monotonic() - last_almanac_save) > 60*5:
          save_almanac(pigeon)
          last_almanac_save = time.monotonic()
      else:
        # prevent locking up a CPU core if ublox disconnects
        time.sleep(0.001)
  finally:
    stop_bg.set()
    if ntrip_client is not None:
      ntrip_client.stop(timeout=1.5)
      if _active_ntrip_client is ntrip_client:
        _active_ntrip_client = None


def main():
  assert COMMA_HARDWARE, "unsupported hardware for pigeond"
  run_receiving()

if __name__ == "__main__":
  main()
