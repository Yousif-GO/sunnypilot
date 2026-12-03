from datetime import datetime, UTC
import json
from pathlib import Path
import socket
import struct
import tempfile
import threading
import unittest

from openpilot.system.ubloxd.ntrip_client import (
  NtripConfig,
  NtripRtcmClient,
  Rtcm3Framer,
  format_gpgga,
  load_ntrip_config,
  rtcm3_crc24q,
)
from openpilot.system.ubloxd.pigeond import (
  add_ubx_checksum,
  build_cfg_dgnss,
  build_cfg_gnss,
  build_cfg_nav5,
  build_cfg_prt_uart1,
  load_gnss_config,
)


def make_rtcm3_frame(msg_type: int, extra_payload: bytes = b"") -> bytes:
  """Build a valid CRC-24Q-protected RTCM3 frame for testing."""
  hdr12 = ((msg_type & 0xFFF) << 4)
  payload = bytes([(hdr12 >> 8) & 0xFF, hdr12 & 0xFF]) + extra_payload
  length = len(payload)
  head = bytes([0xD3, (length >> 8) & 0x03, length & 0xFF]) + payload
  crc = rtcm3_crc24q(head)
  return head + bytes([(crc >> 16) & 0xFF, (crc >> 8) & 0xFF, crc & 0xFF])


def _ubx_checksum_valid(msg: bytes) -> bool:
  if len(msg) < 8 or msg[:2] != b"\xb5\x62":
    return False
  return add_ubx_checksum(msg[:-2]) == msg


class TestNtripAndUbloxConfig(unittest.TestCase):
  def test_rtcm3_crc24q_and_framer_split_garbage_and_corruption(self):
    f1005 = make_rtcm3_frame(1005, b"\x01\x02\x03\x04\x05\x06\x07\x08")
    f1074 = make_rtcm3_frame(1074, bytes(range(12)))

    framer = Rtcm3Framer()
    # Prepend noise including false 0xD3 sync bytes and corrupt copy of f1005
    corrupt = bytearray(f1005)
    corrupt[5] ^= 0x01
    stream = b"NOISE\xd3\xff\x01XYZ" + bytes(corrupt) + f1005[:7]

    self.assertEqual(framer.feed(stream), [], "Corrupt frame must be rejected and partial buffered")
    parsed = framer.feed(f1005[7:] + b"\x00\x11" + f1074)
    self.assertEqual(len(parsed), 2)
    self.assertEqual(parsed[0][0], 1005)
    self.assertEqual(parsed[0][1], f1005)
    self.assertEqual(parsed[1][0], 1074)
    self.assertEqual(parsed[1][1], f1074)

  def test_format_gpgga_muscat_and_xor_checksum(self):
    dt = datetime(2026, 12, 3, 14, 5, 9, 250000, tzinfo=UTC)
    gga = format_gpgga(23.5820, 58.1950, alt_m=42.3, utc_dt=dt, num_sv=16, hdop=0.8)
    s = gga.decode("ascii")
    self.assertTrue(s.startswith("$GPGGA,140509.25,2334.9200,N,05811.7000,E,1,16,0.8,42.3,M,0.0,M,,*"))
    self.assertTrue(s.endswith("\r\n"))

    body, csum_hex = s[1:-2].split("*")
    calc = 0
    for ch in body:
      calc ^= ord(ch)
    self.assertEqual(f"{calc:02X}", csum_hex)

  def test_load_ntrip_and_gnss_config(self):
    with tempfile.TemporaryDirectory() as td:
      p_ntrip = Path(td) / "ntrip_config.json"
      self.assertIsNone(load_ntrip_config(p_ntrip))

      p_ntrip.write_text(json.dumps({"enabled": False, "host": "h", "mountpoint": "m"}), encoding="utf-8")
      self.assertIsNone(load_ntrip_config(p_ntrip))

      p_ntrip.write_text(json.dumps({
        "enabled": True,
        "host": "omancorsnet.gov.om",
        "port": 2101,
        "mountpoint": "/MUSCAT_VRS_RTCM3",
        "username": "u",
        "password": "p",
        "ntrip_version": 2,
      }), encoding="utf-8")
      cfg = load_ntrip_config(p_ntrip)
      self.assertIsNotNone(cfg)
      self.assertEqual(cfg.mountpoint, "MUSCAT_VRS_RTCM3")
      self.assertEqual(cfg.port, 2101)
      self.assertEqual(cfg.ntrip_version, 2)

      p_gnss = Path(td) / "gnss_config.json"
      self.assertEqual(load_gnss_config(p_gnss), {"min_elev_deg": 10, "constellation": "gps_glo"})
      p_gnss.write_text(json.dumps({"min_elev_deg": 15, "constellation": "gps_bds"}), encoding="utf-8")
      self.assertEqual(load_gnss_config(p_gnss), {"min_elev_deg": 15, "constellation": "gps_bds"})

  def test_ntrip_client_v2_chunked_and_v1_fallback_streaming(self):
    f1005 = make_rtcm3_frame(1005, b"\xaa\xbb\xcc\xdd\xee\xff")
    f1074 = make_rtcm3_frame(1074, b"\x10\x20\x30\x40\x50\x60")

    for use_v2 in (True, False):
      observed_headers: list[str] = []
      observed_gga: list[bytes] = []
      srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
      srv.bind(("127.0.0.1", 0))
      srv.listen(2)
      port = srv.getsockname()[1]

      def _serve():
        try:
          conn, _ = srv.accept()
        except OSError:
          return
        with conn:
          conn.settimeout(2.0)
          req = conn.recv(4096).decode("ascii", "replace")
          observed_headers.append(req)
          if use_v2:
            payload = f1005 + f1074
            chunk = f"{len(payload):X}\r\n".encode("ascii") + payload + b"\r\n"
            conn.sendall(
              b"HTTP/1.1 200 OK\r\n"
              b"Ntrip-Version: Ntrip/2.0\r\n"
              b"Transfer-Encoding: chunked\r\n\r\n" + chunk
            )
          else:
            conn.sendall(b"ICY 200 OK\r\n" + f1005)
            # Capture GGA sent by v1 client on socket
            try:
              observed_gga.append(conn.recv(1024))
            except OSError:
              pass
            conn.sendall(f1074)
          # Hold briefly so client pops frames cleanly before EOF
          threading.Event().wait(0.25)

      t = threading.Thread(target=_serve, daemon=True)
      t.start()

      cfg = NtripConfig(
        enabled=True,
        host="127.0.0.1",
        port=port,
        mountpoint="VRS_TEST",
        username="user1",
        password="secret",
        ntrip_version=2 if use_v2 else 1,
        send_gga=True,
        gga_period_s=1.0,
      )
      client = NtripRtcmClient(cfg, initial_position=(23.5820, 58.1950, 12.0))
      client.start()
      try:
        got: list[bytes] = []
        deadline = threading.Event()
        for _ in range(40):
          got.extend(client.pop_frames(4))
          if len(got) >= 2:
            break
          deadline.wait(0.05)

        self.assertEqual(got, [f1005, f1074], f"Failed RTCM3 delivery in use_v2={use_v2} mode")
        self.assertEqual(client.frames_received, 2)
        self.assertEqual(client.last_msg_types, (1005, 1074))
        self.assertIn("Authorization: Basic dXNlcjE6c2VjcmV0", observed_headers[0])
        if use_v2:
          self.assertIn("Ntrip-GGA: $GPGGA,", observed_headers[0])
        else:
          self.assertTrue(observed_gga and observed_gga[0].startswith(b"$GPGGA,"))
      finally:
        client.stop(timeout=1.0)
        srv.close()
        t.join(timeout=1.0)

  def test_ubx_packet_builders_and_checksums(self):
    # Legacy UART1 without RTCM3 must match original pigeond bytes identically
    legacy = b"\xb5\x62\x06\x00\x14\x00\x01\x00\x00\x00\xC0\x08\x00\x00\x00\x08\x07\x00\x01\x00\x01\x00\x00\x00\x00\x00\xF4\x80"
    self.assertEqual(build_cfg_prt_uart1(460800, enable_rtcm3_in=False), legacy)

    # UART1 with RTCM3 enabled: inProtoMask == 0x0021
    prt = build_cfg_prt_uart1(460800, enable_rtcm3_in=True)
    self.assertTrue(_ubx_checksum_valid(prt))
    self.assertEqual(prt[2:6], b"\x06\x00\x14\x00")
    _, _, _, _, baud, in_mask, out_mask, _, _ = struct.unpack("<BBHIIHHHH", prt[6:-2])
    self.assertEqual(baud, 460800)
    self.assertEqual(in_mask, 0x0021)
    self.assertEqual(out_mask, 0x0001)

    # CFG-NAV5: dynModel=4 (Automotive), fixMode=3, minElev=10 deg
    nav5 = build_cfg_nav5(dyn_model=4, fix_mode=3, min_elev_deg=10)
    self.assertTrue(_ubx_checksum_valid(nav5))
    self.assertEqual(nav5[2:6], b"\x06\x24\x24\x00")
    mask, dyn, fix, _, _, min_el = struct.unpack("<HBBiIb", nav5[6:19])
    self.assertEqual((mask, dyn, fix, min_el), (0x0007, 4, 3, 10))

    # CFG-DGNSS: mode=3 (RTK Fixed)
    dgnss = build_cfg_dgnss(3)
    self.assertTrue(_ubx_checksum_valid(dgnss))
    self.assertEqual(dgnss[2:6], b"\x06\x70\x04\x00")
    self.assertEqual(dgnss[6], 3)

    # CFG-GNSS: None for default gps_glo, valid 36B payload for gps_bds (BDS on, GLO off)
    self.assertIsNone(build_cfg_gnss("gps_glo"))
    gnss_bds = build_cfg_gnss("gps_bds")
    self.assertIsNotNone(gnss_bds)
    self.assertTrue(_ubx_checksum_valid(gnss_bds))
    self.assertEqual(gnss_bds[2:6], b"\x06\x3e\x24\x00")
    _, n_hw, n_use, n_blk = struct.unpack("<BBBB", gnss_bds[6:10])
    self.assertEqual((n_hw, n_use, n_blk), (28, 28, 4))
    blocks = {struct.unpack("<BBBBI", gnss_bds[10 + 8 * i:18 + 8 * i])[0]: struct.unpack("<BBBBI", gnss_bds[10 + 8 * i:18 + 8 * i])[4] for i in range(4)}
    self.assertEqual(blocks[0] & 1, 1)  # GPS enabled
    self.assertEqual(blocks[3] & 1, 1)  # BeiDou enabled
    self.assertEqual(blocks[5] & 1, 1)  # QZSS enabled
    self.assertEqual(blocks[6] & 1, 0)  # GLONASS disabled


if __name__ == "__main__":
  unittest.main()
