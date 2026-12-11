"""Comma Four (mici) Route Record & Replay Settings Panel."""
from __future__ import annotations

import time

import pyray as rl

from openpilot.selfdrive.ui.mici.widgets.button import BigButton, BigMultiToggle, BigToggle
from openpilot.selfdrive.ui.mici.widgets.dialog import BigConfirmationDialog, BigDialog
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import (
  REPLAY_MODES,
  REPLAY_NAME_PRESETS,
  REPLAY_SOURCE_MODES,
  delete_saved_route,
  list_saved_routes,
  load_replay_state,
  load_saved_route,
  save_replay_state,
)
from openpilot.sunnypilot.selfdrive.controls.lib.turn_bank import TurnBankStore
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.label import UnifiedLabel
from openpilot.system.ui.widgets.scroller import NavScroller


class ReplayStatusInfo(Widget):
  def __init__(self):
    super().__init__()
    self.set_rect(rl.Rectangle(0, 0, 380, 180))

    header_color = rl.Color(255, 255, 255, int(255 * 0.9))
    subheader_color = rl.Color(255, 255, 255, int(255 * 0.9 * 0.65))
    max_width = int(self._rect.width - 20)

    self._route_header = UnifiedLabel(tr("turn bank"), 42, max_width=max_width, text_color=header_color,
                                      font_weight=FontWeight.DISPLAY)
    self._route_text = UnifiedLabel("0 turns · 0 cells", 30, max_width=max_width, text_color=subheader_color,
                                    font_weight=FontWeight.ROMAN, scroll=True)
    self._status_header = UnifiedLabel(tr("status"), 42, max_width=max_width, text_color=header_color,
                                       font_weight=FontWeight.DISPLAY)
    self._status_text = UnifiedLabel("off", 30, max_width=max_width, text_color=subheader_color,
                                     font_weight=FontWeight.ROMAN, scroll=True)

  def set_info(self, route_label: str, status_label: str, *, header: str | None = None) -> None:
    if header is not None:
      self._route_header.set_text(header.lower())
    self._route_text.set_text(route_label.lower())
    self._status_text.set_text(status_label.lower())

  def _render(self, _):
    self._route_header.set_position(self._rect.x + 20, self._rect.y - 6)
    self._route_header.render()

    self._route_text.set_position(self._rect.x + 20, self._rect.y + 42)
    self._route_text.render()

    self._status_header.set_position(self._rect.x + 20, self._rect.y + 88)
    self._status_header.render()

    self._status_text.set_position(self._rect.x + 20, self._rect.y + 136)
    self._status_text.render()


class ReplayLayoutMici(NavScroller):
  def __init__(self):
    super().__init__()
    self.focused_widget = None
    self._bank_store = TurnBankStore(auto_migrate=False)
    self._last_bank_poll_t = -10.0
    self._last_bank_gen = -1
    self._last_save_seq = -1
    self._last_selected_id = ""
    self._last_mode = ""
    self._last_source_mode = ""
    self._last_rec = None
    self._last_auto_cal = None
    self._last_auto_learn = None

    self.status_info = ReplayStatusInfo()

    self.mode_toggle = BigMultiToggle(
      tr("replay mode"),
      list(REPLAY_MODES),
      select_callback=self._on_mode_selected,
      description=tr(
        "off: disabled. shadow: HUD ribbon & logging only (zero steering). "
        + "blinker: turns automatically when your blinker confirms. "
        + "auto: executes unambiguous 2+ pass turns automatically."
      ),
    )

    self.source_toggle = BigMultiToggle(
      tr("replay source"),
      list(REPLAY_SOURCE_MODES),
      select_callback=self._on_source_selected,
      description=tr(
        "bank: global street-indexed Turn Bank (auto-populates right & left turns on any driven street). "
        + "route: replay a single manually recorded commute route."
      ),
    )

    self.auto_learn_toggle = BigToggle(
      tr("auto-learn turns"),
      value="always on",
      initial_state=True,
      toggle_callback=self._on_auto_learn_toggled,
      description=tr(
        "Passively learns every clean manual turn and mid-turn steering correction into the Turn Bank "
        + "without pressing start or stop."
      ),
    )

    self.rollback_btn = BigButton(tr("rollback last"), value="none")
    self.rollback_btn.set_click_callback(self._confirm_rollback)

    self.clear_bank_btn = BigButton(tr("clear bank"), value="0 turns")
    self.clear_bank_btn.set_click_callback(self._confirm_clear_bank)

    self.record_btn = BigButton(tr("start record"), value="home -> work")
    self.record_btn.set_click_callback(self._toggle_record)

    self.select_route_btn = BigButton(tr("select route"), value="none")
    self.select_route_btn.set_click_callback(self._show_routes)

    self.preset_btn = BigButton(tr("route label"), value="home -> work")
    self.preset_btn.set_click_callback(self._show_presets)

    self.auto_cal_toggle = BigToggle(
      tr("auto-calibrate"),
      value="camera + gps",
      initial_state=True,
      toggle_callback=self._on_auto_cal_toggled,
      description=tr(
        "Automatically refines turn anchors, vision scenes, and SE(2) map geometry "
        + "across repeated clean drives."
      ),
    )

    self.delete_btn = BigButton(tr("delete route"), value="")
    self.delete_btn.set_click_callback(self._confirm_delete)

    self._scroller.add_widgets([
      self.status_info,
      self.mode_toggle,
      self.source_toggle,
      self.auto_learn_toggle,
      self.rollback_btn,
      self.clear_bank_btn,
      self.record_btn,
      self.select_route_btn,
      self.preset_btn,
      self.auto_cal_toggle,
      self.delete_btn,
    ])
    self._sync_ui_from_disk(force=True)

  def _sync_ui_from_disk(self, *, force: bool = False) -> None:
    st = load_replay_state()
    mode = str(st["mode"])
    source_mode = str(st.get("source_mode", "bank"))
    rec = bool(st["recording"])
    rec_name = str(st["recording_name"])
    sel_id = str(st["selected_route_id"])
    seq = int(st["save_seq"])
    auto_cal = bool(st.get("auto_calibrate", True))
    auto_learn = bool(st.get("auto_learn", True))

    now = time.monotonic()
    bank_stats = None
    if force or (now - self._last_bank_poll_t) >= 1.0:
      self._last_bank_poll_t = now
      bank_stats = self._bank_store.stats()
      bank_gen = int(bank_stats["generation"])
    else:
      bank_gen = self._last_bank_gen

    if not force and (mode, source_mode, rec, rec_name, sel_id, seq, auto_cal, auto_learn, bank_gen) == (
        self._last_mode, self._last_source_mode, self._last_rec, self.preset_btn.get_value(),
        self._last_selected_id, self._last_save_seq, self._last_auto_cal, self._last_auto_learn,
        self._last_bank_gen):
      return

    if bank_stats is None:
      bank_stats = self._bank_store.stats()
      bank_gen = int(bank_stats["generation"])

    self._last_mode = mode
    self._last_source_mode = source_mode
    self._last_rec = rec
    self._last_selected_id = sel_id
    self._last_save_seq = seq
    self._last_auto_cal = auto_cal
    self._last_auto_learn = auto_learn
    self._last_bank_gen = bank_gen

    self.record_btn.set_text(tr("stop record") if rec else tr("start record"))
    self.record_btn.set_value(f"recording: {rec_name}" if rec else rec_name)
    self.preset_btn.set_value(rec_name)
    self.auto_cal_toggle.set_checked(auto_cal)
    self.auto_learn_toggle.set_checked(auto_learn)
    self.auto_learn_toggle.set_value("always on" if auto_learn else "off")
    if self.mode_toggle.get_value() != mode and mode in REPLAY_MODES:
      self.mode_toggle.set_value(mode)
    if self.source_toggle.get_value() != source_mode and source_mode in REPLAY_SOURCE_MODES:
      self.source_toggle.set_value(source_mode)

    n_turns = int(bank_stats["turns"])
    n_cells = int(bank_stats["cells"])
    can_rb = bool(bank_stats["can_rollback"])
    self.rollback_btn.set_value("undo update" if can_rb else "none")
    self.rollback_btn.set_enabled(can_rb)
    self.clear_bank_btn.set_value(f"{n_turns} turns" if n_turns else "empty")
    self.clear_bank_btn.set_enabled(n_turns > 0)

    route = load_saved_route(sel_id) if sel_id else None
    if route is not None:
      km = route.total_distance_m / 1000.0
      cal_tag = f" · cal {route.cal_passes}x" if route.cal_passes > 1 else ""
      route_str = f"{route.name} ({km:.1f}km · {len(route.turns)}T{cal_tag})"
      self.select_route_btn.set_value(route.name)
      self.delete_btn.set_value(route.name)
      self.delete_btn.set_enabled(True)
    else:
      saved = list_saved_routes()
      route_str = f"none ({len(saved)} saved)" if saved else "none recorded"
      self.select_route_btn.set_value(f"{len(saved)} saved" if saved else "none")
      self.delete_btn.set_value("none")
      self.delete_btn.set_enabled(False)

    if source_mode == "bank":
      header_str = tr("turn bank")
      primary_str = f"{n_turns} turns · {n_cells} cells"
      learn_tag = "learn on" if auto_learn else "learn off"
      status_str = "recording gp+se2..." if rec else f"mode: {mode} · {learn_tag}"
    else:
      header_str = tr("active route")
      primary_str = route_str
      status_str = "recording gp+se2..." if rec else f"mode: {mode}"
    self.status_info.set_info(primary_str, status_str, header=header_str)

  def _update_state(self):
    super()._update_state()
    self._sync_ui_from_disk()

  def _toggle_record(self):
    st = load_replay_state()
    st["recording"] = not bool(st["recording"])
    save_replay_state(st)
    self._sync_ui_from_disk(force=True)

  def _on_mode_selected(self, mode: str):
    st = load_replay_state()
    st["mode"] = mode if mode in REPLAY_MODES else "off"
    save_replay_state(st)
    self._sync_ui_from_disk(force=True)

  def _on_source_selected(self, source_mode: str):
    st = load_replay_state()
    st["source_mode"] = source_mode if source_mode in REPLAY_SOURCE_MODES else "bank"
    save_replay_state(st)
    self._sync_ui_from_disk(force=True)

  def _on_auto_learn_toggled(self, checked: bool):
    st = load_replay_state()
    st["auto_learn"] = bool(checked)
    save_replay_state(st)
    self._sync_ui_from_disk(force=True)

  def _on_auto_cal_toggled(self, checked: bool):
    st = load_replay_state()
    st["auto_calibrate"] = bool(checked)
    save_replay_state(st)
    self._sync_ui_from_disk(force=True)

  def _confirm_rollback(self):
    if not self._bank_store.stats().get("can_rollback"):
      return
    icon = gui_app.texture("icons_mici/settings/device/reboot.png", 54, 64)

    def _do_rollback():
      self._bank_store.rollback_last()
      self._sync_ui_from_disk(force=True)

    gui_app.push_widget(BigConfirmationDialog(f"{tr('slide to')}\n{tr('rollback turn')}", icon, _do_rollback))

  def _confirm_clear_bank(self):
    if int(self._bank_store.stats().get("turns", 0)) <= 0:
      return
    icon = gui_app.texture("icons_mici/settings/network/new/trash.png", 54, 64)

    def _do_clear():
      self._bank_store.clear()
      self._sync_ui_from_disk(force=True)

    gui_app.push_widget(BigConfirmationDialog(f"{tr('slide to')}\n{tr('clear turn bank')}", icon, _do_clear, red=True))

  def _push_list(self, items):
    scroller = NavScroller()
    scroller._scroller.add_widgets(items)
    gui_app.push_widget(scroller)

  def _show_routes(self):
    routes = list_saved_routes()
    if not routes:
      gui_app.push_widget(BigDialog(
        title=tr("No routes yet"),
        description=tr("Tap 'start record', drive your Home -> Work commute, then tap 'stop record' to save it."),
      ))
      return
    btns = []
    for meta in routes:
      km = meta["total_distance_m"] / 1000.0
      cal_n = int(meta.get("cal_passes", 1))
      cal_str = f" · cal {cal_n}x" if cal_n > 1 else ""
      b = BigButton(meta["name"].lower(), value=f"{km:.2f} km · {meta['n_turns']} turns{cal_str}", scroll=True)
      b.set_click_callback(lambda rid=meta["route_id"]: self._select_route(rid))
      btns.append(b)
    self._push_list(btns)

  def _select_route(self, route_id: str):
    st = load_replay_state()
    st["selected_route_id"] = route_id
    save_replay_state(st)
    gui_app.pop_widgets_to(self)
    self._sync_ui_from_disk(force=True)

  def _show_presets(self):
    btns = []
    for preset in REPLAY_NAME_PRESETS:
      b = BigButton(preset)
      b.set_click_callback(lambda p=preset: self._select_preset(p))
      btns.append(b)
    self._push_list(btns)

  def _select_preset(self, preset: str):
    st = load_replay_state()
    st["recording_name"] = preset
    save_replay_state(st)
    gui_app.pop_widgets_to(self)
    self._sync_ui_from_disk(force=True)

  def _confirm_delete(self):
    st = load_replay_state()
    rid = str(st.get("selected_route_id", ""))
    if not rid:
      return
    icon = gui_app.texture("icons_mici/settings/network/new/trash.png", 54, 64)

    def _do_delete():
      delete_saved_route(rid)
      cur = load_replay_state()
      if cur.get("selected_route_id") == rid:
        remaining = list_saved_routes()
        cur["selected_route_id"] = remaining[0]["route_id"] if remaining else ""
        if not cur["selected_route_id"] and cur.get("source_mode") == "route":
          cur["mode"] = "off"
        save_replay_state(cur)
      self._sync_ui_from_disk(force=True)

    gui_app.push_widget(BigConfirmationDialog(f"{tr('slide to')}\n{tr('delete route')}", icon, _do_delete, red=True))
