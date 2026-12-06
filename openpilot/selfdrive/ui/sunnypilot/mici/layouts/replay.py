"""Comma Four (mici) Route Record & Replay Settings Panel."""
from __future__ import annotations

import pyray as rl

from openpilot.selfdrive.ui.mici.widgets.button import BigButton, BigMultiToggle, BigToggle
from openpilot.selfdrive.ui.mici.widgets.dialog import BigConfirmationDialog, BigDialog
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import (
  REPLAY_MODES,
  REPLAY_NAME_PRESETS,
  delete_saved_route,
  list_saved_routes,
  load_replay_state,
  load_saved_route,
  save_replay_state,
)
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

    self._route_header = UnifiedLabel(tr("active route"), 42, max_width=max_width, text_color=header_color,
                                      font_weight=FontWeight.DISPLAY)
    self._route_text = UnifiedLabel("none recorded", 30, max_width=max_width, text_color=subheader_color,
                                    font_weight=FontWeight.ROMAN, scroll=True)
    self._status_header = UnifiedLabel(tr("status"), 42, max_width=max_width, text_color=header_color,
                                       font_weight=FontWeight.DISPLAY)
    self._status_text = UnifiedLabel("off", 30, max_width=max_width, text_color=subheader_color,
                                     font_weight=FontWeight.ROMAN, scroll=True)

  def set_info(self, route_label: str, status_label: str) -> None:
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
    self._last_save_seq = -1
    self._last_selected_id = ""
    self._last_mode = ""
    self._last_rec = None
    self._last_auto_cal = None

    self.status_info = ReplayStatusInfo()

    self.record_btn = BigButton(tr("start record"), value="home -> work")
    self.record_btn.set_click_callback(self._toggle_record)

    self.mode_toggle = BigMultiToggle(
      tr("replay mode"),
      list(REPLAY_MODES),
      select_callback=self._on_mode_selected,
      description=tr("off: disabled. shadow: HUD ribbon & logging only (zero steering). "
                     "blinker: turns along recorded route when blinker confirms. "
                     "auto: executes recorded route turns automatically."),
    )

    self.select_route_btn = BigButton(tr("select route"), value="none")
    self.select_route_btn.set_click_callback(self._show_routes)

    self.preset_btn = BigButton(tr("route label"), value="home -> work")
    self.preset_btn.set_click_callback(self._show_presets)

    self.auto_cal_toggle = BigToggle(
      tr("auto-calibrate"),
      value="camera + gps",
      initial_state=True,
      toggle_callback=self._on_auto_cal_toggled,
      description=tr("Automatically refines turn anchors, vision scenes, and SE(2) map geometry "
                     "across repeated clean drives on the selected route."),
    )

    self.delete_btn = BigButton(tr("delete route"), value="")
    self.delete_btn.set_click_callback(self._confirm_delete)

    self._scroller.add_widgets([
      self.status_info,
      self.record_btn,
      self.mode_toggle,
      self.select_route_btn,
      self.preset_btn,
      self.auto_cal_toggle,
      self.delete_btn,
    ])
    self._sync_ui_from_disk(force=True)

  def _sync_ui_from_disk(self, *, force: bool = False) -> None:
    st = load_replay_state()
    mode = str(st["mode"])
    rec = bool(st["recording"])
    rec_name = str(st["recording_name"])
    sel_id = str(st["selected_route_id"])
    seq = int(st["save_seq"])
    auto_cal = bool(st.get("auto_calibrate", True))

    if not force and (mode, rec, rec_name, sel_id, seq, auto_cal) == (
        self._last_mode, self._last_rec, self.preset_btn.get_value(), self._last_selected_id,
        self._last_save_seq, self._last_auto_cal):
      return

    self._last_mode = mode
    self._last_rec = rec
    self._last_selected_id = sel_id
    self._last_save_seq = seq
    self._last_auto_cal = auto_cal

    self.record_btn.set_text(tr("stop record") if rec else tr("start record"))
    self.record_btn.set_value(f"recording: {rec_name}" if rec else rec_name)
    self.preset_btn.set_value(rec_name)
    self.auto_cal_toggle.set_checked(auto_cal)
    if self.mode_toggle.get_value() != mode and mode in REPLAY_MODES:
      self.mode_toggle.set_value(mode)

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

    status_str = "recording gp+se2..." if rec else f"mode: {mode}"
    self.status_info.set_info(route_str, status_str)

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

  def _on_auto_cal_toggled(self, checked: bool):
    st = load_replay_state()
    st["auto_calibrate"] = bool(checked)
    save_replay_state(st)
    self._sync_ui_from_disk(force=True)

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
        if not cur["selected_route_id"]:
          cur["mode"] = "off"
        save_replay_state(cur)
      self._sync_ui_from_disk(force=True)

    gui_app.push_widget(BigConfirmationDialog(f"{tr('slide to')}\n{tr('delete route')}", icon, _do_delete, red=True))
