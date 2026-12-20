//! Faceplate GUI for `Mixbox`
//!
//! Layout (`960 x 240`, scalable 4:1 1U faceplate):
//! - Symmetric matte-black left & right 1U rack ears with oval mounting cutouts
//!   and recessed Phillips chassis screws
//! - Power / Bypass chrome bat toggle switch + glowing blue jewel LED
//! - Linear Phase chrome bat toggle switch (`LIN` / `MIN`) + amber status LED
//! - Left large cream pointer knob (`2.42 kHz` cut, `0` to `-1.0 dB`, 11 graduated ticks)
//! - Center engraved nameplate ("Mixbox" / "BUS CONDITIONER" / "2-BAND EQ" + live AGC dB readout)
//! - Right large cream pointer knob (`5.14 kHz` high shelf, `0` to `+1.0 dB`, 11 graduated ticks)
//! - Right saturation & output triangle: small saturation blend knob (`SAT AMT`, `0%` to `100%`)
//!   centered above 4-position `TUBE SAT` rotary (`OFF` / `1` / `2` / `3`, with `OS 8x` / `HQ 16x`)
//!   and `OUT TRIM` (`-6` to `+6 dB`) + recessed stereo LED meter

use std::f32::consts::{FRAC_PI_2, PI};
use truce::prelude::*;
use truce_egui::EditorUi;

use crate::MixboxParams;
use crate::MixboxParamsParamId as P;
use crate::dsp::SaturationMode;

pub const EDITOR_WIDTH: u32 = 960;
pub const EDITOR_HEIGHT: u32 = 240;

// ============================================================================
// Color Palette — Matte Black Anodized Aluminum, Warm Ivory Bakelite, Chrome
// ============================================================================

const CHASSIS_EDGE: egui::Color32 = egui::Color32::from_rgb(8, 8, 10);
const PANEL_BG_TOP: egui::Color32 = egui::Color32::from_rgb(24, 24, 27);
const PANEL_BG_BOT: egui::Color32 = egui::Color32::from_rgb(13, 13, 16);
const RACK_EAR_BG: egui::Color32 = egui::Color32::from_rgb(18, 18, 21);
const BEVEL_LIGHT: egui::Color32 = egui::Color32::from_rgb(56, 56, 62);
const BEVEL_DARK: egui::Color32 = egui::Color32::from_rgb(5, 5, 7);
const SCREW_SLOT: egui::Color32 = egui::Color32::from_rgb(7, 7, 9);

const SILK_WHITE: egui::Color32 = egui::Color32::from_rgb(235, 232, 224);
const SILK_DIM: egui::Color32 = egui::Color32::from_rgb(166, 162, 152);
const SILK_FAINT: egui::Color32 = egui::Color32::from_rgb(112, 109, 102);
const ENGRAVED_GOLD: egui::Color32 = egui::Color32::from_rgb(224, 210, 176);

// Warm ivory/cream vintage bakelite pointer knob (Neumann v475-2c look)
const CREAM_BASE: egui::Color32 = egui::Color32::from_rgb(236, 222, 188);
const CREAM_HI: egui::Color32 = egui::Color32::from_rgb(252, 244, 222);
const CREAM_MID: egui::Color32 = egui::Color32::from_rgb(212, 195, 156);
const CREAM_SHADE: egui::Color32 = egui::Color32::from_rgb(148, 132, 98);
const CREAM_RIM: egui::Color32 = egui::Color32::from_rgb(96, 84, 60);
const POINTER_INK: egui::Color32 = egui::Color32::from_rgb(26, 22, 18);

// Chrome / brushed steel
const CHROME_HI: egui::Color32 = egui::Color32::from_rgb(238, 240, 244);
const CHROME_MID: egui::Color32 = egui::Color32::from_rgb(154, 158, 166);
const CHROME_DARK: egui::Color32 = egui::Color32::from_rgb(58, 60, 66);
const CHROME_NUT_EDGE: egui::Color32 = egui::Color32::from_rgb(30, 32, 36);

// Indicator LEDs
const LED_BLUE_ON: egui::Color32 = egui::Color32::from_rgb(95, 188, 255);
const LED_AMBER_ON: egui::Color32 = egui::Color32::from_rgb(255, 186, 72);
const LED_GREEN_ON: egui::Color32 = egui::Color32::from_rgb(108, 225, 136);
const LED_OFF: egui::Color32 = egui::Color32::from_rgb(36, 38, 42);
const LED_RED_CLIP: egui::Color32 = egui::Color32::from_rgb(238, 72, 62);

/// Drag sensitivity in normalized units per logical pixel.
const KNOB_DRAG_SENS: f32 = 0.0045;
const KNOB_FINE_MULT: f32 = 0.25;

#[derive(Default)]
pub struct MixboxUi {
    /// Remember which parameter is currently being dragged for clean gesture end.
    dragging_param: Option<P>,
    /// Accumulated pointer travel (scaled px) while dragging the stepped saturation rotary.
    sat_drag_accum: f32,
    /// Detent index at the start of a saturation rotary drag gesture.
    sat_drag_start_idx: usize,
}

impl EditorUi<MixboxParams> for MixboxUi {
    fn ui(&mut self, ui: &mut egui::Ui, state: &PluginContext<MixboxParams>) {
        // Fill the entire available viewport and scale proportionally from 960x240 base grid.
        let rect = ui.max_rect();
        if rect.width() <= 1.0 || rect.height() <= 1.0 {
            return;
        }
        let sx = rect.width() / (EDITOR_WIDTH as f32);
        let sy = rect.height() / (EDITOR_HEIGHT as f32);
        let s = sx.min(sy).max(1.0e-3);
        let ox = rect.left() + (rect.width() - (EDITOR_WIDTH as f32) * s) * 0.5;
        let oy = rect.top() + (rect.height() - (EDITOR_HEIGHT as f32) * s) * 0.5;
        let panel = egui::Rect::from_min_size(
            egui::pos2(ox, oy),
            egui::vec2((EDITOR_WIDTH as f32) * s, (EDITOR_HEIGHT as f32) * s),
        );

        let p = |x: f32, y: f32| egui::pos2(panel.left() + x * s, panel.top() + y * s);
        let r = |x: f32, y: f32, w: f32, h: f32| {
            egui::Rect::from_min_size(p(x, y), egui::vec2(w * s, h * s))
        };

        // 1. Matte black anodized 1U faceplate & symmetric rack ears
        {
            let painter = ui.painter();
            painter.rect_filled(rect, 0.0, CHASSIS_EDGE);
            draw_faceplate_chassis(painter, panel, s);
            draw_rack_ears(painter, &p, &r, s);
        }

        // 2. Left toggles: POWER (inverted Bypass) + LINEAR PHASE
        let is_bypassed = state.get_param(P::Bypass) >= 0.5;
        let power_on = !is_bypassed;
        let power_clicked = draw_chrome_toggle(
            ui,
            p(144.0, 120.0),
            s,
            "toggle_power",
            power_on,
            "ON",
            "PWR",
            Some((LED_BLUE_ON, egui::Color32::from_rgba_unmultiplied(70, 170, 255, 58))),
            "Master Power / Bypass",
        );
        if power_clicked {
            state.automate(P::Bypass, if is_bypassed { 0.0 } else { 1.0 });
        }

        let lin_phase = state.get_param(P::LinearPhase) >= 0.5;
        let lin_clicked = draw_chrome_toggle(
            ui,
            p(212.0, 120.0),
            s,
            "toggle_linphase",
            lin_phase,
            "LIN",
            "MIN",
            Some((LED_AMBER_ON, egui::Color32::from_rgba_unmultiplied(255, 175, 55, 58))),
            "Phase Mode: Linear Phase (adds slight latency) · Minimum Phase (zero latency)",
        );
        if lin_clicked {
            state.automate(P::LinearPhase, if lin_phase { 0.0 } else { 1.0 });
        }

        // Silkscreen switch section captions & engraved vertical section dividers
        {
            let painter = ui.painter();
            painter.text(
                p(144.0, 194.0),
                egui::Align2::CENTER_CENTER,
                "ACTIVE",
                egui::FontId::proportional(9.0 * s),
                SILK_DIM,
            );
            painter.text(
                p(212.0, 194.0),
                egui::Align2::CENTER_CENTER,
                "PHASE",
                egui::FontId::proportional(9.0 * s),
                SILK_DIM,
            );
            draw_section_divider(painter, p(252.0, 32.0), p(252.0, 208.0), s);
            draw_section_divider(painter, p(664.0, 32.0), p(664.0, 208.0), s);
        }

        // 3. Left Large Cream Pointer Knob: 2.42 kHz Cut (0.0 to -1.0 dB)
        // Visual 0.0 (left) = 0.00 dB neutral; clockwise deepens attenuation to -1.00 dB.
        let mid_norm = state.get_param(P::MidEqDb);
        let mid_cut_visual = 1.0 - mid_norm;
        let mid_plain = state.get_param_plain(P::MidEqDb);
        if let Some(new_vis) = self.draw_vintage_cream_knob(
            ui,
            state,
            P::MidEqDb,
            p(332.0, 120.0),
            37.0 * s,
            s,
            mid_cut_visual,
            0.0,
            11,
            &["0", "-.2", "-.4", "-.6", "-.8", "-1"],
            "2.42 kHz",
            &format_eq_readout(mid_plain),
            "Upper-Mid Cut (0.0 to -1.0 dB) · Double-click to reset",
        ) {
            state.set_param(P::MidEqDb, f64::from(1.0 - new_vis));
        }

        // 4. Center Engraved Nameplate + Live Auto-Gain Staging Readout & Toggle Button
        draw_center_nameplate(ui, &p, &r, s, state, power_on);

        // 5. Right Large Cream Pointer Knob: 5.14 kHz High Shelf (0.0 to +1.0 dB)
        let high_norm = state.get_param(P::HighEqDb);
        let high_plain = state.get_param_plain(P::HighEqDb);
        if let Some(new_vis) = self.draw_vintage_cream_knob(
            ui,
            state,
            P::HighEqDb,
            p(584.0, 120.0),
            37.0 * s,
            s,
            high_norm,
            0.0,
            11,
            &["0", "+.2", "+.4", "+.6", "+.8", "+1"],
            "5.14 kHz",
            &format_eq_readout(high_plain),
            "High-End Boost (0.0 to +1.0 dB) · Double-click to reset",
        ) {
            state.set_param(P::HighEqDb, f64::from(new_vis));
        }

        // 6. Right triangle formation: small `SAT AMT` apex above `TUBE SAT` (left) and `OUT TRIM` (right)
        let sat_mode = state.saturation.value();
        let sat_idx: usize = match sat_mode {
            SaturationMode::Off => 0,
            SaturationMode::Presence => 1,
            SaturationMode::Airy => 2,
            SaturationMode::Both => 3,
        };
        let sat_active = !matches!(sat_mode, SaturationMode::Off);

        let sat_amt_norm = state.get_param(P::SaturationAmount);
        let sat_amt_plain = state.get_param_plain(P::SaturationAmount);
        if let Some(new_amt) = self.draw_machined_knob(
            ui,
            state,
            P::SaturationAmount,
            p(759.0, 58.0),
            12.0 * s,
            s,
            sat_amt_norm,
            1.0,
            &["0", "50", "100"],
            false,
            "SAT AMT",
            &format_percent_readout(sat_amt_plain),
            "Saturation Blend Amount (0% to 100%) · Double-click for 100%",
            sat_active,
            true,
        ) {
            state.set_param(P::SaturationAmount, f64::from(new_amt));
        }

        self.draw_four_way_rotary(
            ui,
            state,
            P::Saturation,
            p(714.0, 134.0),
            19.0 * s,
            s,
            sat_idx,
            ["OFF", "1", "2", "3"],
            "TUBE SAT",
            "Saturation (Drag, Click, or Scroll · Double-click for Off): Off · 1 Presence · 2 Airy · 3 Both",
        );

        // Compact HQ 16x / 8x oversampling push-button tucked cleanly beneath TUBE SAT
        draw_hq_oversample_button(ui, r(680.0, 195.0, 68.0, 19.0), s, state, power_on && sat_active);

        // 7. Right Output Trim Knob (-6.0 to +6.0 dB) + recessed stereo peak LED bar
        let trim_norm = state.get_param(P::OutTrimDb);
        let trim_plain = state.get_param_plain(P::OutTrimDb);
        if let Some(new_trim) = self.draw_machined_knob(
            ui,
            state,
            P::OutTrimDb,
            p(804.0, 134.0),
            19.5 * s,
            s,
            trim_norm,
            0.5,
            &["-6", "0", "+6"],
            true,
            "OUT TRIM",
            &format_trim_readout(trim_plain),
            "Output Volume Trim (-6.0 to +6.0 dB) · Double-click for 0.0 dB",
            true,
            false,
        ) {
            state.set_param(P::OutTrimDb, f64::from(new_trim));
        }

        let (tel_l, tel_r) = state.telemetry.out_peaks();
        let out_l = tel_l.max(state.get_meter(P::MeterL));
        let out_r = tel_r.max(state.get_meter(P::MeterR));
        draw_mini_led_meters(ui.painter(), r(840.0, 60.0, 15.0, 118.0), s, out_l, out_r, power_on);

        // Request continuous repaint for smooth meter ballistics & AGC readout
        ui.ctx().request_repaint();
    }
}

impl MixboxUi {
    /// Draw a large vintage Neumann v475-2c warm-cream pointer knob with graduated ticks.
    #[allow(clippy::too_many_arguments)]
    fn draw_vintage_cream_knob(
        &mut self,
        ui: &mut egui::Ui,
        state: &PluginContext<MixboxParams>,
        param: P,
        center: egui::Pos2,
        radius: f32,
        s: f32,
        visual_norm: f32,
        default_visual: f32,
        tick_count: usize,
        major_labels: &[&str],
        title: &str,
        readout: &str,
        tooltip: &str,
    ) -> Option<f32> {
        let hit = egui::Rect::from_center_size(
            center,
            egui::vec2(radius * 2.4, radius * 2.4),
        );
        let id = ui.make_persistent_id(("cream_knob", param as u32));
        let resp = ui
            .interact(hit, id, egui::Sense::click_and_drag())
            .on_hover_text(tooltip);

        let mut updated = None;
        if resp.double_clicked() {
            state.begin_edit(param);
            updated = Some(default_visual);
            state.end_edit(param);
        } else {
            if resp.drag_started() {
                self.dragging_param = Some(param);
                state.begin_edit(param);
            }
            if resp.dragged() {
                let delta_y = -resp.drag_delta().y;
                let fine = if ui.input(|i| i.modifiers.shift) {
                    KNOB_FINE_MULT
                } else {
                    1.0
                };
                if delta_y.abs() > 0.0 {
                    let next = (visual_norm + delta_y * KNOB_DRAG_SENS * fine / s).clamp(0.0, 1.0);
                    updated = Some(next);
                }
            }
            if resp.drag_stopped() && self.dragging_param == Some(param) {
                self.dragging_param = None;
                state.end_edit(param);
            }
        }

        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let step = if ui.input(|i| i.modifiers.shift) {
                    0.01
                } else {
                    0.05
                };
                let next = (visual_norm + scroll.signum() * step).clamp(0.0, 1.0);
                state.begin_edit(param);
                updated = Some(next);
                state.end_edit(param);
            }
        }

        let current_val = updated.unwrap_or(visual_norm);
        let painter = ui.painter();

        // Sweep: 135° (bottom-left) clockwise 270° to 45° (bottom-right)
        let start_angle = 135.0_f32.to_radians();
        let sweep = 270.0_f32.to_radians();

        // 1. Precision silkscreen scale ticks & numbered markings
        let tick_inner = radius + 6.0 * s;
        let tick_minor_outer = radius + 11.0 * s;
        let tick_major_outer = radius + 14.5 * s;
        let label_r = radius + 24.5 * s;

        for i in 0..tick_count {
            let t = (i as f32) / ((tick_count - 1) as f32);
            let ang = start_angle + t * sweep;
            let dir = egui::vec2(ang.cos(), ang.sin());
            let is_major = i % 2 == 0;
            let outer = if is_major {
                tick_major_outer
            } else {
                tick_minor_outer
            };
            let stroke_w = if is_major { 1.35 * s } else { 0.9 * s };
            let col = if is_major { SILK_WHITE } else { SILK_DIM };
            painter.line_segment(
                [center + dir * tick_inner, center + dir * outer],
                egui::Stroke::new(stroke_w, col),
            );

            if is_major {
                let lbl_idx = i / 2;
                if let Some(lbl) = major_labels.get(lbl_idx) {
                    painter.text(
                        center + dir * label_r,
                        egui::Align2::CENTER_CENTER,
                        *lbl,
                        egui::FontId::proportional(9.0 * s),
                        SILK_WHITE,
                    );
                }
            }
        }

        // 2. Soft drop shadow cast onto matte faceplate
        painter.circle_filled(
            center + egui::vec2(2.5 * s, 4.5 * s),
            radius * 1.04,
            egui::Color32::from_rgba_unmultiplied(0, 0, 0, 175),
        );

        // 3. Recessed skirt & outer chamfer
        painter.circle_filled(center, radius * 1.02, CREAM_RIM);
        painter.circle_filled(center, radius * 0.96, CREAM_SHADE);

        // 4. Sculpted cream bakelite cap (layered directional highlights)
        painter.circle_filled(center - egui::vec2(0.8 * s, 1.0 * s), radius * 0.88, CREAM_BASE);
        painter.circle_filled(center - egui::vec2(3.5 * s, 4.5 * s), radius * 0.60, CREAM_HI);
        painter.circle_filled(center + egui::vec2(1.4 * s, 1.8 * s), radius * 0.72, CREAM_MID);
        painter.circle_filled(center - egui::vec2(1.2 * s, 1.5 * s), radius * 0.70, CREAM_BASE);

        // Subtle fluted grip notches around perimeter
        let knob_angle = start_angle + current_val * sweep;
        for f in 0..8 {
            let fa = knob_angle + (f as f32) * (PI * 0.25) + 0.19;
            let fd = egui::vec2(fa.cos(), fa.sin());
            painter.line_segment(
                [center + fd * (radius * 0.76), center + fd * (radius * 0.96)],
                egui::Stroke::new(1.2 * s, egui::Color32::from_rgba_unmultiplied(78, 66, 44, 95)),
            );
        }

        // 5. Classic Neumann chicken-head / tapered cream pointer beak
        let dir = egui::vec2(knob_angle.cos(), knob_angle.sin());
        let perp = egui::vec2(-dir.y, dir.x);
        let tip = center + dir * (radius * 1.09);
        let base_l = center + dir * (radius * 0.18) + perp * (radius * 0.20);
        let base_r = center + dir * (radius * 0.18) - perp * (radius * 0.20);
        let tail = center - dir * (radius * 0.42);
        let tail_l = tail + perp * (radius * 0.13);
        let tail_r = tail - perp * (radius * 0.13);

        let sh = egui::vec2(1.6 * s, 2.2 * s);
        painter.add(egui::Shape::convex_polygon(
            vec![tip + sh, base_l + sh, tail_l + sh, tail_r + sh, base_r + sh],
            egui::Color32::from_rgba_unmultiplied(18, 14, 8, 125),
            egui::Stroke::NONE,
        ));
        painter.add(egui::Shape::convex_polygon(
            vec![tip, base_l, tail_l, tail_r, base_r],
            CREAM_HI,
            egui::Stroke::new(1.0 * s, CREAM_SHADE),
        ));
        painter.line_segment(
            [center + dir * (radius * 0.28), center + dir * (radius * 1.03)],
            egui::Stroke::new(2.2 * s, POINTER_INK),
        );
        painter.circle_filled(center, radius * 0.16, CREAM_MID);
        painter.circle_stroke(center, radius * 0.16, egui::Stroke::new(0.9 * s, CREAM_RIM));

        if resp.hovered() || resp.dragged() {
            painter.circle_stroke(
                center,
                radius * 1.06,
                egui::Stroke::new(1.2 * s, ENGRAVED_GOLD.linear_multiply(0.6)),
            );
        }

        // 6. Silkscreen title & crisp value readout below knob
        painter.text(
            egui::pos2(center.x, center.y + radius + 35.0 * s),
            egui::Align2::CENTER_CENTER,
            title,
            egui::FontId::proportional(11.5 * s),
            SILK_WHITE,
        );
        painter.text(
            egui::pos2(center.x, center.y + radius + 51.0 * s),
            egui::Align2::CENTER_CENTER,
            readout,
            egui::FontId::monospace(10.0 * s),
            ENGRAVED_GOLD,
        );

        updated
    }

    /// Draw a compact right-side machined aluminum knob (used for `SAT AMT` and `OUT TRIM`).
    #[allow(clippy::too_many_arguments)]
    fn draw_machined_knob(
        &mut self,
        ui: &mut egui::Ui,
        state: &PluginContext<MixboxParams>,
        param: P,
        center: egui::Pos2,
        radius: f32,
        s: f32,
        norm: f32,
        default_norm: f32,
        scale_labels: &[&str; 3],
        highlight_center: bool,
        title: &str,
        readout: &str,
        tooltip: &str,
        active: bool,
        compact: bool,
    ) -> Option<f32> {
        let hit = egui::Rect::from_center_size(
            center,
            egui::vec2(radius * 2.6, radius * 2.6),
        );
        let id = ui.make_persistent_id(("machined_knob", param as u32));
        let resp = ui
            .interact(hit, id, egui::Sense::click_and_drag())
            .on_hover_text(tooltip);

        let mut updated = None;
        if resp.double_clicked() {
            state.begin_edit(param);
            updated = Some(default_norm);
            state.end_edit(param);
        } else {
            if resp.drag_started() {
                self.dragging_param = Some(param);
                state.begin_edit(param);
            }
            if resp.dragged() {
                let dy = -resp.drag_delta().y;
                let fine = if ui.input(|i| i.modifiers.shift) {
                    KNOB_FINE_MULT
                } else {
                    1.0
                };
                if dy.abs() > 0.0 {
                    let next = (norm + dy * KNOB_DRAG_SENS * fine / s).clamp(0.0, 1.0);
                    updated = Some(next);
                }
            }
            if resp.drag_stopped() && self.dragging_param == Some(param) {
                self.dragging_param = None;
                state.end_edit(param);
            }
        }

        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let step = if ui.input(|i| i.modifiers.shift) {
                    0.005
                } else {
                    0.025
                };
                let next = (norm + scroll.signum() * step).clamp(0.0, 1.0);
                state.begin_edit(param);
                updated = Some(next);
                state.end_edit(param);
            }
        }

        let current = updated.unwrap_or(norm);
        let painter = ui.painter();

        let start_angle = 135.0_f32.to_radians();
        let sweep = 270.0_f32.to_radians();

        let tick_inner = radius + if compact { 2.5 * s } else { 3.5 * s };
        for i in 0..7 {
            let t = (i as f32) / 6.0;
            let ang = start_angle + t * sweep;
            let dir = egui::vec2(ang.cos(), ang.sin());
            let is_center = i == 3;
            let is_end = i == 0 || i == 6;
            let is_accent = if highlight_center { is_center } else { i == 6 };
            let outer = radius
                + if compact {
                    if is_center || is_end { 6.0 * s } else { 4.5 * s }
                } else if is_center || is_end {
                    9.0 * s
                } else {
                    6.8 * s
                };
            painter.line_segment(
                [center + dir * tick_inner, center + dir * outer],
                egui::Stroke::new(
                    if is_accent { 1.4 * s } else { 0.95 * s },
                    if is_accent && active { ENGRAVED_GOLD } else { SILK_DIM },
                ),
            );
        }
        let end_dx = if compact { 20.5 * s } else { 23.5 * s };
        let end_dy = if compact { 15.0 * s } else { 23.5 * s };
        let top_dy = if compact { radius + 11.5 * s } else { radius + 15.0 * s };
        let end_font = if compact { 7.5 * s } else { 8.2 * s };
        let top_font = if compact { 7.5 * s } else { 8.8 * s };
        painter.text(
            center + egui::vec2(-end_dx, end_dy),
            egui::Align2::CENTER_CENTER,
            scale_labels[0],
            egui::FontId::proportional(end_font),
            SILK_DIM,
        );
        painter.text(
            center + egui::vec2(0.0, -top_dy),
            egui::Align2::CENTER_CENTER,
            scale_labels[1],
            egui::FontId::proportional(top_font),
            if highlight_center && active { ENGRAVED_GOLD } else { SILK_DIM },
        );
        painter.text(
            center + egui::vec2(end_dx, end_dy),
            egui::Align2::CENTER_CENTER,
            scale_labels[2],
            egui::FontId::proportional(end_font),
            if !highlight_center && active { ENGRAVED_GOLD } else { SILK_DIM },
        );

        // Machined dark aluminum knob with chrome rim & ivory pointer
        painter.circle_filled(
            center + egui::vec2(1.8 * s, 3.0 * s),
            radius * 1.05,
            egui::Color32::from_rgba_unmultiplied(0, 0, 0, 165),
        );
        painter.circle_filled(center, radius, CHROME_DARK);
        painter.circle_stroke(center, radius, egui::Stroke::new(1.4 * s, CHROME_MID));
        painter.circle_filled(center, radius * 0.80, egui::Color32::from_rgb(28, 29, 33));
        painter.circle_filled(
            center - egui::vec2(1.0 * s, 1.2 * s),
            radius * 0.66,
            egui::Color32::from_rgb(40, 41, 46),
        );

        let ang = start_angle + current * sweep;
        let dir = egui::vec2(ang.cos(), ang.sin());
        let pointer_col = if active { CREAM_HI } else { SILK_DIM };
        painter.line_segment(
            [center + dir * (radius * 0.22), center + dir * (radius * 0.88)],
            egui::Stroke::new(2.2 * s, pointer_col),
        );

        if resp.hovered() || resp.dragged() {
            painter.circle_stroke(
                center,
                radius * 1.08,
                egui::Stroke::new(1.1 * s, ENGRAVED_GOLD.linear_multiply(0.6)),
            );
        }

        let (title_y, readout_y, title_font, readout_font) = if compact {
            (center.y + radius + 15.0 * s, center.y + radius + 25.5 * s, 8.5 * s, 8.2 * s)
        } else {
            (center.y + radius + 37.5 * s, center.y + radius + 51.5 * s, 9.5 * s, 9.0 * s)
        };
        painter.text(
            egui::pos2(center.x, title_y),
            egui::Align2::CENTER_CENTER,
            title,
            egui::FontId::proportional(title_font),
            if active { SILK_WHITE } else { SILK_DIM },
        );
        painter.text(
            egui::pos2(center.x, readout_y),
            egui::Align2::CENTER_CENTER,
            readout,
            egui::FontId::monospace(readout_font),
            if active { ENGRAVED_GOLD } else { SILK_FAINT },
        );

        updated
    }
}

// ============================================================================
// Faceplate Chassis, Rack Ears, Vintage Badges, Chrome Switches, Meters
// ============================================================================

fn draw_faceplate_chassis(painter: &egui::Painter, panel: egui::Rect, s: f32) {
    // Smooth matte-black anodized aluminum gradient
    let bands = 32;
    let bh = panel.height() / (bands as f32);
    for i in 0..bands {
        let t = (i as f32) / ((bands - 1) as f32);
        // Subtle matte highlight across upper third, deeper satin black at bottom
        let sheen = (1.0 - ((t - 0.25) * 2.1).powi(2)).max(0.0) * 5.0;
        let r = lerp_u8(PANEL_BG_TOP.r(), PANEL_BG_BOT.r(), t).saturating_add(sheen as u8);
        let g = lerp_u8(PANEL_BG_TOP.g(), PANEL_BG_BOT.g(), t).saturating_add(sheen as u8);
        let b = lerp_u8(PANEL_BG_TOP.b(), PANEL_BG_BOT.b(), t).saturating_add(sheen as u8);
        let band_rect = egui::Rect::from_min_size(
            egui::pos2(panel.left(), panel.top() + (i as f32) * bh),
            egui::vec2(panel.width(), bh + 1.0),
        );
        painter.rect_filled(band_rect, 0.0, egui::Color32::from_rgb(r, g, b));
    }

    // Whisper-subtle brushed metal micro-grain (properly unmultiplied low alpha!)
    let grain_col = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 5);
    let mut y = panel.top() + 3.0 * s;
    while y < panel.bottom() - 2.0 * s {
        painter.line_segment(
            [egui::pos2(panel.left() + 4.0 * s, y), egui::pos2(panel.right() - 4.0 * s, y)],
            egui::Stroke::new(0.75 * s, grain_col),
        );
        y += 4.0 * s;
    }

    // Top brushed aluminum chamfer lip & bottom shadow edge
    painter.line_segment(
        [panel.left_top() + egui::vec2(0.0, 1.0 * s), panel.right_top() + egui::vec2(0.0, 1.0 * s)],
        egui::Stroke::new(1.5 * s, BEVEL_LIGHT),
    );
    painter.line_segment(
        [panel.left_bottom() - egui::vec2(0.0, 1.5 * s), panel.right_bottom() - egui::vec2(0.0, 1.5 * s)],
        egui::Stroke::new(2.0 * s, BEVEL_DARK),
    );
    painter.rect_stroke(
        panel,
        2.0 * s,
        egui::Stroke::new(1.2 * s, egui::Color32::from_rgb(42, 42, 48)),
        egui::StrokeKind::Inside,
    );
}

fn draw_rack_ears(
    painter: &egui::Painter,
    p: &impl Fn(f32, f32) -> egui::Pos2,
    r: &impl Fn(f32, f32, f32, f32) -> egui::Rect,
    s: f32,
) {
    // Symmetric 92px left & right 1U rack ears
    let left_ear = r(0.0, 0.0, 92.0, 240.0);
    let right_ear = r(868.0, 0.0, 92.0, 240.0);
    painter.rect_filled(left_ear, 0.0, RACK_EAR_BG);
    painter.rect_filled(right_ear, 0.0, RACK_EAR_BG);

    // Subtle recessed seam lines separating ears from center faceplate
    draw_section_divider(painter, p(92.0, 10.0), p(92.0, 230.0), s);
    draw_section_divider(painter, p(868.0, 10.0), p(868.0, 230.0), s);

    // 4 classic 1U oval rack-mount slots
    let slots = [
        r(12.0, 18.0, 24.0, 13.0),
        r(12.0, 209.0, 24.0, 13.0),
        r(924.0, 18.0, 24.0, 13.0),
        r(924.0, 209.0, 24.0, 13.0),
    ];
    for slot in slots {
        let cr = slot.height() * 0.5;
        painter.rect_filled(slot, cr, SCREW_SLOT);
        painter.rect_stroke(
            slot,
            cr,
            egui::Stroke::new(1.1 * s, egui::Color32::from_rgb(56, 58, 64)),
            egui::StrokeKind::Outside,
        );
    }

    // Matte-black recessed chassis screws matching vintage Neumann rack ears
    for &(sx, sy) in &[(58.0, 30.0), (58.0, 210.0), (902.0, 30.0), (902.0, 210.0)] {
        draw_chassis_screw(painter, p(sx, sy), 4.8 * s, s);
    }
}

fn draw_chassis_screw(painter: &egui::Painter, c: egui::Pos2, rad: f32, s: f32) {
    painter.circle_filled(c, rad, egui::Color32::from_rgb(26, 26, 30));
    painter.circle_stroke(c, rad, egui::Stroke::new(0.9 * s, egui::Color32::from_rgb(54, 56, 62)));
    let d = rad * 0.52;
    painter.line_segment(
        [c + egui::vec2(-d, -d * 0.3), c + egui::vec2(d, d * 0.3)],
        egui::Stroke::new(1.1 * s, SCREW_SLOT),
    );
    painter.line_segment(
        [c + egui::vec2(d * 0.3, -d), c + egui::vec2(-d * 0.3, d)],
        egui::Stroke::new(1.1 * s, SCREW_SLOT),
    );
}
fn draw_section_divider(painter: &egui::Painter, top: egui::Pos2, bot: egui::Pos2, s: f32) {
    painter.line_segment([top, bot], egui::Stroke::new(1.0 * s, BEVEL_DARK));
    painter.line_segment(
        [top + egui::vec2(1.0 * s, 0.0), bot + egui::vec2(1.0 * s, 0.0)],
        egui::Stroke::new(0.8 * s, egui::Color32::from_rgb(38, 38, 44)),
    );
}

fn draw_center_nameplate(
    ui: &mut egui::Ui,
    p: &impl Fn(f32, f32) -> egui::Pos2,
    r: &impl Fn(f32, f32, f32, f32) -> egui::Rect,
    s: f32,
    state: &PluginContext<MixboxParams>,
    power_on: bool,
) {
    let cx = 458.0;
    let agc_on = state.get_param(P::AgcEnabled) >= 0.5;

    // Classic Neumann-inspired engraved model typography at faceplate center
    {
        let painter = ui.painter();
        painter.text(
            p(cx, 72.0),
            egui::Align2::CENTER_CENTER,
            "Mixbox",
            egui::FontId::proportional(28.0 * s),
            SILK_WHITE,
        );
        // Thin engraved rule under logo
        painter.line_segment(
            [p(cx - 48.0, 93.0), p(cx + 48.0, 93.0)],
            egui::Stroke::new(0.9 * s, SILK_FAINT),
        );
        painter.text(
            p(cx, 106.0),
            egui::Align2::CENTER_CENTER,
            "BUS CONDITIONER",
            egui::FontId::proportional(8.8 * s),
            SILK_DIM,
        );
        painter.text(
            p(cx, 119.0),
            egui::Align2::CENTER_CENTER,
            "2-BAND EQ",
            egui::FontId::proportional(8.0 * s),
            SILK_FAINT,
        );

        // Recessed AGC status readout pill showing real-time automatic gain staging
        let pill = r(cx - 48.0, 136.0, 96.0, 24.0);
        painter.rect_filled(pill, 4.0 * s, egui::Color32::from_rgb(9, 9, 11));
        painter.rect_stroke(
            pill,
            4.0 * s,
            egui::Stroke::new(1.0 * s, egui::Color32::from_rgb(44, 44, 50)),
            egui::StrokeKind::Inside,
        );

        let agc_meter = state.get_meter(P::MeterAgc);
        let agc_db = if agc_meter >= 0.05 {
            ((agc_meter - 0.1) / 0.8) * 6.0 - 3.0
        } else {
            state.telemetry.agc_gain_db()
        };
        let agc_text = if !power_on {
            "BYPASS".to_owned()
        } else if !agc_on {
            "AGC  OFF".to_owned()
        } else if agc_db.abs() < 0.05 {
            "AGC  0.0 dB".to_owned()
        } else {
            format!("AGC {agc_db:+.1} dB")
        };
        let agc_col = if !power_on || !agc_on {
            SILK_FAINT
        } else {
            ENGRAVED_GOLD
        };
        painter.text(
            pill.center(),
            egui::Align2::CENTER_CENTER,
            agc_text,
            egui::FontId::monospace(9.5 * s),
            agc_col,
        );
    }

    // Illuminated anodized push-button directly below the AGC readout
    let btn_rect = r(cx - 38.0, 170.0, 76.0, 22.0);
    let resp = ui
        .interact(
            btn_rect,
            ui.make_persistent_id("btn_agc_toggle"),
            egui::Sense::click(),
        )
        .on_hover_text("Engage / Bypass Automatic Gain Staging (LUFS Loudness Matching) · Click to toggle");

    let next_on = if resp.clicked() {
        let toggled = !agc_on;
        state.automate(P::AgcEnabled, if toggled { 1.0 } else { 0.0 });
        toggled
    } else {
        agc_on
    };

    let painter = ui.painter();
    let lit = power_on && next_on;

    // Outer recessed bezel
    painter.rect_filled(
        btn_rect.expand(1.2 * s),
        4.0 * s,
        egui::Color32::from_rgb(7, 7, 9),
    );
    // Machined cap body (slightly darker/pressed when engaged)
    let cap_bg = if resp.hovered() {
        if next_on {
            egui::Color32::from_rgb(36, 36, 40)
        } else {
            egui::Color32::from_rgb(42, 42, 48)
        }
    } else if next_on {
        egui::Color32::from_rgb(27, 27, 31)
    } else {
        egui::Color32::from_rgb(33, 33, 38)
    };
    painter.rect_filled(btn_rect, 3.0 * s, cap_bg);

    // Top/bottom bevel highlight for physical push-button depth
    let rim_col = if resp.hovered() {
        ENGRAVED_GOLD.linear_multiply(0.65)
    } else if lit {
        egui::Color32::from_rgb(92, 84, 66)
    } else {
        egui::Color32::from_rgb(56, 58, 64)
    };
    painter.rect_stroke(
        btn_rect,
        3.0 * s,
        egui::Stroke::new(1.0 * s, rim_col),
        egui::StrokeKind::Inside,
    );
    if !next_on {
        painter.line_segment(
            [
                egui::pos2(btn_rect.left() + 3.0 * s, btn_rect.top() + 1.5 * s),
                egui::pos2(btn_rect.right() - 3.0 * s, btn_rect.top() + 1.5 * s),
            ],
            egui::Stroke::new(0.8 * s, egui::Color32::from_rgb(72, 74, 82)),
        );
    }

    // Status LED jewel inside left side of button
    let led_pos = egui::pos2(btn_rect.left() + 12.0 * s, btn_rect.center().y);
    if lit {
        painter.circle_filled(
            led_pos,
            6.5 * s,
            egui::Color32::from_rgba_unmultiplied(255, 175, 55, 65),
        );
    }
    painter.circle_filled(led_pos, 3.2 * s, CHROME_NUT_EDGE);
    if lit {
        painter.circle_filled(led_pos, 2.3 * s, LED_AMBER_ON);
        painter.circle_filled(
            led_pos - egui::vec2(0.6 * s, 0.6 * s),
            0.9 * s,
            egui::Color32::WHITE,
        );
    } else {
        painter.circle_filled(led_pos, 2.3 * s, LED_OFF);
    }

    // Engraved button label
    painter.text(
        egui::pos2(btn_rect.center().x + 6.0 * s, btn_rect.center().y),
        egui::Align2::CENTER_CENTER,
        if next_on { "AGC ON" } else { "AGC OFF" },
        egui::FontId::monospace(8.5 * s),
        if lit { SILK_WHITE } else { SILK_DIM },
    );
}

/// Draw a realistic chrome metallic bat toggle switch with hex bushing & optional LED jewel.
#[allow(clippy::too_many_arguments)]
fn draw_chrome_toggle(
    ui: &mut egui::Ui,
    center: egui::Pos2,
    s: f32,
    id_str: &'static str,
    is_on: bool,
    top_label: &str,
    bot_label: &str,
    led: Option<(egui::Color32, egui::Color32)>,
    tooltip: &str,
) -> bool {
    let hit = egui::Rect::from_center_size(center, egui::vec2(46.0 * s, 72.0 * s));
    let resp = ui
        .interact(hit, ui.make_persistent_id(id_str), egui::Sense::click())
        .on_hover_text(tooltip);

    let painter = ui.painter();

    painter.text(
        egui::pos2(center.x, center.y - 38.0 * s),
        egui::Align2::CENTER_CENTER,
        top_label,
        egui::FontId::proportional(10.0 * s),
        if is_on { SILK_WHITE } else { SILK_DIM },
    );
    painter.text(
        egui::pos2(center.x, center.y + 38.0 * s),
        egui::Align2::CENTER_CENTER,
        bot_label,
        egui::FontId::proportional(10.0 * s),
        if !is_on { SILK_WHITE } else { SILK_DIM },
    );

    if let Some((led_col, glow_col)) = led {
        let led_pos = egui::pos2(center.x - 23.0 * s, center.y);
        if is_on {
            painter.circle_filled(led_pos, 10.5 * s, glow_col);
        }
        painter.circle_filled(led_pos, 5.2 * s, CHROME_NUT_EDGE);
        painter.circle_stroke(led_pos, 5.2 * s, egui::Stroke::new(0.9 * s, CHROME_MID));
        if is_on {
            painter.circle_filled(led_pos, 3.6 * s, led_col);
            painter.circle_filled(
                led_pos - egui::vec2(1.0 * s, 1.0 * s),
                1.3 * s,
                egui::Color32::WHITE,
            );
        } else {
            painter.circle_filled(led_pos, 3.6 * s, LED_OFF);
        }
    }

    // Hex nut mounting washer
    let hex_r = 12.2 * s;
    let hex_pts: Vec<egui::Pos2> = (0..6)
        .map(|k| {
            let a = (k as f32) * (PI / 3.0) + PI / 6.0;
            center + egui::vec2(a.cos() * hex_r, a.sin() * hex_r)
        })
        .collect();
    painter.add(egui::Shape::convex_polygon(
        hex_pts,
        CHROME_MID,
        egui::Stroke::new(1.1 * s, CHROME_NUT_EDGE),
    ));

    // Inner threaded bushing recess
    painter.circle_filled(center, 7.0 * s, CHROME_DARK);
    painter.circle_stroke(center, 7.0 * s, egui::Stroke::new(1.0 * s, CHROME_HI));
    painter.circle_filled(center, 4.4 * s, egui::Color32::from_rgb(10, 10, 12));

    // Chrome toggle bat
    let tip_y = if is_on { -18.0 * s } else { 18.0 * s };
    let tip = egui::pos2(center.x, center.y + tip_y);

    painter.line_segment(
        [center + egui::vec2(2.0 * s, 2.0 * s), tip + egui::vec2(2.5 * s, 2.5 * s)],
        egui::Stroke::new(5.5 * s, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 145)),
    );
    painter.line_segment([center, tip], egui::Stroke::new(5.0 * s, CHROME_MID));
    painter.line_segment(
        [center - egui::vec2(1.0 * s, 0.0), tip - egui::vec2(1.0 * s, 0.0)],
        egui::Stroke::new(1.8 * s, CHROME_HI),
    );
    painter.circle_filled(tip, 4.7 * s, CHROME_MID);
    painter.circle_filled(tip - egui::vec2(1.2 * s, 1.4 * s), 2.3 * s, CHROME_HI);

    if resp.hovered() {
        painter.circle_stroke(
            center,
            hex_r + 2.5 * s,
            egui::Stroke::new(1.0 * s, ENGRAVED_GOLD.linear_multiply(0.55)),
        );
    }

    resp.clicked()
}

impl MixboxUi {
    /// Draw a 4-position draggable & clickable detented rotary selector switch
    /// (`OFF` / `PRES` / `AIRY` / `BOTH`).
    #[allow(clippy::too_many_arguments)]
    fn draw_four_way_rotary(
        &mut self,
        ui: &mut egui::Ui,
        state: &PluginContext<MixboxParams>,
        param: P,
        center: egui::Pos2,
        radius: f32,
        s: f32,
        selected: usize,
        labels: [&str; 4],
        title: &str,
        tooltip: &str,
    ) {
        // 4 evenly spaced detents (42 deg apart) across the upper 126 deg arc
        const STEP_RAD: f32 = 42.0 * PI / 180.0;
        let angles = [
            -FRAC_PI_2 - 1.5 * STEP_RAD, // OFF  (-153 deg)
            -FRAC_PI_2 - 0.5 * STEP_RAD, // PRES (-111 deg)
            -FRAC_PI_2 + 0.5 * STEP_RAD, // AIRY (-69 deg)
            -FRAC_PI_2 + 1.5 * STEP_RAD, // BOTH (-27 deg)
        ];

        let hit = egui::Rect::from_center_size(
            center,
            egui::vec2(radius * 3.4, radius * 3.2),
        );
        let id = ui.make_persistent_id(("rotary_4way", param as u32));
        let resp = ui
            .interact(hit, id, egui::Sense::click_and_drag())
            .on_hover_text(tooltip);

        let mut active_idx = selected;
        let to_norm = |idx: usize| (idx as f64) / 3.0;

        if resp.double_clicked() {
            active_idx = 0;
            state.automate(param, to_norm(0));
        } else {
            if resp.drag_started() {
                self.dragging_param = Some(param);
                self.sat_drag_accum = 0.0;
                self.sat_drag_start_idx = selected;
                state.begin_edit(param);
            }
            if resp.dragged() {
                let delta = resp.drag_delta();
                // Support natural vertical drag (up = clockwise) and horizontal drag (right = clockwise)
                self.sat_drag_accum += (-delta.y + delta.x * 0.65) / s;
                let step_px = 24.0;
                let step_delta = (self.sat_drag_accum / step_px).round() as i32;
                let candidate = (self.sat_drag_start_idx as i32 + step_delta).clamp(0, 3) as usize;
                if candidate != active_idx {
                    active_idx = candidate;
                    state.set_param(param, to_norm(candidate));
                }
            }
            if resp.drag_stopped() && self.dragging_param == Some(param) {
                self.dragging_param = None;
                self.sat_drag_accum = 0.0;
                state.end_edit(param);
            }

            if resp.clicked() {
                let chosen = if let Some(pos) = resp.interact_pointer_pos() {
                    let v = pos - center;
                    if v.length() > radius * 0.9 {
                        let click_ang = v.y.atan2(v.x);
                        let mut best = active_idx;
                        let mut best_dist = f32::MAX;
                        for (i, &a) in angles.iter().enumerate() {
                            let d = (click_ang - a).abs();
                            if d < best_dist {
                                best_dist = d;
                                best = i;
                            }
                        }
                        if best != active_idx {
                            best
                        } else {
                            (active_idx + 1) % 4
                        }
                    } else {
                        (active_idx + 1) % 4
                    }
                } else {
                    (active_idx + 1) % 4
                };
                active_idx = chosen;
                state.automate(param, to_norm(chosen));
            }
        }

        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let step: i32 = if scroll > 0.0 { 1 } else { -1 };
                let candidate = (active_idx as i32 + step).clamp(0, 3) as usize;
                if candidate != active_idx {
                    active_idx = candidate;
                    state.automate(param, to_norm(candidate));
                }
            }
        }
        let painter = ui.painter();

        let label_r = radius + 17.0 * s;
        for (i, &ang) in angles.iter().enumerate() {
            let dir = egui::vec2(ang.cos(), ang.sin());
            let is_sel = i == active_idx;
            painter.line_segment(
                [center + dir * (radius + 3.5 * s), center + dir * (radius + 8.5 * s)],
                egui::Stroke::new(
                    if is_sel { 1.8 * s } else { 1.0 * s },
                    if is_sel { LED_AMBER_ON } else { SILK_DIM },
                ),
            );
            // Slightly extra radial push for the wider "OFF" label so it clears its tick cleanly
            let r_pos = if i == 0 { label_r + 4.5 * s } else { label_r };
            painter.text(
                center + dir * r_pos,
                egui::Align2::CENTER_CENTER,
                labels[i],
                egui::FontId::proportional(8.5 * s),
                if is_sel { ENGRAVED_GOLD } else { SILK_DIM },
            );
        }

        painter.circle_filled(
            center + egui::vec2(2.0 * s, 3.2 * s),
            radius * 1.06,
            egui::Color32::from_rgba_unmultiplied(0, 0, 0, 165),
        );
        painter.circle_filled(center, radius * 1.04, CHROME_DARK);
        painter.circle_stroke(center, radius * 1.04, egui::Stroke::new(1.3 * s, CHROME_MID));
        painter.circle_filled(center, radius * 0.88, egui::Color32::from_rgb(26, 26, 30));

        let ang = angles[active_idx];
        let dir = egui::vec2(ang.cos(), ang.sin());
        let perp = egui::vec2(-dir.y, dir.x);
        let tip = center + dir * (radius * 1.10);
        let mid_l = center + dir * (radius * 0.12) + perp * (radius * 0.25);
        let mid_r = center + dir * (radius * 0.12) - perp * (radius * 0.25);
        let back_l = center - dir * (radius * 0.65) + perp * (radius * 0.18);
        let back_r = center - dir * (radius * 0.65) - perp * (radius * 0.18);

        painter.add(egui::Shape::convex_polygon(
            vec![tip, mid_l, back_l, back_r, mid_r],
            CREAM_BASE,
            egui::Stroke::new(1.0 * s, CREAM_RIM),
        ));
        painter.line_segment(
            [center + dir * (radius * 0.15), center + dir * (radius * 1.02)],
            egui::Stroke::new(2.0 * s, POINTER_INK),
        );
        painter.circle_filled(center, radius * 0.18, CREAM_SHADE);

        if resp.hovered() || resp.dragged() {
            painter.circle_stroke(
                center,
                radius * 1.12,
                egui::Stroke::new(1.1 * s, ENGRAVED_GOLD.linear_multiply(0.6)),
            );
        }

        painter.text(
            egui::pos2(center.x, center.y + radius + 15.0 * s),
            egui::Align2::CENTER_CENTER,
            title,
            egui::FontId::proportional(9.5 * s),
            SILK_WHITE,
        );
        painter.text(
            egui::pos2(center.x, center.y + radius + 26.5 * s),
            egui::Align2::CENTER_CENTER,
            match active_idx {
                0 => "CLEAN",
                1 => "PRESENCE",
                2 => "AIRY",
                _ => "PRES + AIRY",
            },
            egui::FontId::monospace(8.5 * s),
            if active_idx == 0 {
                SILK_DIM
            } else {
                LED_AMBER_ON
            },
        );
    }
}

/// Compact anodized push-button toggling tube saturation oversampling between `8x` and `HQ 16x`.
fn draw_hq_oversample_button(
    ui: &mut egui::Ui,
    btn_rect: egui::Rect,
    s: f32,
    state: &PluginContext<MixboxParams>,
    branch_active: bool,
) {
    let hq_on = state.get_param(P::HqOversampling) >= 0.5;
    let resp = ui
        .interact(
            btn_rect,
            ui.make_persistent_id("btn_hq_oversample"),
            egui::Sense::click(),
        )
        .on_hover_text(
            "Tube Saturation Oversampling (Presence & Airy): 8x (Low CPU) · HQ 16x (Extended HF Openness) · Click to toggle",
        );

    let next_on = if resp.clicked() {
        let toggled = !hq_on;
        state.automate(P::HqOversampling, if toggled { 1.0 } else { 0.0 });
        toggled
    } else {
        hq_on
    };

    let painter = ui.painter();
    let lit = branch_active && next_on;

    painter.rect_filled(
        btn_rect.expand(1.1 * s),
        3.5 * s,
        egui::Color32::from_rgb(7, 7, 9),
    );
    let cap_bg = if resp.hovered() {
        if next_on {
            egui::Color32::from_rgb(36, 36, 40)
        } else {
            egui::Color32::from_rgb(42, 42, 48)
        }
    } else if next_on {
        egui::Color32::from_rgb(27, 27, 31)
    } else {
        egui::Color32::from_rgb(33, 33, 38)
    };
    painter.rect_filled(btn_rect, 2.8 * s, cap_bg);

    let rim_col = if resp.hovered() {
        ENGRAVED_GOLD.linear_multiply(0.65)
    } else if lit {
        egui::Color32::from_rgb(92, 84, 66)
    } else {
        egui::Color32::from_rgb(54, 56, 62)
    };
    painter.rect_stroke(
        btn_rect,
        2.8 * s,
        egui::Stroke::new(0.95 * s, rim_col),
        egui::StrokeKind::Inside,
    );
    if !next_on {
        painter.line_segment(
            [
                egui::pos2(btn_rect.left() + 3.0 * s, btn_rect.top() + 1.4 * s),
                egui::pos2(btn_rect.right() - 3.0 * s, btn_rect.top() + 1.4 * s),
            ],
            egui::Stroke::new(0.75 * s, egui::Color32::from_rgb(72, 74, 82)),
        );
    }

    let led_pos = egui::pos2(btn_rect.left() + 10.5 * s, btn_rect.center().y);
    if lit {
        painter.circle_filled(
            led_pos,
            5.8 * s,
            egui::Color32::from_rgba_unmultiplied(255, 175, 55, 65),
        );
    }
    painter.circle_filled(led_pos, 2.9 * s, CHROME_NUT_EDGE);
    if lit {
        painter.circle_filled(led_pos, 2.1 * s, LED_AMBER_ON);
        painter.circle_filled(
            led_pos - egui::vec2(0.5 * s, 0.5 * s),
            0.8 * s,
            egui::Color32::WHITE,
        );
    } else if next_on {
        // Dim amber when HQ 16x is armed while TUBE SAT is set to CLEAN/OFF
        painter.circle_filled(
            led_pos,
            2.1 * s,
            egui::Color32::from_rgb(108, 82, 38),
        );
    } else {
        painter.circle_filled(led_pos, 2.1 * s, egui::Color32::from_rgb(50, 53, 60));
    }

    painter.text(
        egui::pos2(btn_rect.center().x + 5.5 * s, btn_rect.center().y),
        egui::Align2::CENTER_CENTER,
        if next_on { "HQ 16x" } else { "OS  8x" },
        egui::FontId::monospace(8.2 * s),
        if lit {
            SILK_WHITE
        } else if next_on {
            ENGRAVED_GOLD
        } else {
            SILK_DIM
        },
    );
}

/// Compact vertical stereo LED peak column (8 LEDs per channel) recessed into the right faceplate.
fn draw_mini_led_meters(
    painter: &egui::Painter,
    rect: egui::Rect,
    s: f32,
    peak_l: f32,
    peak_r: f32,
    power_on: bool,
) {
    painter.rect_filled(rect, 3.0 * s, egui::Color32::from_rgb(9, 9, 11));
    painter.rect_stroke(
        rect,
        3.0 * s,
        egui::Stroke::new(0.9 * s, egui::Color32::from_rgb(44, 46, 52)),
        egui::StrokeKind::Inside,
    );

    const THRESHOLDS_DB: [f32; 8] = [-36.0, -24.0, -18.0, -12.0, -6.0, -3.0, -1.0, 0.0];
    let db_l = if peak_l > 1e-6 {
        20.0 * peak_l.log10()
    } else {
        -100.0
    };
    let db_r = if peak_r > 1e-6 {
        20.0 * peak_r.log10()
    } else {
        -100.0
    };

    let pad = 3.0 * s;
    let inner = rect.shrink(pad);
    let col_w = (inner.width() - 2.0 * s) * 0.5;
    let step_h = inner.height() / (THRESHOLDS_DB.len() as f32);

    for (ch, db) in [(0, db_l), (1, db_r)] {
        let x0 = inner.left() + (ch as f32) * (col_w + 2.0 * s);
        for (i, &thr) in THRESHOLDS_DB.iter().enumerate() {
            let rev = THRESHOLDS_DB.len() - 1 - i;
            let y0 = inner.top() + (rev as f32) * step_h + 1.2 * s;
            let seg = egui::Rect::from_min_size(
                egui::pos2(x0, y0),
                egui::vec2(col_w, (step_h - 2.4 * s).max(2.0)),
            );
            let lit = power_on && db >= thr;
            let col = if lit {
                if i >= 7 {
                    LED_RED_CLIP
                } else if i >= 5 {
                    LED_AMBER_ON
                } else {
                    LED_GREEN_ON
                }
            } else {
                egui::Color32::from_rgb(24, 26, 28)
            };
            painter.rect_filled(seg, 1.0 * s, col);
        }
    }

    painter.text(
        egui::pos2(rect.center().x, rect.bottom() + 14.0 * s),
        egui::Align2::CENTER_CENTER,
        "L R",
        egui::FontId::monospace(8.0 * s),
        SILK_DIM,
    );
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t.clamp(0.0, 1.0)).round() as u8
}

fn format_eq_readout(val_db: f32) -> String {
    if val_db.abs() < 0.005 {
        "0.00 dB".to_owned()
    } else {
        format!("{val_db:+.2} dB")
    }
}

fn format_trim_readout(val_db: f32) -> String {
    if val_db.abs() < 0.05 {
        "0.0 dB".to_owned()
    } else {
        format!("{val_db:+.1} dB")
    }
}

fn format_percent_readout(val_pct: f32) -> String {
    format!("{:.0}%", val_pct.round())
}
