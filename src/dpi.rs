//! DPI-aware Windows editor wrapper for [`truce_egui::EguiEditor`].
//!
//! Works around two Windows HiDPI mismatches between DAW hosts (notably FL Studio)
//! and `truce-egui` / `baseview`:
//!
//! 1. **Physical parent HWND vs. `baseview` child HWND (`GetDpiForWindow`):**
//!    When a Windows DAW opens a plugin in DPI-aware mode (or VST2/unscaled mode),
//!    the host sizes the parent container HWND to the physical rect it expects —
//!    which can be `1.0x` (`960x240`) when the host didn't negotiate DPI or didn't
//!    resize after `setContentScaleFactor`, or `host_scale * logical` when it did.
//!    Meanwhile, `truce-egui` opens its `baseview` child with `SystemScaleFactor`,
//!    which asks `GetDpiForWindow` for the monitor DPI (`1.25x` / `1.5x` / `2.0x`)
//!    and resizes the child HWND *larger* than the parent container, clipping the
//!    right and bottom edges of the faceplate.
//!
//! 2. **Scale-change host notification (`IPlugViewContentScaleSupport`):**
//!    The VST3 spec requires a plugin that handles `setContentScaleFactor` while
//!    already attached (e.g., FL Studio calling `setContentScaleFactor` after
//!    `attached`, or dragging between monitors with different DPIs) to ask the host
//!    to resize its frame via `IPlugFrame::resizeView`. `truce-vst3` updates
//!    `host_scale` and calls `Editor::set_scale_factor`, but never calls
//!    `request_resize`.
//!
//! This wrapper keeps `EguiEditor` intact on every platform (including headless
//! screenshots) and on Windows reconciles:
//! - late `set_scale_factor` calls by asking the host to resize its frame once
//!   opened (from `idle`, never re-entrantly inside `open` / `set_size`), and
//! - any mismatch between the host's parent HWND client rect and our child HWND's
//!   client rect by sizing the child HWND to fit the parent container cleanly so
//!   the scalable `MixboxUi` faceplate is never clipped off-window.

use std::sync::Arc;
use std::time::Duration;

use truce::core::editor::RawWindowHandle;
use truce::prelude::*;
use truce_egui::EguiEditor;

/// Minimum logical size for Mixbox's 4:1 faceplate (25% of the 960x240 base grid,
/// i.e. 240x60 logical).
///
/// Keeping the logical floor low serves two purposes:
/// 1. Compact laptop displays (1366x768, 1280x720, 150%-200% HiDPI) can scale
///    the faceplate down cleanly.
/// 2. When a Windows host opens a `960x240` physical container on a 150%-300%
///    HiDPI monitor (`960 / 2.5 = 384` logical px), `truce-egui`'s internal
///    `ResizeCorrector` will NOT clamp back up above the host container width
///    and re-overflow/clip the right edge.
pub const MIN_EDITOR_WIDTH: u32 = crate::gui::EDITOR_WIDTH / 4;
pub const MIN_EDITOR_HEIGHT: u32 = crate::gui::EDITOR_HEIGHT / 4;

/// Minimum logical size selected automatically on small/high-DPI monitors
/// (50% of the 960x240 base grid) so the default opening size remains legible.
pub const AUTO_FIT_MIN_WIDTH: u32 = crate::gui::EDITOR_WIDTH / 2;
pub const AUTO_FIT_MIN_HEIGHT: u32 = crate::gui::EDITOR_HEIGHT / 2;

/// Maximum logical size (200% of base grid) to prevent runaway GPU surface dimensions.
pub const MAX_EDITOR_WIDTH: u32 = crate::gui::EDITOR_WIDTH * 2;
pub const MAX_EDITOR_HEIGHT: u32 = crate::gui::EDITOR_HEIGHT * 2;

/// Clamp a host-reported scale factor to a safe finite range.
#[inline]
pub(crate) fn sanitize_scale(scale: f64) -> Option<f64> {
    if scale.is_finite() && scale > 0.0 {
        Some(scale.clamp(0.25, 8.0))
    } else {
        None
    }
}

/// Compute the initial logical size `(w, h)` that fits comfortably inside a
/// monitor work area of `(work_w, work_h)` physical pixels at `dpi_scale`,
/// preserving the 4:1 aspect ratio and staying within `[MIN, default]`.
///
/// On normal / spacious displays this returns the full `(default_w, default_h)`.
/// On compact laptop screens (e.g. 1366x768, or 1920x1080 at 150%+ scaling where
/// logical width is 1280px and DAW chrome takes margins), this gently steps down
/// only if `default_w * dpi_scale` would exceed 85% of the work area width or
/// `default_h * dpi_scale` would exceed 80% of the work area height.
#[cfg(any(target_os = "windows", test))]
pub(crate) fn fit_initial_logical_size(
    default_w: u32,
    default_h: u32,
    min_w: u32,
    min_h: u32,
    work_w_px: u32,
    work_h_px: u32,
    dpi_scale: f64,
) -> (u32, u32) {
    let Some(scale) = sanitize_scale(dpi_scale) else {
        return (default_w, default_h);
    };
    if work_w_px == 0 || work_h_px == 0 {
        return (default_w, default_h);
    }

    let max_fit_w = (f64::from(work_w_px) * 0.85 / scale).floor();
    let max_fit_h = (f64::from(work_h_px) * 0.80 / scale).floor();

    let desired_w = f64::from(default_w);
    let desired_h = f64::from(default_h);
    if desired_w <= max_fit_w && desired_h <= max_fit_h {
        return (default_w, default_h);
    }

    let ratio = (max_fit_w / desired_w).min(max_fit_h / desired_h).clamp(0.0, 1.0);
    let scaled_w = (desired_w * ratio).floor() as u32;
    let clamped_w = scaled_w.clamp(min_w, default_w);
    // Keep exact 4:1 ratio (divisible by 4 on width) so aspect lock has zero rounding drift.
    let aligned_w = (clamped_w / 4 * 4).max(min_w);
    let aligned_h = (aligned_w * default_h / default_w).clamp(min_h, default_h);
    (aligned_w, aligned_h)
}

/// Fit the largest 4:1 aspect-locked physical rectangle `(w, h)` inside a host
/// parent container `(pw, ph)`.
///
/// Because `EguiEditor` is configured with `aspect_ratio(Some((960, 240)))`,
/// its `ResizeCorrector` will counter-resize any non-4:1 child HWND back to a
/// 4:1 rect on `on_frame`. Fitting the child to the aspect-locked box inside
/// `(pw, ph)` guarantees the child never overflows the parent AND never fights
/// `EguiEditor::apply_resize` into a `SetWindowPos` / swapchain-reconfigure
/// oscillation loop when a DAW parent HWND includes extra chrome or non-4:1
/// padding.
#[cfg(any(target_os = "windows", test))]
#[inline]
pub(crate) fn fit_aspect_locked_physical_rect(
    parent_client: (u32, u32),
    aspect_w: u32,
    aspect_h: u32,
) -> Option<(u32, u32)> {
    let (pw, ph) = parent_client;
    if pw < 32 || ph < 32 || aspect_w == 0 || aspect_h == 0 {
        return None;
    }
    // Compare `pw * aspect_h` vs `ph * aspect_w` in u64 to pick the tightest axis.
    let pw64 = u64::from(pw);
    let ph64 = u64::from(ph);
    let aw64 = u64::from(aspect_w);
    let ah64 = u64::from(aspect_h);
    let (w, h) = if pw64 * ah64 <= ph64 * aw64 {
        // Width-constrained: keep pw, compute matching height.
        let h = ((pw64 * ah64 + aw64 / 2) / aw64).clamp(1, ph64) as u32;
        (pw, h)
    } else {
        // Height-constrained: keep ph, compute matching width.
        let w = ((ph64 * aw64 + ah64 / 2) / ah64).clamp(1, pw64) as u32;
        (w, ph)
    };
    Some((w, h))
}

/// Decide the target physical client size `(w, h)` for the child HWND given the
/// host parent HWND's client rect and the child's current client rect.
///
/// Targets the largest 4:1 aspect-locked box that fits within `parent_client`,
/// with a ±2 px rounding tolerance so sub-pixel DPI rounding between Win32 and
/// `baseview` never causes repeated `SetWindowPos` / swapchain reconfigures.
#[cfg(any(target_os = "windows", test))]
#[inline]
pub(crate) fn reconcile_child_physical_size(
    parent_client: (u32, u32),
    child_client: (u32, u32),
) -> Option<(u32, u32)> {
    let (tw, th) = fit_aspect_locked_physical_rect(
        parent_client,
        crate::gui::EDITOR_WIDTH,
        crate::gui::EDITOR_HEIGHT,
    )?;
    let (cw, ch) = child_client;
    let overflows = cw > parent_client.0 || ch > parent_client.1;
    let close_enough = cw.abs_diff(tw) <= 2 && ch.abs_diff(th) <= 2;
    if !overflows && close_enough {
        return None;
    }
    Some((tw, th))
}

/// Decide whether a scale update requires asking the host to resize its frame,
/// and what logical size should be requested.
#[cfg(any(target_os = "windows", test))]
#[inline]
pub(crate) fn pending_scale_resize_target(
    is_open: bool,
    uses_system_scale: bool,
    prev_scale: Option<f64>,
    new_scale: f64,
    logical_size: (u32, u32),
) -> Option<(u32, u32)> {
    if !is_open || uses_system_scale {
        return None;
    }
    let changed = match prev_scale {
        Some(prev) => (prev - new_scale).abs() > 1.0e-3,
        None => (new_scale - 1.0).abs() > 1.0e-3,
    };
    changed.then_some(logical_size)
}

/// On Windows, `truce-egui` always opens its `baseview` child HWND with
/// `WindowScalePolicy::SystemScaleFactor`, so `baseview` converts mouse
/// coordinates and `WM_SIZE` using `GetDpiForWindow(child_hwnd) / 96.0`.
///
/// Meanwhile `truce-vst3` re-syncs `editor.set_scale_factor(inst.host_scale())`
/// right after `editor.open()` returns. When the host never called
/// `setContentScaleFactor` (default `1.0`) or sent a scale different from the
/// monitor's `GetDpiForWindow` (e.g. FL Studio on a 150% laptop screen), pushing
/// that divergent `host_scale` into `EguiEditor` makes `egui`'s
/// `pixels_per_point` and DX12 swapchain disagree with `baseview`'s
/// `GetDpiForWindow` scale, causing either:
/// - a `1.0x` swapchain stretched/cropped inside a `1.5x` HWND, or
/// - a `1.5x` egui layout clipped inside a `1.0x` HWND with offset mouse clicks.
///
/// Returning `child_dpi_scale` whenever the Windows child HWND is live keeps
/// `egui`, DX12 swapchain, and `baseview` pointer coordinates locked 1:1.
#[cfg(any(target_os = "windows", test))]
#[inline]
pub(crate) fn effective_win32_egui_scale(
    host_scale: f64,
    child_dpi_scale: Option<f64>,
) -> f64 {
    child_dpi_scale
        .and_then(sanitize_scale)
        .unwrap_or_else(|| sanitize_scale(host_scale).unwrap_or(1.0))
}

/// Editor wrapper adding Windows HiDPI parent/child reconciliation and VST3
/// content-scale resize handshakes around [`EguiEditor`].
pub struct DpiAwareEditor<P: Params + 'static> {
    inner: EguiEditor<P>,
    /// Logical size in the *host's* coordinate space (reported via `Editor::size()`
    /// and sent to `request_resize`), kept separate from `inner.size()` which on
    /// Windows must match `baseview`'s `GetDpiForWindow` coordinate space.
    host_logical_size: (u32, u32),
    #[cfg(target_os = "windows")]
    host_scale: Option<f64>,
    #[cfg(target_os = "windows")]
    uses_system_scale: bool,
    #[cfg(target_os = "windows")]
    is_open: bool,
    #[cfg(target_os = "windows")]
    win_state: Option<win32::Win32SyncState>,
    #[cfg(target_os = "windows")]
    pending_host_resize: Option<(u32, u32)>,
}

impl<P: Params + 'static> DpiAwareEditor<P> {
    pub fn new(inner: EguiEditor<P>) -> Self {
        let host_logical_size = inner.size();
        Self {
            inner,
            host_logical_size,
            #[cfg(target_os = "windows")]
            host_scale: None,
            #[cfg(target_os = "windows")]
            uses_system_scale: false,
            #[cfg(target_os = "windows")]
            is_open: false,
            #[cfg(target_os = "windows")]
            win_state: None,
            #[cfg(target_os = "windows")]
            pending_host_resize: None,
        }
    }

    #[cfg(target_os = "windows")]
    fn sync_windows_geometry(&mut self) {
        let Some(state) = &mut self.win_state else {
            return;
        };

        // 1. If the host reported a new content scale while open (e.g. FL Studio
        //    calling `IPlugViewContentScaleSupport::setContentScaleFactor` after
        //    `attached`, or dragging across monitors), notify the host frame via
        //    `IPlugFrame::resizeView` so it resizes the container to the scaled
        //    physical dimensions. Never called re-entrantly inside `open`/`onSize`.
        if let Some((lw, lh)) = self.pending_host_resize.take() {
            let _ = state.context.request_resize(lw, lh);
        }

        // 2. Discover our child HWND under the host parent HWND (created by
        //    baseview during `inner.open`).
        if state.child_hwnd.is_null() {
            state.child_hwnd = win32::find_child_hwnd(state.parent_hwnd);
        }
        if state.child_hwnd.is_null() {
            return;
        }

        // 3. Measure both the host's parent container and our child window in
        //    physical pixels. If `baseview`'s `SystemScaleFactor` sized the child
        //    differently from the parent (the exact cause of FL Studio's cut-off
        //    GUI when DPI-aware is enabled or under VST2), fit the child cleanly
        //    to the parent's client rect. `SetWindowPos` fires `WM_SIZE` on the
        //    child, which notifies `baseview` -> `EguiWindowHandler::Resized`,
        //    updating both the DX12 swapchain and egui's layout + hit testing.
        let Some(parent_rect) = win32::client_size(state.parent_hwnd) else {
            return;
        };
        let Some(child_rect) = win32::client_size(state.child_hwnd) else {
            return;
        };

        // Keep `EguiEditor`'s render scale aligned with the child HWND's live
        // Win32 DPI so `pixels_per_point`, DX12 swapchain, and `baseview` mouse
        // coordinates never diverge (even if `truce-vst3` replayed `1.0` after
        // `open()` or the host moved monitors without forwarding `WM_DPICHANGED`).
        let child_dpi_scale = win32::window_dpi_scale(state.child_hwnd);
        if (child_dpi_scale - state.last_applied_dpi_scale).abs() > 1.0e-3 {
            state.last_applied_dpi_scale = child_dpi_scale;
            self.inner.set_scale_factor(child_dpi_scale);
        }

        // Reconcile child HWND bounds with parent container bounds only when
        // the parent changed or the child still disagrees outside tolerance.
        // Guarding on `last_synced_parent` prevents fighting the renderer if
        // a host clamps or rounds the child rect by a couple of pixels.
        if state.last_synced_parent != Some(parent_rect)
            && let Some((tw, th)) = reconcile_child_physical_size(parent_rect, child_rect)
        {
            state.last_synced_parent = Some(parent_rect);
            win32::resize_child_to_fill_parent(state.child_hwnd, tw, th);
        }
    }
}

/// Convert a physical parent container size `(pw, ph)` into the logical size
/// `baseview` / `EguiEditor` expects at `child_dpi_scale`, clamped into
/// `[min, max]`.
///
/// Used when `truce-vst3` / `truce-clap` calls `Editor::set_size(w, h)` after
/// dividing physical pixels by `host_scale`, which may differ from `baseview`'s
/// `GetDpiForWindow` scale (`child_dpi_scale`). Translating `w * host_scale /
/// child_dpi_scale` prevents `EguiWindowHandler::apply_resize` from calling
/// `Window::resize` with a size that disagrees with the actual parent HWND
/// client rect and oscillating against `sync_windows_geometry`.
#[cfg(any(target_os = "windows", test))]
#[inline]
pub(crate) fn translate_logical_size_for_win32_dpi(
    host_logical: (u32, u32),
    host_scale: f64,
    child_dpi_scale: f64,
    min: (u32, u32),
    max: (u32, u32),
) -> (u32, u32) {
    let Some(hs) = sanitize_scale(host_scale) else {
        return host_logical;
    };
    let Some(cs) = sanitize_scale(child_dpi_scale) else {
        return host_logical;
    };
    if (hs - cs).abs() <= 1.0e-3 {
        return host_logical;
    }
    let ratio = hs / cs;
    let w = (f64::from(host_logical.0) * ratio).round() as u32;
    let h = (f64::from(host_logical.1) * ratio).round() as u32;
    (w.clamp(min.0.max(1), max.0), h.clamp(min.1.max(1), max.1))
}


impl<P: Params + 'static> Editor for DpiAwareEditor<P> {
    fn size(&self) -> (u32, u32) {
        self.host_logical_size
    }

    fn open(&mut self, parent: RawWindowHandle, context: PluginContext) {
        #[cfg(target_os = "windows")]
        let parent_hwnd = match parent {
            RawWindowHandle::Win32(ptr) => ptr,
            _ => std::ptr::null_mut(),
        };

        // On Windows, if the monitor work area is too compact for the full
        // 960x240 logical size at the current DPI scale (e.g. 1366x768 laptop
        // or 1080p at 175%-200%), step down the initial logical size cleanly
        // before opening the child window. Also translate the initial inner
        // logical size into `baseview`'s `GetDpiForWindow` space when the host
        // already sized the parent HWND differently (e.g. 960x240 physical at
        // 150% DPI), so the child HWND opens at the exact parent size on frame 0.
        #[cfg(target_os = "windows")]
        if !parent_hwnd.is_null() {
            let parent_dpi = win32::window_dpi_scale(parent_hwnd);
            let effective_scale = self.host_scale.unwrap_or(parent_dpi);
            if let Some((work_w, work_h)) = win32::monitor_work_area_size(parent_hwnd) {
                let (cur_w, cur_h) = self.host_logical_size;
                let (fit_w, fit_h) = fit_initial_logical_size(
                    cur_w,
                    cur_h,
                    AUTO_FIT_MIN_WIDTH,
                    AUTO_FIT_MIN_HEIGHT,
                    work_w,
                    work_h,
                    effective_scale,
                );
                if (fit_w, fit_h) != (cur_w, cur_h) {
                    self.host_logical_size = (fit_w, fit_h);
                    let _ = self.inner.set_size(fit_w, fit_h);
                    if !self.uses_system_scale {
                        self.pending_host_resize = Some((fit_w, fit_h));
                    }
                }
            }

            // If the host already gave a valid physical parent client rect
            // (e.g. FL Studio VST2/VST3 opening a 960x240 HWND on a 150% monitor,
            // or a DPI-aware host opening a 1440x360 HWND), pre-translate `inner`'s
            // initial size to the aspect-locked box inside the parent so baseview
            // creates the child HWND and DX12 swapchain at the final physical
            // dimensions on frame 0 — avoiding an extra DXGI `ResizeBuffers`
            // stall right after GPU init.
            if !self.uses_system_scale
                && let Some(parent_rect) = win32::client_size(parent_hwnd)
                && let Some((tw, th)) = fit_aspect_locked_physical_rect(
                    parent_rect,
                    crate::gui::EDITOR_WIDTH,
                    crate::gui::EDITOR_HEIGHT,
                )
            {
                let (inner_w, inner_h) = translate_logical_size_for_win32_dpi(
                    (tw, th),
                    1.0,
                    parent_dpi,
                    Editor::min_size(&self.inner),
                    Editor::max_size(&self.inner),
                );
                let _ = self.inner.set_size(inner_w, inner_h);
            }
        }

        #[cfg(target_os = "windows")]
        let ctx_for_sync = context.clone();

        self.inner.open(parent, context);
        #[cfg(target_os = "windows")]
        {
            self.is_open = true;
        }

        #[cfg(target_os = "windows")]
        if !parent_hwnd.is_null() {
            let child_hwnd = win32::find_child_hwnd(parent_hwnd);
            let child_dpi = if child_hwnd.is_null() {
                win32::window_dpi_scale(parent_hwnd)
            } else {
                win32::window_dpi_scale(child_hwnd)
            };
            self.win_state = Some(win32::Win32SyncState {
                parent_hwnd,
                child_hwnd,
                context: ctx_for_sync,
                last_synced_parent: None,
                last_applied_dpi_scale: child_dpi,
            });
            // Immediately fit child to parent if the host already sized its
            // container before `attached` / `effEditOpen` (e.g. FL Studio VST2
            // or VST3 with `DPI aware` enabled).
            if !child_hwnd.is_null()
                && let (Some(parent_rect), Some(child_rect)) =
                    (win32::client_size(parent_hwnd), win32::client_size(child_hwnd))
                && let Some((tw, th)) = reconcile_child_physical_size(parent_rect, child_rect)
            {
                if let Some(st) = &mut self.win_state {
                    st.last_synced_parent = Some(parent_rect);
                }
                win32::resize_child_to_fill_parent(child_hwnd, tw, th);
            }
        }
    }

    fn close(&mut self) {
        #[cfg(target_os = "windows")]
        {
            self.is_open = false;
            self.win_state = None;
            self.pending_host_resize = None;
        }
        self.inner.close();
        let (lw, lh) = self.host_logical_size;
        let _ = self.inner.set_size(lw, lh);
    }

    fn idle(&mut self, dt: Duration) {
        self.inner.idle(dt);
        #[cfg(target_os = "windows")]
        self.sync_windows_geometry();
    }

    fn wants_idle(&self) -> bool {
        // On Windows we need the lightweight host UI-thread idle tick so we can
        // keep the child HWND synced to the host parent container and deliver
        // deferred `request_resize` calls after `setContentScaleFactor`.
        #[cfg(target_os = "windows")]
        {
            true
        }
        #[cfg(not(target_os = "windows"))]
        {
            self.inner.wants_idle()
        }
    }

    fn set_size(&mut self, width: u32, height: u32) -> bool {
        if width == 0 || height == 0 {
            return false;
        }
        self.host_logical_size = (width, height);

        #[cfg(target_os = "windows")]
        let (inner_w, inner_h) = if let Some(st) = &self.win_state {
            let hwnd = if st.child_hwnd.is_null() {
                st.parent_hwnd
            } else {
                st.child_hwnd
            };
            let child_dpi = win32::window_dpi_scale(hwnd);
            let host_scale = self.host_scale.unwrap_or(1.0);
            translate_logical_size_for_win32_dpi(
                (width, height),
                host_scale,
                child_dpi,
                Editor::min_size(&self.inner),
                Editor::max_size(&self.inner),
            )
        } else {
            (width, height)
        };
        #[cfg(not(target_os = "windows"))]
        let (inner_w, inner_h) = (width, height);

        let accepted = self.inner.set_size(inner_w, inner_h);
        #[cfg(target_os = "windows")]
        if accepted && let Some(st) = &mut self.win_state {
            st.last_synced_parent = None;
        }
        accepted
    }

    fn can_resize(&self) -> bool {
        self.inner.can_resize()
    }

    fn can_maximize(&self) -> bool {
        self.inner.can_maximize()
    }

    fn min_size(&self) -> (u32, u32) {
        Editor::min_size(&self.inner)
    }

    fn max_size(&self) -> (u32, u32) {
        Editor::max_size(&self.inner)
    }

    fn size_increment(&self) -> Option<(u32, u32)> {
        Editor::size_increment(&self.inner)
    }

    fn aspect_ratio(&self) -> Option<(u32, u32)> {
        Editor::aspect_ratio(&self.inner)
    }

    fn prefers_pow2(&self) -> bool {
        Editor::prefers_pow2(&self.inner)
    }

    fn set_scale_factor(&mut self, factor: f64) {
        let Some(scale) = sanitize_scale(factor) else {
            return;
        };

        #[cfg(target_os = "windows")]
        {
            let prev = self.host_scale;
            self.host_scale = Some(scale);

            // While a Win32 baseview child HWND is open, keep `EguiEditor`'s
            // internal scale synced to `GetDpiForWindow(child_hwnd)` rather than
            // letting a stale/default `1.0` from `truce-vst3`'s post-open replay
            // fight baseview's `SystemScaleFactor` coordinate space.
            let child_dpi = self.win_state.as_ref().map(|st| {
                let hwnd = if st.child_hwnd.is_null() {
                    st.parent_hwnd
                } else {
                    st.child_hwnd
                };
                win32::window_dpi_scale(hwnd)
            });
            let inner_scale = effective_win32_egui_scale(scale, child_dpi);
            self.inner.set_scale_factor(inner_scale);
            if let Some(st) = &mut self.win_state {
                st.last_applied_dpi_scale = inner_scale;
            }
            if let Some(target) = pending_scale_resize_target(
                self.is_open,
                self.uses_system_scale,
                prev,
                scale,
                self.host_logical_size,
            ) {
                self.pending_host_resize = Some(target);
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            self.inner.set_scale_factor(scale);
        }
    }

    fn set_uses_system_scale(&mut self, yes: bool) {
        #[cfg(target_os = "windows")]
        {
            self.uses_system_scale = yes;
        }
        self.inner.set_uses_system_scale(yes);
    }

    fn state_changed(&mut self) {
        self.inner.state_changed();
    }

    fn screenshot(&mut self, params: Arc<dyn truce::params::Params>) -> Option<(Vec<u8>, u32, u32)> {
        self.inner.screenshot(params)
    }
}

#[cfg(target_os = "windows")]
mod win32 {
    use std::ffi::c_void;
    use truce::prelude::PluginContext;

    pub(super) struct Win32SyncState {
        pub(super) parent_hwnd: *mut c_void,
        pub(super) child_hwnd: *mut c_void,
        pub(super) context: PluginContext,
        pub(super) last_synced_parent: Option<(u32, u32)>,
        pub(super) last_applied_dpi_scale: f64,
    }

    // SAFETY: `Win32SyncState` contains raw `HWND` pointers only accessed on the
    // host GUI thread inside `Editor::open` / `idle` / `close` (same guarantee as
    // `EguiEditor`'s own `baseview::WindowHandle`).
    unsafe impl Send for Win32SyncState {}

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct MonitorInfo {
        cb_size: u32,
        rc_monitor: Rect,
        rc_work: Rect,
        dw_flags: u32,
    }

    const GW_CHILD: u32 = 5;
    const GW_HWNDNEXT: u32 = 2;
    const MONITOR_DEFAULTTONEAREST: u32 = 2;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const SWP_NOOWNERZORDER: u32 = 0x0200;

    unsafe extern "system" {
        fn GetClientRect(hwnd: *mut c_void, rect: *mut Rect) -> i32;
        fn GetWindow(hwnd: *mut c_void, cmd: u32) -> *mut c_void;
        fn SetWindowPos(
            hwnd: *mut c_void,
            hwnd_insert_after: *mut c_void,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            flags: u32,
        ) -> i32;
        fn GetDpiForWindow(hwnd: *mut c_void) -> u32;
        fn GetDpiForSystem() -> u32;
        fn MonitorFromWindow(hwnd: *mut c_void, dw_flags: u32) -> *mut c_void;
        fn GetMonitorInfoW(hmonitor: *mut c_void, lpmi: *mut MonitorInfo) -> i32;
    }

    /// Physical client rect `(width, height)` of `hwnd`.
    pub(super) fn client_size(hwnd: *mut c_void) -> Option<(u32, u32)> {
        if hwnd.is_null() {
            return None;
        }
        let mut rect = Rect::default();
        // SAFETY: `hwnd` is a valid Win32 window handle on the GUI thread.
        if unsafe { GetClientRect(hwnd, &raw mut rect) } == 0 {
            return None;
        }
        let w = u32::try_from(rect.right - rect.left).ok()?;
        let h = u32::try_from(rect.bottom - rect.top).ok()?;
        (w > 0 && h > 0).then_some((w, h))
    }

    /// Find the plugin's baseview child HWND inside `parent_hwnd`.
    /// Baseview appends its `WS_CHILD` window under `parent_hwnd`; if the host
    /// has no other children there is only one child, otherwise take the last
    /// child added (baseview creates it during `inner.open`).
    pub(super) fn find_child_hwnd(parent_hwnd: *mut c_void) -> *mut c_void {
        if parent_hwnd.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: Win32 child-window traversal on the GUI thread.
        let mut child = unsafe { GetWindow(parent_hwnd, GW_CHILD) };
        let mut last = child;
        while !child.is_null() {
            last = child;
            child = unsafe { GetWindow(child, GW_HWNDNEXT) };
        }
        last
    }

    /// Resize and pin `child_hwnd` at `(0, 0)` with physical size `(w, h)`.
    pub(super) fn resize_child_to_fill_parent(child_hwnd: *mut c_void, w: u32, h: u32) {
        if child_hwnd.is_null() || w == 0 || h == 0 {
            return;
        }
        let Ok(cx) = i32::try_from(w) else {
            return;
        };
        let Ok(cy) = i32::try_from(h) else {
            return;
        };
        // SAFETY: `SetWindowPos` on our child HWND on the GUI thread.
        unsafe {
            let _ = SetWindowPos(
                child_hwnd,
                std::ptr::null_mut(),
                0,
                0,
                cx,
                cy,
                SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
            );
        }
    }

    /// Query the DPI scale factor of `hwnd` (`dpi / 96.0`), falling back to system DPI.
    pub(super) fn window_dpi_scale(hwnd: *mut c_void) -> f64 {
        let dpi = if hwnd.is_null() {
            // SAFETY: pure Win32 query.
            unsafe { GetDpiForSystem() }
        } else {
            // SAFETY: pure Win32 query.
            let d = unsafe { GetDpiForWindow(hwnd) };
            if d == 0 {
                unsafe { GetDpiForSystem() }
            } else {
                d
            }
        };
        if dpi == 0 {
            1.0
        } else {
            f64::from(dpi) / 96.0
        }
    }

    /// Physical `(width, height)` of the work area on the monitor containing `hwnd`.
    pub(super) fn monitor_work_area_size(hwnd: *mut c_void) -> Option<(u32, u32)> {
        if hwnd.is_null() {
            return None;
        }
        // SAFETY: standard Win32 monitor query on the GUI thread.
        let mon = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
        if mon.is_null() {
            return None;
        }
        let mut info = MonitorInfo {
            cb_size: std::mem::size_of::<MonitorInfo>() as u32,
            rc_monitor: Rect::default(),
            rc_work: Rect::default(),
            dw_flags: 0,
        };
        if unsafe { GetMonitorInfoW(mon, &raw mut info) } == 0 {
            return None;
        }
        let w = u32::try_from(info.rc_work.right - info.rc_work.left).ok()?;
        let h = u32::try_from(info.rc_work.bottom - info.rc_work.top).ok()?;
        (w > 0 && h > 0).then_some((w, h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_scale_rejects_invalid_and_clamps_extremes() {
        assert_eq!(sanitize_scale(f64::NAN), None);
        assert_eq!(sanitize_scale(f64::INFINITY), None);
        assert_eq!(sanitize_scale(0.0), None);
        assert_eq!(sanitize_scale(-1.5), None);
        assert_eq!(sanitize_scale(0.1), Some(0.25));
        assert_eq!(sanitize_scale(1.5), Some(1.5));
        assert_eq!(sanitize_scale(16.0), Some(8.0));
    }

    #[test]
    fn initial_logical_size_keeps_default_when_monitor_has_headroom() {
        // Standard 1080p @ 100%: 960 <= 1920*0.85 (1632)
        assert_eq!(
            fit_initial_logical_size(960, 240, 480, 120, 1920, 1040, 1.0),
            (960, 240)
        );
        // 1080p @ 150%: physical 960*1.5 = 1440 <= 1632 -> stays full 960x240 logical
        assert_eq!(
            fit_initial_logical_size(960, 240, 480, 120, 1920, 1040, 1.5),
            (960, 240)
        );
        // 4K @ 200%: physical 1920 <= 3264 -> stays full 960x240 logical
        assert_eq!(
            fit_initial_logical_size(960, 240, 480, 120, 3840, 2100, 2.0),
            (960, 240)
        );
    }

    #[test]
    fn initial_logical_size_shrinks_proportionally_on_small_or_high_dpi_laptop() {
        // 1366x768 laptop @ 150% DPI: physical 960*1.5=1440 > 1366!
        // Must fit within 85% of 1366 = 1161px -> 1161 / 1.5 = 774 -> aligned to 4:1 => 772x193.
        let (w, h) = fit_initial_logical_size(960, 240, 480, 120, 1366, 728, 1.5);
        assert_eq!(w, 772);
        assert_eq!(h, 193);
        assert_eq!(w, h * 4);
        assert!((f64::from(w) * 1.5) <= 1366.0 * 0.85 + 1.0);

        // 1920x1080 laptop @ 200% DPI: physical 960*2=1920 > 1920*0.85 (1632)
        // Must fit within 1632 / 2.0 = 816 -> 816x204.
        let (w2, h2) = fit_initial_logical_size(960, 240, 480, 120, 1920, 1032, 2.0);
        assert_eq!(w2, 816);
        assert_eq!(h2, 204);
        assert_eq!(w2, h2 * 4);
    }

    #[test]
    fn initial_logical_size_respects_min_floor() {
        let (w, h) = fit_initial_logical_size(960, 240, 480, 120, 800, 600, 2.0);
        assert_eq!((w, h), (480, 120));
    }

    #[test]
    fn reconcile_child_detects_fl_studio_dpi_overflow() {
        // FL Studio parent is 960x240 while baseview scaled child to 1440x360 at 150% DPI.
        assert_eq!(
            reconcile_child_physical_size((960, 240), (1440, 360)),
            Some((960, 240))
        );
        // Once matched, no resize needed.
        assert_eq!(reconcile_child_physical_size((960, 240), (960, 240)), None);
        // Degenerate hidden/minimized parent rect is ignored.
        assert_eq!(reconcile_child_physical_size((0, 0), (960, 240)), None);
        // Non-4:1 parent container (e.g. 1000x300 with host chrome) targets the
        // aspect-locked 4:1 box (1000x250) so EguiEditor's aspect corrector
        // never fights SetWindowPos into a resize oscillation loop.
        assert_eq!(
            reconcile_child_physical_size((1000, 300), (960, 240)),
            Some((1000, 250))
        );
        assert_eq!(reconcile_child_physical_size((1000, 300), (1000, 250)), None);
        // Sub-pixel rounding (±1-2px) inside parent bounds does not trigger a resize.
        assert_eq!(reconcile_child_physical_size((960, 240), (959, 240)), None);
        // Overflowing by even 1px outside the parent always reconciles.
        assert_eq!(
            reconcile_child_physical_size((960, 240), (961, 240)),
            Some((960, 240))
        );
    }

    #[test]
    fn min_size_allows_960x240_physical_container_up_to_400_percent_dpi() {
        // Under a 1.0x physical container (960x240) on a 150%-300% DPI monitor,
        // `EguiWindowHandler`'s `ResizeCorrector` computes `logical = physical / dpi`.
        // `MIN_EDITOR_WIDTH` / `MIN_EDITOR_HEIGHT` must stay <= that logical extent
        // so `ResizeCorrector` never clamps back up above the parent container.
        for scale in [1.25_f64, 1.5, 1.75, 2.0, 2.5, 3.0] {
            let logical_w = (960.0 / scale).round() as u32;
            let logical_h = (240.0 / scale).round() as u32;
            assert!(
                logical_w >= MIN_EDITOR_WIDTH && logical_h >= MIN_EDITOR_HEIGHT,
                "at {scale}x DPI, logical {logical_w}x{logical_h} fell below min {MIN_EDITOR_WIDTH}x{MIN_EDITOR_HEIGHT}"
            );
        }
    }

    #[test]
    fn scale_change_while_open_requests_host_resize_only_in_plugin_mode() {
        // First scale factor after open (e.g. FL Studio sending 1.5x after attach):
        assert_eq!(
            pending_scale_resize_target(true, false, None, 1.5, (960, 240)),
            Some((960, 240))
        );
        // Default 1.0x with no prior scale does not spuriously resize:
        assert_eq!(
            pending_scale_resize_target(true, false, None, 1.0, (960, 240)),
            None
        );
        // Monitor move from 1.5x -> 1.0x must notify host:
        assert_eq!(
            pending_scale_resize_target(true, false, Some(1.5), 1.0, (960, 240)),
            Some((960, 240))
        );
        // Same scale repeated is a no-op:
        assert_eq!(
            pending_scale_resize_target(true, false, Some(1.5), 1.5, (960, 240)),
            None
        );
        // Standalone (`uses_system_scale == true`) and closed editors do not request host resize:
        assert_eq!(
            pending_scale_resize_target(true, true, Some(1.0), 1.5, (960, 240)),
            None
        );
        assert_eq!(
            pending_scale_resize_target(false, false, Some(1.0), 1.5, (960, 240)),
            None
        );
    }

    #[test]
    fn win32_effective_scale_prefers_live_child_dpi_over_stale_host_replay() {
        // When the window isn't open yet (e.g. headless screenshots / pre-open),
        // honor the host / CLI scale directly.
        assert_eq!(effective_win32_egui_scale(2.0, None), 2.0);
        // Once open on Windows, keep egui's pixels_per_point locked to baseview's
        // GetDpiForWindow scale even if truce-vst3 replays host_scale=1.0 after open().
        assert_eq!(effective_win32_egui_scale(1.0, Some(1.5)), 1.5);
        assert_eq!(effective_win32_egui_scale(1.5, Some(1.5)), 1.5);
        assert_eq!(effective_win32_egui_scale(1.5, Some(1.0)), 1.0);
    }

    #[test]
    fn set_size_translation_prevents_overflow_when_host_scale_diverges_from_monitor_dpi() {
        // Host says host_scale=1.0 and commits physical 960x240 -> logical 960x240.
        // Monitor DPI is 1.5x (baseview scales logical * 1.5).
        // Translating to 640x160 makes baseview size the child to 640*1.5 = 960x240
        // (exact match with the host parent HWND, zero clipping, zero oscillation).
        assert_eq!(
            translate_logical_size_for_win32_dpi(
                (960, 240),
                1.0,
                1.5,
                (MIN_EDITOR_WIDTH, MIN_EDITOR_HEIGHT),
                (MAX_EDITOR_WIDTH, MAX_EDITOR_HEIGHT),
            ),
            (640, 160)
        );
        // Matching scales pass through untouched.
        assert_eq!(
            translate_logical_size_for_win32_dpi(
                (960, 240),
                1.5,
                1.5,
                (MIN_EDITOR_WIDTH, MIN_EDITOR_HEIGHT),
                (MAX_EDITOR_WIDTH, MAX_EDITOR_HEIGHT),
            ),
            (960, 240)
        );
    }

    #[test]
    fn dpi_aware_editor_reports_expected_bounds_and_updates_host_size() {
        let params = Arc::new(crate::MixboxParams::default());
        let mut ed = crate::Mixbox::editor(params);
        assert!(ed.can_resize());
        assert_eq!(ed.size(), (960, 240));
        assert_eq!(ed.min_size(), (MIN_EDITOR_WIDTH, MIN_EDITOR_HEIGHT));
        assert_eq!(ed.max_size(), (MAX_EDITOR_WIDTH, MAX_EDITOR_HEIGHT));
        assert_eq!(ed.aspect_ratio(), Some((960, 240)));
        assert!(ed.set_size(640, 160));
        assert_eq!(ed.size(), (640, 160));
        assert!(!ed.set_size(0, 160));
        assert_eq!(ed.size(), (640, 160));
    }
}
