pub mod dpi;
pub mod dsp;
pub mod gui;

use std::sync::Arc;
use truce::prelude::*;
use truce_egui::EguiEditor;

use crate::dpi::{
    DpiAwareEditor, MAX_EDITOR_HEIGHT, MAX_EDITOR_WIDTH, MIN_EDITOR_HEIGHT, MIN_EDITOR_WIDTH,
};
use crate::dsp::{MixboxDsp, SaturationMode, UiTelemetry};
use crate::gui::{EDITOR_HEIGHT, EDITOR_WIDTH, MixboxUi};

#[derive(Params)]
pub struct MixboxParams {
    /// Band 1: 2.42 kHz (2428 Hz) Peaking cut — `0.0 dB` to `-1.0 dB`.
    #[param(
        name = "2.42 kHz Cut",
        short_name = "2.42k",
        range = "linear(-1.0, 0.0)",
        default = 0.0,
        unit = "dB",
        smooth = "exp(15)",
        format = "format_eq_db",
        parse = "parse_db"
    )]
    pub mid_eq_db: FloatParam,

    /// Band 2: 5.14 kHz (5143 Hz) High Shelf boost — `0.0 dB` to `+1.0 dB`.
    #[param(
        name = "5.14 kHz Shelf",
        short_name = "5.14k",
        range = "linear(0.0, 1.0)",
        default = 0.0,
        unit = "dB",
        smooth = "exp(15)",
        format = "format_eq_db",
        parse = "parse_db"
    )]
    pub high_eq_db: FloatParam,

    /// 4-position saturation mode: Off (clean EQ), Presence (Dynamic Triode 3D),
    /// Airy (Dynamic Push-Pull), and Both (Presence + Airy in parallel), each at 8x / HQ 16x.
    #[param(name = "Saturation", short_name = "Sat")]
    pub saturation: EnumParam<SaturationMode>,

    /// Saturation blend amount (`0%` to `100%`, default `100%` matching calibrated full saturation).
    #[param(
        name = "Saturation Amount",
        short_name = "SatAmt",
        range = "linear(0.0, 100.0)",
        default = 100.0,
        unit = "%",
        smooth = "exp(15)",
        format = "format_percent",
        parse = "parse_percent"
    )]
    pub saturation_amount: FloatParam,

    /// Switch the 1185.8 Hz 6 dB/oct Frequency Splitter between Minimum Phase (0 latency)
    /// and Linear Phase (128-sample symmetric FIR with host PDC).
    #[param(name = "Linear Phase", short_name = "LinPh", default = false)]
    pub linear_phase: BoolParam,

    /// Toggle tube saturation oversampling (Presence & Airy) between 8x (low CPU)
    /// and HQ 16x (extended HF openness on dynamic Miller capacitance & harmonics).
    #[param(name = "HQ 16x", short_name = "HQ16x", default = false)]
    pub hq_oversampling: BoolParam,

    /// Post-AGC Output Trim (`-6.0` to `+6.0 dB`, default `0.0 dB`).
    #[param(
        name = "Out Trim",
        short_name = "Trim",
        range = "linear(-6.0, 6.0)",
        default = 0.0,
        unit = "dB",
        smooth = "exp(10)",
        format = "format_trim_db",
        parse = "parse_db"
    )]
    pub out_trim_db: FloatParam,

    /// Engage smoothed K-weighted (ITU-R BS.1770-4) automatic gain staging (`true` by default).
    #[param(name = "Auto Gain", short_name = "AGC", default = true)]
    pub agc_enabled: BoolParam,

    /// Master Bypass toggle (host bypass flag).
    #[param(name = "Bypass", short_name = "Byp", default = false, flags = "bypass")]
    pub bypass: BoolParam,

    /// Output peak meters (L / R).
    #[meter]
    pub meter_l: MeterSlot,
    #[meter]
    pub meter_r: MeterSlot,
    /// AGC gain readout normalized to `[0.0, 1.0]` covering `[-3.0, +3.0] dB`
    /// (`0.5` = `0.0 dB`), so separate-instance UIs (LV2) receive live AGC telemetry.
    #[meter]
    pub meter_agc: MeterSlot,

    /// Lock-free telemetry for the faceplate UI.
    #[skip]
    pub telemetry: Arc<UiTelemetry>,
}

impl MixboxParams {
    fn format_eq_db(&self, value: f64) -> String {
        if value.abs() < 0.005 {
            "0.00 dB".to_owned()
        } else {
            format!("{value:+.2} dB")
        }
    }

    fn format_trim_db(&self, value: f64) -> String {
        if value.abs() < 0.05 {
            "0.0 dB".to_owned()
        } else {
            format!("{value:+.1} dB")
        }
    }

    fn parse_db(&self, text: &str) -> Option<f64> {
        let cleaned = text.trim().trim_end_matches("dB").trim_end_matches("db").trim();
        cleaned.parse::<f64>().ok()
    }

    fn format_percent(&self, value: f64) -> String {
        format!("{:.0}%", value.round())
    }

    fn parse_percent(&self, text: &str) -> Option<f64> {
        text.trim().trim_end_matches('%').trim().parse::<f64>().ok()
    }
}

pub use MixboxParamsParamId as P;

pub struct Mixbox;

impl PluginLogic for Mixbox {
    type Params = MixboxParams;
    type DspState = MixboxDsp;

    fn init(params: &Self::Params, _cx: &InitContext) -> Self::DspState {
        let mut dsp = MixboxDsp::default();
        dsp.reset_for_rate(
            44_100.0,
            params.linear_phase.value(),
            params.saturation.value(),
            f64::from(params.mid_eq_db.value()),
            f64::from(params.high_eq_db.value()),
        );
        dsp
    }

    fn bus_layouts() -> Vec<BusLayout> {
        BusLayout::stereo_and_mono()
    }

    fn latency(state: &Self::DspState) -> u32 {
        state.latency_samples()
    }

    fn reset(state: &mut Self::DspState, params: &Self::Params, config: &AudioConfig) {
        state.reset_for_rate(
            config.sample_rate,
            params.linear_phase.value(),
            params.saturation.value(),
            f64::from(params.mid_eq_db.value()),
            f64::from(params.high_eq_db.value()),
        );
    }

    fn process(
        state: &mut Self::DspState,
        params: &Self::Params,
        buffer: &mut AudioBuffer,
        _events: &EventList,
        context: &mut ProcessContext,
    ) -> ProcessStatus {
        state.process_block(
            buffer,
            &params.mid_eq_db,
            &params.high_eq_db,
            &params.saturation_amount,
            &params.out_trim_db,
            params.saturation.value(),
            params.linear_phase.value(),
            params.hq_oversampling.value(),
            params.agc_enabled.value(),
            params.bypass.value(),
            &params.telemetry,
        );

        let (out_l, out_r) = params.telemetry.out_peaks();
        let agc_norm = (0.1 + 0.8 * ((params.telemetry.agc_gain_db() + 3.0) / 6.0)).clamp(0.1, 0.9);
        context.set_meter(P::MeterL, out_l);
        context.set_meter(P::MeterR, out_r);
        context.set_meter(P::MeterAgc, agc_norm);
        ProcessStatus::Normal
    }

    fn editor(params: Arc<MixboxParams>) -> Box<dyn Editor> {
        let egui_editor = EguiEditor::with_ui(
            params,
            (EDITOR_WIDTH, EDITOR_HEIGHT),
            MixboxUi::default(),
        )
        .resizable(true)
        .min_size((MIN_EDITOR_WIDTH, MIN_EDITOR_HEIGHT))
        .max_size((MAX_EDITOR_WIDTH, MAX_EDITOR_HEIGHT))
        .aspect_ratio(Some((EDITOR_WIDTH, EDITOR_HEIGHT)));

        DpiAwareEditor::new(egui_editor).into_editor()
    }
}

truce::plugin! {
    logic: Mixbox,
    params: MixboxParams,
}

truce::enable_rt_paranoid!();

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;
    use std::time::Duration;
    use truce::core::PluginRuntime;
    use truce_test::{InputSource, assert_no_audio_alloc, assertions, driver};

    fn sine_rms(samples: &[f32], skip: usize) -> f64 {
        let slice = &samples[skip.min(samples.len())..];
        if slice.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = slice.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        (sum_sq / slice.len() as f64).sqrt()
    }

    /// Compute harmonic magnitude at `target_hz` via Goertzel/DFT projection.
    fn tone_magnitude(samples: &[f32], skip: usize, freq_hz: f64, sr: f64) -> f64 {
        let slice = &samples[skip.min(samples.len())..];
        let n = slice.len() as f64;
        let w = 2.0 * std::f64::consts::PI * freq_hz / sr;
        let (mut re, mut im) = (0.0, 0.0);
        for (k, &x) in slice.iter().enumerate() {
            let phase = w * k as f64;
            re += f64::from(x) * phase.cos();
            im -= f64::from(x) * phase.sin();
        }
        2.0 * re.hypot(im) / n
    }

    #[test]
    fn clean_flat_passthrough_has_unity_gain_and_no_nans() {
        let result = driver!(Plugin)
            .sample_rate(48_000.0)
            .duration(Duration::from_millis(600))
            .input(InputSource::Generator(Box::new(|frame, sr| {
                0.25 * (TAU * 1000.0 * frame as f32 / sr as f32).sin()
            })))
            .run();

        assertions::assert_nonzero(&result);
        assertions::assert_no_nans(&result);
        assertions::assert_peak_below(&result, 0.30);

        let rms_out = sine_rms(&result.output[0], 12_000);
        let expected_rms = 0.25 / std::f64::consts::SQRT_2;
        assert!(
            (rms_out - expected_rms).abs() < 0.005,
            "expected unity RMS {expected_rms:.5}, got {rms_out:.5}"
        );
    }

    #[test]
    fn eq_bands_shape_2428hz_cut_and_5143hz_shelf_relative_to_100hz() {
        // Test the EQ tilt shape by comparing 2428 Hz and 5143 Hz response when both bands are engaged.
        let run_tone = |freq_hz: f32, mid_norm: f64, high_norm: f64| -> f64 {
            let result = driver!(Plugin)
                .sample_rate(48_000.0)
                .duration(Duration::from_millis(800))
                .set_param(P::MidEqDb, mid_norm)
                .set_param(P::HighEqDb, high_norm)
                // Feed two-tone signal (200 Hz anchor + probe freq) so AGC preserves tilt between tones
                .input(InputSource::Generator(Box::new(move |frame, sr| {
                    let t = frame as f32 / sr as f32;
                    0.20 * (TAU * 200.0 * t).sin() + 0.08 * (TAU * freq_hz * t).sin()
                })))
                .run();
            assertions::assert_no_nans(&result);
            let m_anchor = tone_magnitude(&result.output[0], 24_000, 200.0, 48_000.0);
            let m_probe = tone_magnitude(&result.output[0], 24_000, f64::from(freq_hz), 48_000.0);
            20.0 * (m_probe / m_anchor).log10()
        };

        let base_mid = run_tone(2428.0, 1.0, 0.0); // mid = 0 dB (norm 1.0), high = 0 dB (norm 0.0)
        let cut_mid = run_tone(2428.0, 0.0, 0.0); // mid = -1.0 dB (norm 0.0)
        let delta_mid = cut_mid - base_mid;
        assert!(
            (delta_mid - (-1.0)).abs() < 0.12,
            "expected ~-1.0 dB at 2428 Hz, got {delta_mid:+.3} dB"
        );

        let base_high = run_tone(10_000.0, 1.0, 0.0);
        let boost_high = run_tone(10_000.0, 1.0, 1.0); // high = +1.0 dB (norm 1.0)
        let delta_high = boost_high - base_high;
        assert!(
            (delta_high - 1.0).abs() < 0.15,
            "expected ~+1.0 dB shelf at 10 kHz, got {delta_high:+.3} dB"
        );
    }

    #[test]
    fn saturation_amount_scales_harmonics_from_clean_0_to_full_100() {
        let sr = 48_000.0;
        let measure = |sat_norm: f64, amt_norm: f64| -> (f64, f64) {
            let result = driver!(Plugin)
                .sample_rate(sr)
                .duration(Duration::from_millis(600))
                .set_param(P::Saturation, sat_norm)
                .set_param(P::SaturationAmount, amt_norm)
                .set_param(P::AgcEnabled, 0.0)
                .input(InputSource::Generator(Box::new(|frame, sample_rate| {
                    0.45 * (TAU * 2000.0 * frame as f32 / sample_rate as f32).sin()
                })))
                .run();
            assertions::assert_no_nans(&result);
            let window = &result.output[0][16_008..16_008 + 11_520];
            let h1 = tone_magnitude(window, 0, 2000.0, sr);
            let h2 = tone_magnitude(window, 0, 4000.0, sr);
            let h3 = tone_magnitude(window, 0, 6000.0, sr);
            (h2 / h1.max(1e-12), h3 / h1.max(1e-12))
        };

        // Presence: 0% is clean, 50% is half of 100%, and 100% is default
        let (pres_0_h2, pres_0_h3) = measure(1.0 / 3.0, 0.0);
        let (pres_50_h2, _) = measure(1.0 / 3.0, 0.5);
        let (pres_100_h2, _) = measure(1.0 / 3.0, 1.0);
        assert!(
            pres_0_h2 < 1e-5 && pres_0_h3 < 1e-5,
            "Presence at 0% amount must be clean: h2={pres_0_h2:.8}, h3={pres_0_h3:.8}"
        );
        let pres_ratio = pres_50_h2 / pres_100_h2.max(1e-12);
        assert!(
            (pres_ratio - 0.5).abs() < 0.03,
            "Presence at 50% should be ~0.5x of 100% H2, got {pres_ratio:.4}"
        );

        // Airy: 0% is clean, 50% is half of 100%
        let (airy_0_h2, airy_0_h3) = measure(2.0 / 3.0, 0.0);
        let (_, airy_50_h3) = measure(2.0 / 3.0, 0.5);
        let (_, airy_100_h3) = measure(2.0 / 3.0, 1.0);
        assert!(
            airy_0_h2 < 1e-5 && airy_0_h3 < 1e-5,
            "Airy at 0% amount must be clean: h2={airy_0_h2:.8}, h3={airy_0_h3:.8}"
        );
        let airy_ratio = airy_50_h3 / airy_100_h3.max(1e-12);
        assert!(
            (airy_ratio - 0.5).abs() < 0.03,
            "Airy at 50% should be ~0.5x of 100% H3, got {airy_ratio:.4}"
        );
    }

    #[test]
    fn presence_and_airy_modes_generate_distinct_subtle_harmonics() {
        let measure = |sat_norm: f64| -> (f64, f64, f64) {
            let result = driver!(Plugin)
                .sample_rate(48_000.0)
                .duration(Duration::from_millis(600))
                .set_param(P::Saturation, sat_norm)
                .input(InputSource::Generator(Box::new(|frame, sr| {
                    0.45 * (TAU * 2000.0 * frame as f32 / sr as f32).sin()
                })))
                .run();
            assertions::assert_no_nans(&result);
            // Exact integer multiple of 24 samples (one 2 kHz period at 48 kHz): 24 * 480 = 11520 samples.
            let window = &result.output[0][16_008..16_008 + 11_520];
            let h1 = tone_magnitude(window, 0, 2000.0, 48_000.0);
            let h2 = tone_magnitude(window, 0, 4000.0, 48_000.0);
            let h3 = tone_magnitude(window, 0, 6000.0, 48_000.0);
            (h1, h2 / h1.max(1e-12), h3 / h1.max(1e-12))
        };

        let (_, off_h2, off_h3) = measure(0.0);
        let (_, pres_h2, pres_h3) = measure(1.0 / 3.0);
        let (_, airy_h2, airy_h3) = measure(2.0 / 3.0);
        let (_, both_h2, both_h3) = measure(1.0);

        // Clean mode produces zero harmonic distortion (only f32 quantization noise)
        assert!(
            off_h2 < 1e-5 && off_h3 < 1e-5,
            "Off mode not clean: h2={off_h2:.8}, h3={off_h3:.8}"
        );
        // Presence (Bipolar asymmetric) generates subtle even (H2) + odd (H3) tube harmonics
        assert!(
            pres_h2 > 1e-4 && pres_h2 < 0.01 && pres_h3 > 1e-5,
            "Presence harmonics out of subtle tube range: h2={pres_h2:.6}, h3={pres_h3:.6}"
        );
        // Airy (Unipolar symmetric) generates predominantly odd harmonics (H3 >> H2)
        assert!(
            airy_h3 > airy_h2 * 10.0 && airy_h3 > 1e-5 && airy_h3 < 0.01,
            "Airy should be predominantly odd harmonics: h2={airy_h2:.6}, h3={airy_h3:.6}"
        );
        // Distinct harmonic profiles between Presence (asymmetric) & Airy (symmetric)
        assert!(
            pres_h2 > airy_h2 * 10.0,
            "Presence (bipolar) should have much stronger H2 than Airy (unipolar): pres={pres_h2:.6} vs airy={airy_h2:.6}"
        );
        // Both engages Presence + Airy in parallel: preserves strong even H2 and lifts odd H3 over Airy alone, while remaining subtle
        assert!(
            both_h2 > airy_h2 * 10.0 && both_h3 > airy_h3 && both_h2 < 0.015 && both_h3 < 0.015,
            "Both mode should combine Presence + Airy subtly: h2={both_h2:.6}, h3={both_h3:.6} (pres_h2={pres_h2:.6}, airy_h3={airy_h3:.6})"
        );
    }

    #[test]
    fn tube_modes_exhibit_dynamic_memory_under_transient_bursts() {
        // Verify that both Presence and Airy (8x / HQ 16x) behave dynamically (bias shift & B+ sag
        // evolution + post-burst recovery memory) rather than as static memoryless waveshapers.
        // Disable AGC so we observe pure tube dynamic response cleanly.
        let sr = 48_000.0;
        let run_burst = |sat_norm: f64| -> Vec<f32> {
            let result = driver!(Plugin)
                .sample_rate(sr)
                .duration(Duration::from_millis(450))
                .set_param(P::Saturation, sat_norm)
                .set_param(P::AgcEnabled, 0.0)
                .input(InputSource::Generator(Box::new(|frame, sr_f| {
                    let t = frame as f32 / sr_f as f32;
                    let amp = if (0.10..0.28).contains(&t) { 0.65 } else { 0.12 };
                    amp * (TAU * 2000.0 * t).sin()
                })))
                .run();
            assertions::assert_no_nans(&result);
            result.output[0].clone()
        };

        // 24 samples = 1 exact cycle of 2 kHz at 48 kHz; 10 cycles = 240 samples = 5 ms.
        let win_h = |buf: &[f32], start_ms: f64, cycles: usize, harm_hz: f64| -> f64 {
            let s = ((start_ms * 0.001 * sr) as usize / 24) * 24;
            let len = cycles * 24;
            tone_magnitude(&buf[s..s + len], 0, harm_hz, sr)
        };

        // 1. Presence (8x): H2 ratio blooms dynamically from onset transient (100 ms) to settled sustain (230 ms),
        //    and post-burst bias/sag memory retains elevated harmonic character immediately after release (282 ms)
        //    compared to quiet steady-state (70 ms).
        let pres = run_burst(1.0 / 3.0);
        let pres_h2_quiet = win_h(&pres, 70.0, 20, 4000.0) / win_h(&pres, 70.0, 20, 2000.0);
        let pres_h2_onset = win_h(&pres, 100.0, 8, 4000.0) / win_h(&pres, 100.0, 8, 2000.0);
        let pres_h2_sustain = win_h(&pres, 230.0, 20, 4000.0) / win_h(&pres, 230.0, 20, 2000.0);
        let pres_h2_post = win_h(&pres, 282.0, 10, 4000.0) / win_h(&pres, 282.0, 10, 2000.0);
        assert!(
            pres_h2_sustain > pres_h2_onset * 1.10,
            "Presence H2 should bloom dynamically from transient onset ({pres_h2_onset:.6}) to sustain ({pres_h2_sustain:.6})"
        );
        assert!(
            pres_h2_post > pres_h2_quiet * 1.15,
            "Presence should retain dynamic bias/sag memory after loud burst: post={pres_h2_post:.6} vs quiet={pres_h2_quiet:.6}"
        );

        // 2. Airy (4x): odd H3 blooms dynamically under B+ sag from onset (100 ms) to sustain (230 ms),
        //    and retains post-burst dynamic recovery memory at 282 ms vs quiet 70 ms.
        let airy = run_burst(2.0 / 3.0);
        let airy_h3_quiet = win_h(&airy, 70.0, 20, 6000.0) / win_h(&airy, 70.0, 20, 2000.0);
        let airy_h3_onset = win_h(&airy, 100.0, 8, 6000.0) / win_h(&airy, 100.0, 8, 2000.0);
        let airy_h3_sustain = win_h(&airy, 230.0, 20, 6000.0) / win_h(&airy, 230.0, 20, 2000.0);
        let airy_h3_post = win_h(&airy, 282.0, 10, 6000.0) / win_h(&airy, 282.0, 10, 2000.0);
        assert!(
            airy_h3_sustain > airy_h3_onset * 1.05,
            "Airy H3 should evolve dynamically under B+ sag from onset ({airy_h3_onset:.6}) to sustain ({airy_h3_sustain:.6})"
        );
        assert!(
            airy_h3_post > airy_h3_quiet * 1.08,
            "Airy should retain dynamic PSU/screen recovery memory after burst: post={airy_h3_post:.6} vs quiet={airy_h3_quiet:.6}"
        );
    }

    #[test]
    fn presence_adds_3d_harmonic_depth_while_keeping_center_fundamental_transparent() {
        // Feed a centered stereo signal (L == R) into Presence:
        // - The dry fundamental must remain transparently locked to center (L-R < -55 dB).
        // - The generated tube harmonics (H2/H3) must exhibit genuine 3D stereo decorrelation
        //   (non-trivial Side harmonic halo), while remaining subtle overall.
        let sr = 48_000.0;
        let result = driver!(Plugin)
            .sample_rate(sr)
            .duration(Duration::from_millis(600))
            .set_param(P::Saturation, 1.0 / 3.0) // Presence
            .set_param(P::AgcEnabled, 0.0)
            .input(InputSource::Generator(Box::new(|frame, sr_f| {
                0.45 * (TAU * 2000.0 * frame as f32 / sr_f as f32).sin()
            })))
            .run();
        assertions::assert_no_nans(&result);

        let start = 16_008;
        let len = 11_520;
        let out_l = &result.output[0][start..start + len];
        let out_r = &result.output[1][start..start + len];
        let side: Vec<f32> = out_l
            .iter()
            .zip(out_r.iter())
            .map(|(&l, &r)| 0.5 * (l - r))
            .collect();
        let mid: Vec<f32> = out_l
            .iter()
            .zip(out_r.iter())
            .map(|(&l, &r)| 0.5 * (l + r))
            .collect();

        let mid_h1 = tone_magnitude(&mid, 0, 2000.0, sr);
        let side_h1 = tone_magnitude(&side, 0, 2000.0, sr);
        let mid_h2 = tone_magnitude(&mid, 0, 4000.0, sr);
        let side_h2 = tone_magnitude(&side, 0, 4000.0, sr);

        let fund_side_db = 20.0 * (side_h1 / mid_h1.max(1e-12)).log10();
        let h2_side_ratio = side_h2 / mid_h2.max(1e-12);

        assert!(
            fund_side_db < -55.0,
            "Presence must keep centered fundamental transparent: L-R side = {fund_side_db:+.1} dB"
        );
        assert!(
            h2_side_ratio > 0.06 && h2_side_ratio < 0.65,
            "Presence H2 should form a subtle 3D stereo halo (Side/Mid ratio {h2_side_ratio:.3})"
        );
        // Mono sum must preserve virtually all harmonic warmth (no phase cancellation)
        let mono_h2_ratio = mid_h2 / mid_h1.max(1e-12);
        assert!(
            mono_h2_ratio > 1e-4 && mono_h2_ratio < 0.005,
            "Presence mono-summed H2 must stay subtle and intact: {mono_h2_ratio:.6}"
        );
    }

    #[test]
    fn auto_gain_matches_output_loudness_to_input_rms() {
        // Feed a 2428 Hz tone while cutting -1.0 dB at 2428 Hz with 0 dB trim:
        // Auto-gain should restore steady-state RMS within 0.15 dB of input RMS.
        let result = driver!(Plugin)
            .sample_rate(48_000.0)
            .duration(Duration::from_millis(1600))
            .set_param(P::MidEqDb, 0.0) // -1.0 dB cut at 2428 Hz
            .set_param(P::Saturation, 1.0 / 3.0) // Presence
            .input(InputSource::Generator(Box::new(|frame, sr| {
                0.25 * (TAU * 2428.0 * frame as f32 / sr as f32).sin()
            })))
            .run();

        assertions::assert_no_nans(&result);
        let expected_rms = 0.25 / std::f64::consts::SQRT_2;
        let actual_rms = sine_rms(&result.output[0], 56_000);
        let err_db = 20.0 * (actual_rms / expected_rms).log10();
        assert!(
            err_db.abs() < 0.15,
            "AGC should match RMS within 0.15 dB, got {err_db:+.3} dB"
        );
    }

    #[test]
    fn auto_gain_matches_k_weighted_loudness_on_bass_heavy_program_and_holds_through_pauses() {
        // Two-tone full-range program: strong 50 Hz sub-bass + 8 kHz air with +1.0 dB high shelf.
        // K-weighted AGC should match perceived (BS.1770-4) loudness closely rather than being
        // swamped by the 50 Hz sub, and must hold its learned gain across a multi-second silence gap.
        let sr = 48_000.0;
        let result = driver!(Plugin)
            .sample_rate(sr)
            .duration(Duration::from_millis(6_500))
            .set_param(P::HighEqDb, 1.0) // +1.0 dB high shelf at 5.14 kHz
            .set_param(P::Saturation, 1.0 / 3.0) // Presence
            .set_param(P::LinearPhase, 1.0)
            .input(InputSource::Generator(Box::new(|frame, sr_f| {
                let t = frame as f32 / sr_f as f32;
                // Phrase 1: 0.0..1.5s, Silence: 1.5..5.5s (4s gap > -64 dBFS decay), Phrase 2: 5.5..6.5s
                if (1.5..5.5).contains(&t) {
                    0.0
                } else {
                    0.28 * (TAU * 50.0 * t).sin() + 0.12 * (TAU * 8_000.0 * t).sin()
                }
            })))
            .run();

        assertions::assert_no_nans(&result);

        // Helper: exact BS.1770-4 K-weighted RMS at 48 kHz over [start..end].
        let k_rms = |samples: &[f32], start: usize, end: usize| -> f64 {
            let b1 = [1.535_124_859_586_97, -2.691_696_189_406_38, 1.198_392_810_852_85];
            let a1 = [-1.690_659_293_182_41, 0.732_480_774_215_85];
            let b2 = [1.0, -2.0, 1.0];
            let a2 = [-1.990_047_454_833_98, 0.990_072_250_366_21];
            let (mut z1a, mut z2a, mut z1b, mut z2b) = (0.0, 0.0, 0.0, 0.0);
            let mut sum_sq = 0.0;
            let mut count = 0usize;
            for (idx, &s) in samples[..end].iter().enumerate() {
                let x = f64::from(s);
                let y1 = b1[0] * x + z1a;
                z1a = b1[1] * x - a1[0] * y1 + z2a;
                z2a = b1[2] * x - a1[1] * y1;
                let y2 = b2[0] * y1 + z1b;
                z1b = b2[1] * y1 - a2[0] * y2 + z2b;
                z2b = b2[2] * y1 - a2[1] * y2;
                if idx >= start {
                    sum_sq += y2 * y2;
                    count += 1;
                }
            }
            (sum_sq / count.max(1) as f64).sqrt()
        };

        // Reference input buffer aligned by LINPHASE_LATENCY (128 samples).
        let n_total = result.output[0].len();
        let mut dry_aligned = vec![0.0f32; n_total];
        for (src, slot) in dry_aligned
            .iter_mut()
            .skip(crate::dsp::LINPHASE_LATENCY)
            .enumerate()
        {
            let t = src as f32 / sr as f32;
            *slot = if (1.5..5.5).contains(&t) {
                0.0
            } else {
                0.28 * (TAU * 50.0 * t).sin() + 0.12 * (TAU * 8_000.0 * t).sin()
            };
        }

        // 1. Steady-state Phrase 1 (1.0..1.45s): K-weighted loudness matched within 0.08 dB
        let in_p1 = k_rms(&dry_aligned, 48_000, 69_600);
        let out_p1 = k_rms(&result.output[0], 48_000, 69_600);
        let err_p1_db = 20.0 * (out_p1 / in_p1).log10();
        assert!(
            err_p1_db.abs() < 0.08,
            "K-weighted AGC should match bass+air loudness within 0.08 dB, got {err_p1_db:+.3} dB"
        );

        // 2. Immediate Phrase 2 re-entry after 4s silence (5.52..5.72s): held gain keeps onset matched within 0.08 dB
        let p2_start = (5.52 * sr) as usize;
        let p2_end = (5.72 * sr) as usize;
        let in_p2 = k_rms(&dry_aligned, p2_start, p2_end);
        let out_p2 = k_rms(&result.output[0], p2_start, p2_end);
        let err_p2_db = 20.0 * (out_p2 / in_p2).log10();
        assert!(
            err_p2_db.abs() < 0.08,
            "AGC must hold gain through 4s silence gap (onset err {err_p2_db:+.3} dB)"
        );
    }

    #[test]
    fn screenshot_settings_match_k_weighted_loudness_at_unity_trim() {
        // Reproduce exact reported settings: LIN ON, 2.42 kHz = -0.20 dB (norm 0.80),
        // 5.14 kHz = +0.36 dB (norm 0.36), Tube Sat = 1 (Presence), AGC ON, Out Trim = 0.0 dB.
        let sr = 48_000.0;
        let result = driver!(Plugin)
            .sample_rate(sr)
            .duration(Duration::from_millis(2_000))
            .set_param(P::LinearPhase, 1.0)
            .set_param(P::MidEqDb, 0.80) // -0.20 dB
            .set_param(P::HighEqDb, 0.36) // +0.36 dB
            .set_param(P::Saturation, 1.0 / 3.0) // Presence
            .set_param(P::AgcEnabled, 1.0)
            .set_param(P::OutTrimDb, 0.5) // 0.0 dB
            .input(InputSource::Generator(Box::new(|frame, sr_f| {
                let t = frame as f32 / sr_f as f32;
                // Sub + mid + bright air components representative of a full-range bus
                0.22 * (TAU * 55.0 * t).sin()
                    + 0.08 * (TAU * 1_000.0 * t).sin()
                    + 0.06 * (TAU * 2_428.0 * t).sin()
                    + 0.09 * (TAU * 8_500.0 * t).sin()
            })))
            .run();

        assertions::assert_no_nans(&result);

        let k_rms = |samples: &[f32], start: usize| -> f64 {
            let b1 = [1.535_124_859_586_97, -2.691_696_189_406_38, 1.198_392_810_852_85];
            let a1 = [-1.690_659_293_182_41, 0.732_480_774_215_85];
            let b2 = [1.0, -2.0, 1.0];
            let a2 = [-1.990_047_454_833_98, 0.990_072_250_366_21];
            let (mut z1a, mut z2a, mut z1b, mut z2b) = (0.0, 0.0, 0.0, 0.0);
            let mut sum_sq = 0.0;
            let mut count = 0usize;
            for (idx, &s) in samples.iter().enumerate() {
                let x = f64::from(s);
                let y1 = b1[0] * x + z1a;
                z1a = b1[1] * x - a1[0] * y1 + z2a;
                z2a = b1[2] * x - a1[1] * y1;
                let y2 = b2[0] * y1 + z1b;
                z1b = b2[1] * y1 - a2[0] * y2 + z2b;
                z2b = b2[2] * y1 - a2[1] * y2;
                if idx >= start {
                    sum_sq += y2 * y2;
                    count += 1;
                }
            }
            (sum_sq / count.max(1) as f64).sqrt()
        };

        let n_total = result.output[0].len();
        let mut dry_aligned = vec![0.0f32; n_total];
        for (src, slot) in dry_aligned
            .iter_mut()
            .skip(crate::dsp::LINPHASE_LATENCY)
            .enumerate()
        {
            let t = src as f32 / sr as f32;
            *slot = 0.22 * (TAU * 55.0 * t).sin()
                + 0.08 * (TAU * 1_000.0 * t).sin()
                + 0.06 * (TAU * 2_428.0 * t).sin()
                + 0.09 * (TAU * 8_500.0 * t).sin();
        }

        let in_k = k_rms(&dry_aligned, 48_000);
        let out_k = k_rms(&result.output[0], 48_000);
        let err_db = 20.0 * (out_k / in_k).log10();
        assert!(
            err_db.abs() < 0.05,
            "screenshot settings with AGC ON should match K-weighted loudness within 0.05 dB, got {err_db:+.3} dB"
        );
    }

    #[test]
    fn agc_disabled_preserves_raw_eq_gain_without_compensation() {
        let result = driver!(Plugin)
            .sample_rate(48_000.0)
            .duration(Duration::from_millis(800))
            .set_param(P::MidEqDb, 0.0) // -1.0 dB cut at 2428 Hz
            .set_param(P::AgcEnabled, 0.0)
            .input(InputSource::Generator(Box::new(|frame, sr| {
                0.25 * (TAU * 2428.0 * frame as f32 / sr as f32).sin()
            })))
            .run();

        assertions::assert_no_nans(&result);
        let input_rms = 0.25 / std::f64::consts::SQRT_2;
        let output_rms = sine_rms(&result.output[0], 20_000);
        let delta_db = 20.0 * (output_rms / input_rms).log10();
        assert!(
            (delta_db - (-1.0)).abs() < 0.12,
            "with AGC disabled, expected ~-1.0 dB at 2428 Hz, got {delta_db:+.3} dB"
        );
    }

    #[test]
    fn linear_phase_reports_exact_128_sample_latency_and_aligns_impulse() {
        // Send a single impulse at frame 100 in Linear Phase mode (Off saturation -> pure aligned dry)
        let mut buf_in = vec![vec![0.0f32; 2048]; 2];
        buf_in[0][100] = 0.5;
        buf_in[1][100] = 0.5;

        let result = driver!(Plugin)
            .sample_rate(48_000.0)
            .duration(Duration::from_millis(40))
            .set_param(P::LinearPhase, 1.0)
            .set_param(P::Saturation, 1.0) // Both branches engaged in Linear Phase
            .input(InputSource::Buffer(buf_in))
            .run();

        assertions::assert_no_nans(&result);
        assert_eq!(result.plugin.latency(), crate::dsp::LINPHASE_LATENCY as u32);

        // Peak output should land at 100 + LINPHASE_LATENCY (228)
        let (peak_idx, _) = result.output[0]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .expect("non-empty output");
        assert_eq!(
            peak_idx,
            100 + crate::dsp::LINPHASE_LATENCY,
            "impulse peak misaligned in Linear Phase mode"
        );
    }

    #[test]
    fn linear_phase_bypass_is_exact_dry_delay_and_keeps_ring_warm() {
        let len = 1024;
        let mut buf_in = vec![vec![0.0f32; len]; 2];
        for i in 0..len {
            let s = 0.35 * (TAU * 1800.0 * i as f32 / 48_000.0).sin();
            buf_in[0][i] = s;
            buf_in[1][i] = -0.5 * s;
        }

        let result = driver!(Plugin)
            .sample_rate(48_000.0)
            .duration(Duration::from_millis(20))
            .set_param(P::LinearPhase, 1.0)
            .set_param(P::Bypass, 1.0)
            .set_param(P::Saturation, 1.0)
            .set_param(P::MidEqDb, 0.0)
            .set_param(P::HighEqDb, 1.0)
            .set_param(P::OutTrimDb, 1.0) // +6 dB trim must not apply in bypass
            .input(InputSource::Buffer(buf_in.clone()))
            .run();

        assertions::assert_no_nans(&result);
        assert_eq!(result.plugin.latency(), crate::dsp::LINPHASE_LATENCY as u32);

        let n = result.output[0].len();
        let delay = crate::dsp::LINPHASE_LATENCY;
        for ch in 0..2 {
            for (i, &sample) in result.output[ch].iter().enumerate().take(delay.min(n)) {
                assert_eq!(sample, 0.0, "pre-delay sample {i} ch {ch} nonzero");
            }
            for (i, (&out_s, &in_s)) in result.output[ch][delay..n]
                .iter()
                .zip(buf_in[ch].iter())
                .enumerate()
            {
                assert_eq!(
                    out_s,
                    in_s,
                    "bypass sample {} ch {ch} altered",
                    i + delay
                );
            }
        }
    }

    #[test]
    fn out_trim_scales_post_agc_output_accurately() {
        // Out trim at +6.0 dB (norm 1.0) should double output amplitude relative to 0 dB trim.
        let run_trim = |trim_norm: f64| -> f64 {
            let result = driver!(Plugin)
                .sample_rate(48_000.0)
                .duration(Duration::from_millis(800))
                .set_param(P::OutTrimDb, trim_norm)
                .input(InputSource::Generator(Box::new(|frame, sr| {
                    0.20 * (TAU * 1000.0 * frame as f32 / sr as f32).sin()
                })))
                .run();
            sine_rms(&result.output[0], 20_000)
        };

        let rms_0 = run_trim(0.5);
        let rms_plus6 = run_trim(1.0);
        let gain_db = 20.0 * (rms_plus6 / rms_0).log10();
        assert!(
            (gain_db - 6.0).abs() < 0.08,
            "expected +6.0 dB trim delta, got {gain_db:+.3} dB"
        );
    }

    #[test]
    fn presence_hq_16x_toggle_preserves_3d_depth_and_clean_switching() {
        let sr = 48_000.0;
        let run_hq = |hq_norm: f64| {
            driver!(Plugin)
                .sample_rate(sr)
                .duration(Duration::from_millis(500))
                .set_param(P::Saturation, 1.0 / 3.0) // Presence
                .set_param(P::HqOversampling, hq_norm)
                .set_param(P::AgcEnabled, 0.0)
                .input(InputSource::Generator(Box::new(|frame, sample_rate| {
                    0.45 * (TAU * 2000.0 * frame as f32 / sample_rate as f32).sin()
                })))
                .run()
        };

        let r8 = run_hq(0.0);
        let r16 = run_hq(1.0);
        assertions::assert_no_nans(&r16);

        let n = r16.output[0].len();
        let side16: Vec<f32> = (0..n)
            .map(|i| 0.5 * (r16.output[0][i] - r16.output[1][i]))
            .collect();
        let skip = 12_000;
        let fund_m = tone_magnitude(&r16.output[0], skip, 2000.0, sr);
        let fund_s = tone_magnitude(&side16, skip, 2000.0, sr);
        let h2_s = tone_magnitude(&side16, skip, 4000.0, sr);
        let h2_8 = tone_magnitude(&r8.output[0], skip, 4000.0, sr);
        let h2_16 = tone_magnitude(&r16.output[0], skip, 4000.0, sr);

        let fund_side_db = 20.0 * (fund_s / fund_m).log10();
        let h2_delta_db = 20.0 * (h2_16 / h2_8).log10();
        assert!(
            fund_side_db < -55.0,
            "HQ 16x center fundamental leaked into Side ({fund_side_db:+.1} dB)"
        );
        assert!(h2_s > 1e-6, "HQ 16x Side 3D H2 halo missing ({h2_s:.3e})");
        assert!(
            h2_delta_db.abs() < 0.5,
            "HQ 16x and 8x H2 diverged unexpectedly ({h2_delta_db:+.2} dB)"
        );
    }

    #[test]
    fn airy_hq_16x_preserves_odd_symmetry_and_matches_8x_harmonics() {
        let sr = 48_000.0;
        let run_airy = |hq_norm: f64| {
            driver!(Plugin)
                .sample_rate(sr)
                .duration(Duration::from_millis(500))
                .set_param(P::Saturation, 2.0 / 3.0) // Airy
                .set_param(P::HqOversampling, hq_norm)
                .set_param(P::AgcEnabled, 0.0)
                .input(InputSource::Generator(Box::new(|frame, sample_rate| {
                    0.45 * (TAU * 2000.0 * frame as f32 / sample_rate as f32).sin()
                })))
                .run()
        };

        let r8 = run_airy(0.0);
        let r16 = run_airy(1.0);
        assertions::assert_no_nans(&r8);
        assertions::assert_no_nans(&r16);

        let skip = 12_000;
        let h2_16 = tone_magnitude(&r16.output[0], skip, 4000.0, sr);
        let h3_8 = tone_magnitude(&r8.output[0], skip, 6000.0, sr);
        let h3_16 = tone_magnitude(&r16.output[0], skip, 6000.0, sr);
        let h3_delta_db = 20.0 * (h3_16 / h3_8).log10();

        assert!(
            h3_16 > 1e-6 && h3_16 > h2_16 * 100.0,
            "Airy HQ 16x should stay strictly odd-symmetric (H3={h3_16:.3e}, H2={h2_16:.3e})"
        );
        assert!(
            h3_delta_db.abs() < 0.5,
            "Airy HQ 16x and 8x H3 diverged unexpectedly ({h3_delta_db:+.2} dB)"
        );
    }

    #[test]
    fn audio_thread_is_strictly_allocation_free() {
        assert_no_audio_alloc(|| {
            driver!(Plugin)
                .sample_rate(48_000.0)
                .duration(Duration::from_millis(200))
                .set_param(P::Saturation, 1.0 / 3.0)
                .set_param(P::HqOversampling, 1.0)
                .set_param(P::LinearPhase, 1.0)
                .set_param(P::MidEqDb, 0.0)
                .set_param(P::HighEqDb, 1.0)
                .script(|s| {
                    s.wait_ms(40);
                    s.set_param(P::HqOversampling, 0.0);
                    s.set_param(P::SaturationAmount, 0.5);
                    s.set_param(P::Saturation, 2.0 / 3.0);
                    s.wait_ms(40);
                    s.set_param(P::SaturationAmount, 0.0);
                    s.set_param(P::AgcEnabled, 0.0);
                    s.wait_ms(40);
                    s.set_param(P::SaturationAmount, 1.0);
                    s.set_param(P::HqOversampling, 1.0);
                    s.set_param(P::Saturation, 1.0);
                    s.set_param(P::AgcEnabled, 1.0);
                    s.wait_ms(40);
                    s.set_param(P::LinearPhase, 0.0);
                    s.wait_ms(20);
                    s.set_param(P::Bypass, 1.0);
                })
                .input(InputSource::Generator(Box::new(|frame, sr| {
                    0.25 * (TAU * 1500.0 * frame as f32 / sr as f32).sin()
                })))
                .run()
        });
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn gui_screenshot_windows() {
        truce_test::screenshot!(Plugin, "screenshots/default.png")
            .pixel_threshold(2)
            .tolerance(50)
            .run();
    }
}
