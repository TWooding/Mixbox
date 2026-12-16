//! Complete zero-allocation Mixbox DSP engine.
//!
//! Faithfully translates the `Mixbox V8_3_3.fst` FL Studio Patcher chain into
//! real-time-safe, double-precision internal DSP with K-weighted (ITU-R BS.1770-4)
//! automatic gain staging:
//!
//! ```text
//! Input ─┬─[Dry (+PDC delay in Linear Phase)]───────────────────────────────┐
//!        │                                                                  ▼
//!        └─[High Freqs 1185.8 Hz 6dB/oct HP (Min or Linear Phase)]          (+)
//!           → [Tone Shaping EQ: 3005 Hz, -0.50 dB, Q=3.14]                  │
//!           → [Dynamic Tube Stage:                                          │
//!               • Presence (8x / HQ 16x): Class-A Triode + Self-Bias        │
//!                 + Shared B+ Sag + Miller LP + Transformer Flux Hysteresis │
//!                 + 3D Harmonic Depth Halo (Allpass + Micro-Space + M/S)    │
//!               • Airy (8x / HQ 16x): Symmetric Push-Pull Valve + Screen    │
//!                 Bias + Shared B+ Sag + Miller LP]                         │
//!           → [Fruity Filter: 2-pole ZDF SVF LP+0.204*BP]                   │
//!           → [Blend: -40.16 dB] ───────────────────────────────────────────┘
//!                                                                           │
//!           → [Final 2-Band EQ: 2428 Hz Peak, 5143 Hz High Shelf]           │
//!           → [K-Weighted (BS.1770-4) Auto-Gain Matching]                   │
//!           → [Out Gain Trim (-6..+6 dB)]                                   ▼
//!                                                                        Output
//! ```

use std::f64::consts::PI;
use std::sync::atomic::{AtomicU32, Ordering};
use truce::prelude::*;

/// Maximum supported audio channels (stereo).
pub const MAX_CHANNELS: usize = 2;

/// Number of FIR taps for the Linear Phase Frequency Splitter (odd, symmetric).
pub const LINPHASE_FIR_TAPS: usize = 257;
/// Exact group delay in samples of the symmetric Linear Phase FIR splitter.
pub const LINPHASE_LATENCY: usize = LINPHASE_FIR_TAPS / 2;

/// Frequency Splitter crossover frequency from `Mixbox V8_3_3.fst` (6 dB/oct).
pub const SPLITTER_FREQ_HZ: f64 = 1185.8;
/// Tone Shaping PEQ2 band 6 frequency (Hz).
pub const TONE_SHAPING_FREQ_HZ: f64 = 3005.0;
/// Tone Shaping PEQ2 band 6 gain (dB).
pub const TONE_SHAPING_GAIN_DB: f64 = -0.5;
/// Tone Shaping PEQ2 band 6 Q (FL BW 7.29% -> 0.4572 oct -> Q 3.1420).
pub const TONE_SHAPING_Q: f64 = 3.142_028;

/// Final EQ band 6 frequency (Hz) — Peaking cut (`0.0` to `-1.0 dB`).
pub const FINAL_EQ_MID_FREQ_HZ: f64 = 2428.0;
/// Final EQ band 6 Q (FL BW 51.46% -> 2.622 oct -> Q 0.4813).
pub const FINAL_EQ_MID_Q: f64 = 0.4813;

/// Final EQ band 7 frequency (Hz) — High Shelf boost (`0.0` to `+1.0 dB`).
pub const FINAL_EQ_HIGH_FREQ_HZ: f64 = 5143.0;
/// Final EQ band 7 shelf slope S (gentle mastering high shelf).
pub const FINAL_EQ_HIGH_SHELF_S: f64 = 0.707;

/// Dynamic triode (Presence) grid pre-drive gain.
pub const PRESENCE_TUBE_DRIVE: f64 = 1.86;
/// Dynamic push-pull valve (Airy) pre-drive gain.
pub const AIRY_TUBE_DRIVE: f64 = 1.85;
/// Tube stage output scaling (`94 / 128` = -2.68 dB, matching original post-amp calibration).
pub const TUBE_POST_GAIN: f64 = 94.0 / 128.0;
/// Wet parallel blend linear gain (`Fruity Balance` at `0.03125` = -40.16 dB).
pub const WET_BLEND_GAIN: f64 = 0.009_819;

/// Fruity Filter cutoff frequency (cutoff knob 800/1024 = 78.125% -> 4413 Hz).
pub const FRUITY_FILTER_CUTOFF_HZ: f64 = 4413.0;
/// Fruity Filter resonance (188/1024 = 18.36%).
pub const FRUITY_FILTER_RESO: f64 = 188.0 / 1024.0;
/// Fruity Filter low-pass mix (1024/1024 = 100%).
pub const FRUITY_FILTER_LP_MIX: f64 = 1.0;
/// Fruity Filter band-pass mix (209/1024 = 20.41%).
pub const FRUITY_FILTER_BP_MIX: f64 = 209.0 / 1024.0;

/// Fixed power-of-two ring buffer size for the Presence 3D sub-ms harmonic halo delay.
/// Holds up to ~1.3 ms at 384 kHz (zero allocation).
const HALO_DELAY_BUF_LEN: usize = 512;
const HALO_DELAY_BUF_MASK: usize = HALO_DELAY_BUF_LEN - 1;

/// 4-position saturation mode (Off, Presence, Airy, Both).
#[derive(Debug, Default, ParamEnum)]
pub enum SaturationMode {
    /// Clean 2-band EQ only (both saturation branches muted).
    #[default]
    #[name = "Off"]
    Off,
    /// Branch 1: Dynamic Class-A triode + 3D harmonic depth stage (8x / HQ 16x oversampled).
    #[name = "Presence"]
    Presence,
    /// Branch 2: Dynamic symmetric push-pull bright valve stage (8x / HQ 16x oversampled).
    #[name = "Airy"]
    Airy,
    /// Engage both dynamic Presence and dynamic Airy branches (8x / HQ 16x) in parallel.
    #[name = "Both"]
    Both,
}

impl SaturationMode {
    /// Target parallel crossfade gains `(presence, airy)` for this mode.
    #[inline]
    #[must_use]
    pub const fn branch_targets(self) -> (f64, f64) {
        match self {
            Self::Off => (0.0, 0.0),
            Self::Presence => (1.0, 0.0),
            Self::Airy => (0.0, 1.0),
            Self::Both => (1.0, 1.0),
        }
    }
}

/// Lock-free telemetry shared from the audio thread to the  faceplate GUI.
pub struct UiTelemetry {
    in_peak_l: AtomicU32,
    in_peak_r: AtomicU32,
    out_peak_l: AtomicU32,
    out_peak_r: AtomicU32,
    agc_gain_db: AtomicU32,
}

impl Default for UiTelemetry {
    fn default() -> Self {
        Self {
            in_peak_l: AtomicU32::new(0.0f32.to_bits()),
            in_peak_r: AtomicU32::new(0.0f32.to_bits()),
            out_peak_l: AtomicU32::new(0.0f32.to_bits()),
            out_peak_r: AtomicU32::new(0.0f32.to_bits()),
            agc_gain_db: AtomicU32::new(0.0f32.to_bits()),
        }
    }
}

impl UiTelemetry {
    #[inline]
    pub fn store_meters(&self, in_l: f32, in_r: f32, out_l: f32, out_r: f32, agc_db: f32) {
        self.in_peak_l.store(in_l.to_bits(), Ordering::Relaxed);
        self.in_peak_r.store(in_r.to_bits(), Ordering::Relaxed);
        self.out_peak_l.store(out_l.to_bits(), Ordering::Relaxed);
        self.out_peak_r.store(out_r.to_bits(), Ordering::Relaxed);
        self.agc_gain_db.store(agc_db.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    #[must_use]
    pub fn in_peaks(&self) -> (f32, f32) {
        (
            f32::from_bits(self.in_peak_l.load(Ordering::Relaxed)),
            f32::from_bits(self.in_peak_r.load(Ordering::Relaxed)),
        )
    }

    #[inline]
    #[must_use]
    pub fn out_peaks(&self) -> (f32, f32) {
        (
            f32::from_bits(self.out_peak_l.load(Ordering::Relaxed)),
            f32::from_bits(self.out_peak_r.load(Ordering::Relaxed)),
        )
    }

    #[inline]
    #[must_use]
    pub fn agc_gain_db(&self) -> f32 {
        f32::from_bits(self.agc_gain_db.load(Ordering::Relaxed))
    }
}

// ============================================================================
// Biquad Filter (Transposed Direct Form II, f64)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    pub fn identity() -> Self {
        Self {
            b0: 1.0,
            ..Self::default()
        }
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// 1st-order 6 dB/oct bilinear high-pass filter.
    pub fn set_highpass_6db(&mut self, fc: f64, sr: f64) {
        let fc = fc.clamp(10.0, sr * 0.49);
        let k = (PI * fc / sr).tan();
        let norm = 1.0 / (1.0 + k);
        self.b0 = norm;
        self.b1 = -norm;
        self.b2 = 0.0;
        self.a1 = (k - 1.0) * norm;
        self.a2 = 0.0;
    }

    /// RBJ Peaking EQ biquad.
    pub fn set_peaking(&mut self, fc: f64, q: f64, gain_db: f64, sr: f64) {
        if gain_db.abs() < 1e-6 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let fc = fc.clamp(10.0, sr * 0.49);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.05));

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;

        let inv_a0 = 1.0 / a0;
        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b2 * inv_a0;
        self.a1 = a1 * inv_a0;
        self.a2 = a2 * inv_a0;
    }

    /// RBJ High Shelf EQ biquad parameterized by shelf slope `s`.
    pub fn set_high_shelf(&mut self, fc: f64, slope_s: f64, gain_db: f64, sr: f64) {
        if gain_db.abs() < 1e-6 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let fc = fc.clamp(10.0, sr * 0.49);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let s = slope_s.clamp(0.1, 1.0);
        let inner = ((a + 1.0 / a) * (1.0 / s - 1.0) + 2.0).max(0.0);
        let alpha = 0.5 * sin_w0 * inner.sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

        let inv_a0 = 1.0 / a0;
        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b2 * inv_a0;
        self.a1 = a1 * inv_a0;
        self.a2 = a2 * inv_a0;
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

// ============================================================================
// Fruity Filter — 2-pole Zero-Delay-Feedback State Variable Filter
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
struct FruityFilterSvf {
    g: f64,
    k: f64,
    a1: f64,
    a2: f64,
    a3: f64,
    ic1eq: f64,
    ic2eq: f64,
}

impl FruityFilterSvf {
    fn configure(&mut self, fc: f64, reso: f64, sr: f64) {
        let fc = fc.clamp(20.0, sr * 0.45);
        self.g = (PI * fc / sr).tan();
        // reso = 0 -> Butterworth damping sqrt(2); reso = 0.1836 -> gentle peak
        self.k = std::f64::consts::SQRT_2 * (1.0 - 0.85 * reso.clamp(0.0, 1.0));
        self.a1 = 1.0 / (1.0 + self.g * (self.g + self.k));
        self.a2 = self.g * self.a1;
        self.a3 = self.g * self.a2;
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline]
    fn process(&mut self, v0: f64) -> f64 {
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        // Chamberlin-style unnormalized BP + LP mix matching Fruity Filter
        FRUITY_FILTER_LP_MIX * v2 + FRUITY_FILTER_BP_MIX * v1
    }
}

// ============================================================================
// Linear-Phase 6 dB/oct High-Pass FIR Splitter + Matched Dry Delay Line
// ============================================================================

/// Zero-order modified Bessel function I0(x) for Kaiser window generation.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half_x = 0.5 * x;
    let half_x_sq = half_x * half_x;
    for k in 1..25 {
        term *= half_x_sq / ((k as f64) * (k as f64));
        sum += term;
        if term < 1e-14 * sum {
            break;
        }
    }
    sum
}

/// Synthesize a 257-tap symmetric zero-phase FIR kernel whose magnitude
/// matches the exact 1st-order 6 dB/oct bilinear HPF at `fc`.
pub fn design_linphase_hp6_kernel(fc: f64, sr: f64) -> [f64; LINPHASE_FIR_TAPS] {
    const M: usize = 1024;
    let half = LINPHASE_LATENCY;
    let wc = (PI * fc.clamp(10.0, sr * 0.49) / sr).tan();

    let mut mag = [0.0f64; M + 1];
    mag[0] = 0.0;
    mag[M] = 1.0;
    for (m, slot) in mag.iter_mut().enumerate().take(M).skip(1) {
        let w = PI * (m as f64) / (M as f64);
        let t = (0.5 * w).tan();
        *slot = t / t.hypot(wc);
    }

    let mut h_half = [0.0f64; LINPHASE_LATENCY + 1];
    for (k, slot) in h_half.iter_mut().enumerate() {
        let end_sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let mut s = 0.5 * mag[0] + 0.5 * mag[M] * end_sign;
        let step = (k as f64) * PI / (M as f64);
        for (m, &mag_m) in mag.iter().enumerate().take(M).skip(1) {
            s += mag_m * (step * (m as f64)).cos();
        }
        *slot = s / (M as f64);
    }

    let beta = 4.0;
    let inv_i0_beta = 1.0 / bessel_i0(beta);
    let mut h = [0.0f64; LINPHASE_FIR_TAPS];
    let mut win = [0.0f64; LINPHASE_FIR_TAPS];
    let mut win_sum = 0.0;
    let mut dc = 0.0;
    for n in 0..LINPHASE_FIR_TAPS {
        let rel = (n as f64 - half as f64) / (half as f64);
        let w = bessel_i0(beta * (1.0 - rel * rel).max(0.0).sqrt()) * inv_i0_beta;
        win[n] = w;
        win_sum += w;
        let tap = h_half[n.abs_diff(half)] * w;
        h[n] = tap;
        dc += tap;
    }

    // Enforce exact 0.0 DC response.
    let dc_scale = dc / win_sum;
    for n in 0..LINPHASE_FIR_TAPS {
        h[n] -= dc_scale * win[n];
    }

    // Match passband gain at reference frequency (min(12 kHz, 0.35*sr)).
    let f_ref = 12_000.0_f64.min(sr * 0.35);
    let w_ref = 2.0 * PI * f_ref / sr;
    let mut resp_ref = 0.0;
    for (n, &tap) in h.iter().enumerate() {
        resp_ref += tap * (w_ref * (n as f64 - half as f64)).cos();
    }
    let wt = (PI * f_ref / sr).tan();
    let target_ref = wt / wt.hypot(wc);
    if resp_ref.abs() > 1e-9 {
        let gain = target_ref / resp_ref;
        for tap in &mut h {
            *tap *= gain;
        }
    }

    h
}

/// Double-buffered ring length so every FIR window `[start .. start + N]` is
/// strictly contiguous in memory (zero wrap branches, full SIMD vectorization).
const LINPHASE_RING_LEN: usize = LINPHASE_FIR_TAPS * 2;

#[derive(Clone)]
struct LinPhaseSplitter {
    kernel: [f64; LINPHASE_FIR_TAPS],
    ring: [f64; LINPHASE_RING_LEN],
    write_pos: usize,
}

impl Default for LinPhaseSplitter {
    fn default() -> Self {
        Self {
            kernel: [0.0; LINPHASE_FIR_TAPS],
            ring: [0.0; LINPHASE_RING_LEN],
            write_pos: 0,
        }
    }
}

impl LinPhaseSplitter {
    fn set_kernel(&mut self, kernel: &[f64; LINPHASE_FIR_TAPS]) {
        self.kernel = *kernel;
    }

    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.write_pos = 0;
    }

    /// Push input sample `x` into the mirrored delay ring and return only the
    /// time-aligned dry sample (delayed by `LINPHASE_LATENCY`), skipping FIR work.
    #[inline]
    fn push_dry_only(&mut self, x: f64) -> f64 {
        let wp = self.write_pos;
        self.ring[wp] = x;
        self.ring[wp + LINPHASE_FIR_TAPS] = x;

        let dry_aligned = self.ring[wp + LINPHASE_FIR_TAPS - LINPHASE_LATENCY];

        self.write_pos = if wp + 1 == LINPHASE_FIR_TAPS { 0 } else { wp + 1 };
        dry_aligned
    }

    /// Push input sample `x` and return `(hp_linear_phase, dry_aligned)` both
    /// delayed by exactly `LINPHASE_LATENCY` samples.
    #[inline]
    fn process(&mut self, x: f64) -> (f64, f64) {
        let wp = self.write_pos;
        self.ring[wp] = x;
        self.ring[wp + LINPHASE_FIR_TAPS] = x;

        // Contiguous window: oldest tap at `wp + 1`, newest tap at `wp + N`.
        let window = &self.ring[wp + 1..wp + 1 + LINPHASE_FIR_TAPS];
        let dry_aligned = window[LINPHASE_LATENCY];
        let kern = &self.kernel;

        // Symmetric FIR convolution exploiting h[k] == h[N - 1 - k] over two
        // contiguous slices (zero wrap branches, auto-vectorizes cleanly).
        let lo = &window[..LINPHASE_LATENCY];
        let hi = &window[LINPHASE_LATENCY + 1..];
        // Four independent accumulators break the serial f64 FP-add dependency
        // chain so LLVM schedules packed SSE2/AVX multiply-adds across 128 taps.
        let mut a0 = kern[LINPHASE_LATENCY] * dry_aligned;
        let mut a1 = 0.0;
        let mut a2 = 0.0;
        let mut a3 = 0.0;
        let mut k = 0;
        while k < LINPHASE_LATENCY {
            let r = LINPHASE_LATENCY - 1 - k;
            a0 += kern[k] * (lo[k] + hi[r]);
            a1 += kern[k + 1] * (lo[k + 1] + hi[r - 1]);
            a2 += kern[k + 2] * (lo[k + 2] + hi[r - 2]);
            a3 += kern[k + 3] * (lo[k + 3] + hi[r - 3]);
            k += 4;
        }
        let acc = (a0 + a1) + (a2 + a3);

        self.write_pos = if wp + 1 == LINPHASE_FIR_TAPS { 0 } else { wp + 1 };
        (acc, dry_aligned)
    }
}

// ============================================================================
// Fast Branchless Rational Hyperbolic Tangent (Padé [9/8], max err < 6.8e-6)
// ============================================================================

/// Branchless hardware `min`/`max` for finite audio signals.
///
/// Unlike `f64::min`/`f64::max`/`f64::clamp` (which preserve NaN semantics via
/// extra compare/select chains), plain IEEE comparison compiles directly to a
/// single `minsd`/`maxsd`/`minpd`/`maxpd` instruction and unlocks full SIMD
/// vectorization across 8-lane loops.
#[inline]
fn fast_min(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

#[inline]
fn fast_max(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// Fast branchless single-division Padé `[9/8]` `tanh(x)` approximation.
///
/// Exact to `< 1e-9` across `[-3, 3]`, strictly monotonic, saturates smoothly to
/// exact `±1.0` at `|x| >= 6.2970191817066397` with `< 6.8e-6` worst-case error
/// over all real inputs — avoiding libm `tanh` calls in the oversampled inner loop.
#[inline]
fn fast_tanh(x: f64) -> f64 {
    const CLAMP: f64 = 6.297_019_181_706_64;
    let xc = fast_min(fast_max(x, -CLAMP), CLAMP);
    let x2 = xc * xc;
    let num = xc
        * (1.0
            + x2 * (0.137_254_901_960_784_33
                + x2 * (0.003_921_568_627_450_98
                    + x2 * (2.872_944_049_414_637_6e-5 + x2 * 2.901_963_686_277_412e-8))));
    let den = 1.0
        + x2 * (0.470_588_235_294_117_64
            + x2 * (0.027_450_980_392_156_862
                + x2 * (4.022_121_669_180_492_5e-4 + x2 * 1.305_883_658_824_835_3e-6)));
    num / den
}

// ============================================================================
// Polyphase Halfband 2x Cascaded Oversampler (zero-allocation, 8x / HQ 16x)
// ============================================================================

/// Const-generic polyphase 2x elliptic halfband IIR allpass cascade (HIIR-style).
///
/// Upper branch runs `NU` 1st-order allpass sections and lower branch runs `NL`
/// sections plus a 1-sample polyphase delay. Using steeper stages near 1x and
/// lighter stages at 2x/4x yields >80 dB stopband rejection across all stages
/// with a fraction of the arithmetic.
#[derive(Debug, Clone, Copy)]
struct Halfband2x<const NU: usize, const NL: usize> {
    u_x: [f64; NU],
    u_y: [f64; NU],
    l_x: [f64; NL],
    l_y: [f64; NL],
    l_delay: f64,
}

impl<const NU: usize, const NL: usize> Default for Halfband2x<NU, NL> {
    fn default() -> Self {
        Self {
            u_x: [0.0; NU],
            u_y: [0.0; NU],
            l_x: [0.0; NL],
            l_y: [0.0; NL],
            l_delay: 0.0,
        }
    }
}

impl<const NU: usize, const NL: usize> Halfband2x<NU, NL> {
    fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn process_upper(&mut self, mut x: f64, a: &[f64; NU]) -> f64 {
        for i in 0..NU {
            let y = a[i] * (x - self.u_y[i]) + self.u_x[i];
            self.u_x[i] = x;
            self.u_y[i] = y;
            x = y;
        }
        x
    }

    #[inline]
    fn process_lower(&mut self, mut x: f64, b: &[f64; NL]) -> f64 {
        for i in 0..NL {
            let y = b[i] * (x - self.l_y[i]) + self.l_x[i];
            self.l_x[i] = x;
            self.l_y[i] = y;
            x = y;
        }
        x
    }

    /// Upsample 1 sample -> 2 samples.
    #[inline]
    fn upsample(&mut self, x: f64, a: &[f64; NU], b: &[f64; NL]) -> [f64; 2] {
        let even = self.process_upper(x, a);
        let odd = self.process_lower(x, b);
        [even, odd]
    }

    /// Downsample 2 samples -> 1 sample.
    #[inline]
    fn downsample(&mut self, pair: [f64; 2], a: &[f64; NU], b: &[f64; NL]) -> f64 {
        let u = self.process_upper(pair[0], a);
        let l = self.process_lower(self.l_delay, b);
        self.l_delay = pair[1];
        0.5 * (u + l)
    }
}

/// Exact Gazsi/HIIR elliptic halfband coefficients per oversampling stage:
/// - Stage 0 (1x <-> 2x, transition 0.45..0.55 fs): 3+3 sections, -80.1 dB stopband.
/// - Stage 1 (2x <-> 4x, transition 0.25..0.75 fs): 2+1 sections, -89.5 dB stopband.
/// - Stage 2 (4x <-> 8x, transition 0.125..0.875 fs): 1+1 sections, -94.2 dB stopband.
/// - Stage 3 (8x <-> 16x, transition 0.0625..0.9375 fs): 1+1 sections, -124.7 dB stopband.
const HB_S0_A: [f64; 3] = [
    0.060_297_390_957_124_37,
    0.412_590_720_361_056_3,
    0.772_715_653_742_923_4,
];
const HB_S0_B: [f64; 3] = [
    0.215_971_444_560_929_48,
    0.604_358_626_465_836,
    0.923_886_138_653_289,
];
const HB_S1_A: [f64; 2] = [0.070_224_059_253_204_24, 0.684_541_358_923_595_9];
const HB_S1_B: [f64; 1] = [0.285_086_280_444_418_5];
const HB_S2_A: [f64; 1] = [0.112_484_668_479_402_89];
const HB_S2_B: [f64; 1] = [0.540_805_537_266_574_2];
const HB_S3_A: [f64; 1] = [0.107_238_900_543_196_2];
const HB_S3_B: [f64; 1] = [0.531_030_595_944_763_2];

/// Cascaded halfband oversampler supporting both 8x (3 stages) and HQ 16x
/// (4 stages) for the single-output Airy symmetric push-pull valve branch.
#[derive(Debug, Clone, Copy, Default)]
struct OversamplerAiry {
    up0: Halfband2x<3, 3>,
    up1: Halfband2x<2, 1>,
    up2: Halfband2x<1, 1>,
    up3: Halfband2x<1, 1>,
    dn0: Halfband2x<3, 3>,
    dn1: Halfband2x<2, 1>,
    dn2: Halfband2x<1, 1>,
    dn3: Halfband2x<1, 1>,
}

impl OversamplerAiry {
    fn reset(&mut self) {
        self.up0.reset();
        self.up1.reset();
        self.up2.reset();
        self.up3.reset();
        self.dn0.reset();
        self.dn1.reset();
        self.dn2.reset();
        self.dn3.reset();
    }

    fn reset_stage3(&mut self) {
        self.up3.reset();
        self.dn3.reset();
    }

    /// Upsample 1 base-rate sample -> 8 oversampled samples (standard 8x mode).
    #[inline]
    fn upsample_8(&mut self, x: f64) -> [f64; 8] {
        let s1 = self.up0.upsample(x, &HB_S0_A, &HB_S0_B);
        let s2_0 = self.up1.upsample(s1[0], &HB_S1_A, &HB_S1_B);
        let s2_1 = self.up1.upsample(s1[1], &HB_S1_A, &HB_S1_B);
        let a = self.up2.upsample(s2_0[0], &HB_S2_A, &HB_S2_B);
        let b = self.up2.upsample(s2_0[1], &HB_S2_A, &HB_S2_B);
        let c = self.up2.upsample(s2_1[0], &HB_S2_A, &HB_S2_B);
        let d = self.up2.upsample(s2_1[1], &HB_S2_A, &HB_S2_B);
        [a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]]
    }

    /// Upsample 1 base-rate sample -> two 8-sample halves (HQ 16x mode).
    #[inline]
    fn upsample_16(&mut self, x: f64) -> ([f64; 8], [f64; 8]) {
        let s8 = self.upsample_8(x);
        let a = self.up3.upsample(s8[0], &HB_S3_A, &HB_S3_B);
        let b = self.up3.upsample(s8[1], &HB_S3_A, &HB_S3_B);
        let c = self.up3.upsample(s8[2], &HB_S3_A, &HB_S3_B);
        let d = self.up3.upsample(s8[3], &HB_S3_A, &HB_S3_B);
        let e = self.up3.upsample(s8[4], &HB_S3_A, &HB_S3_B);
        let f = self.up3.upsample(s8[5], &HB_S3_A, &HB_S3_B);
        let g = self.up3.upsample(s8[6], &HB_S3_A, &HB_S3_B);
        let h = self.up3.upsample(s8[7], &HB_S3_A, &HB_S3_B);
        (
            [a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]],
            [e[0], e[1], f[0], f[1], g[0], g[1], h[0], h[1]],
        )
    }

    /// Downsample 8 oversampled samples -> 1 base-rate sample.
    #[inline]
    fn downsample_8(&mut self, ys: [f64; 8]) -> f64 {
        let p2_0 = self.dn2.downsample([ys[0], ys[1]], &HB_S2_A, &HB_S2_B);
        let p2_1 = self.dn2.downsample([ys[2], ys[3]], &HB_S2_A, &HB_S2_B);
        let p2_2 = self.dn2.downsample([ys[4], ys[5]], &HB_S2_A, &HB_S2_B);
        let p2_3 = self.dn2.downsample([ys[6], ys[7]], &HB_S2_A, &HB_S2_B);
        let p1_0 = self.dn1.downsample([p2_0, p2_1], &HB_S1_A, &HB_S1_B);
        let p1_1 = self.dn1.downsample([p2_2, p2_3], &HB_S1_A, &HB_S1_B);
        self.dn0.downsample([p1_0, p1_1], &HB_S0_A, &HB_S0_B)
    }

    /// Downsample two 8-sample halves (16 oversampled samples) -> 1 base-rate sample.
    #[inline]
    fn downsample_16(&mut self, lo: [f64; 8], hi: [f64; 8]) -> f64 {
        let p3_0 = self.dn3.downsample([lo[0], lo[1]], &HB_S3_A, &HB_S3_B);
        let p3_1 = self.dn3.downsample([lo[2], lo[3]], &HB_S3_A, &HB_S3_B);
        let p3_2 = self.dn3.downsample([lo[4], lo[5]], &HB_S3_A, &HB_S3_B);
        let p3_3 = self.dn3.downsample([lo[6], lo[7]], &HB_S3_A, &HB_S3_B);
        let p3_4 = self.dn3.downsample([hi[0], hi[1]], &HB_S3_A, &HB_S3_B);
        let p3_5 = self.dn3.downsample([hi[2], hi[3]], &HB_S3_A, &HB_S3_B);
        let p3_6 = self.dn3.downsample([hi[4], hi[5]], &HB_S3_A, &HB_S3_B);
        let p3_7 = self.dn3.downsample([hi[6], hi[7]], &HB_S3_A, &HB_S3_B);

        let p2_0 = self.dn2.downsample([p3_0, p3_1], &HB_S2_A, &HB_S2_B);
        let p2_1 = self.dn2.downsample([p3_2, p3_3], &HB_S2_A, &HB_S2_B);
        let p2_2 = self.dn2.downsample([p3_4, p3_5], &HB_S2_A, &HB_S2_B);
        let p2_3 = self.dn2.downsample([p3_6, p3_7], &HB_S2_A, &HB_S2_B);
        let p1_0 = self.dn1.downsample([p2_0, p2_1], &HB_S1_A, &HB_S1_B);
        let p1_1 = self.dn1.downsample([p2_2, p2_3], &HB_S1_A, &HB_S1_B);
        self.dn0.downsample([p1_0, p1_1], &HB_S0_A, &HB_S0_B)
    }
}

/// Dual-lane 2x polyphase halfband downsampler processing `[core, harm]` side by
/// side so SSE2/NEON packs both matched streams into a single `f64x2` vector.
#[derive(Debug, Clone, Copy)]
struct Halfband2xDual<const NU: usize, const NL: usize> {
    u_x: [[f64; 2]; NU],
    u_y: [[f64; 2]; NU],
    l_x: [[f64; 2]; NL],
    l_y: [[f64; 2]; NL],
    l_delay: [f64; 2],
}

impl<const NU: usize, const NL: usize> Default for Halfband2xDual<NU, NL> {
    fn default() -> Self {
        Self {
            u_x: [[0.0; 2]; NU],
            u_y: [[0.0; 2]; NU],
            l_x: [[0.0; 2]; NL],
            l_y: [[0.0; 2]; NL],
            l_delay: [0.0; 2],
        }
    }
}

impl<const NU: usize, const NL: usize> Halfband2xDual<NU, NL> {
    fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn downsample(&mut self, even: [f64; 2], odd: [f64; 2], a: &[f64; NU], b: &[f64; NL]) -> [f64; 2] {
        let mut u = even;
        for i in 0..NU {
            let ai = a[i];
            let y0 = ai * (u[0] - self.u_y[i][0]) + self.u_x[i][0];
            let y1 = ai * (u[1] - self.u_y[i][1]) + self.u_x[i][1];
            self.u_x[i] = u;
            self.u_y[i] = [y0, y1];
            u = [y0, y1];
        }
        let mut l = self.l_delay;
        self.l_delay = odd;
        for i in 0..NL {
            let bi = b[i];
            let y0 = bi * (l[0] - self.l_y[i][0]) + self.l_x[i][0];
            let y1 = bi * (l[1] - self.l_y[i][1]) + self.l_x[i][1];
            self.l_x[i] = l;
            self.l_y[i] = [y0, y1];
            l = [y0, y1];
        }
        [0.5 * (u[0] + l[0]), 0.5 * (u[1] + l[1])]
    }
}

/// Cascaded halfband oversampler supporting both 8x (3 stages) and HQ 16x
/// (4 stages) with SIMD-paired dual matched downsamplers so the Presence
/// dynamic triode emits both its full core output and its exact time-aligned
/// pure harmonic residual for zero-comb 3D depth.
#[derive(Debug, Clone, Copy, Default)]
struct OversamplerPresenceDual {
    up0: Halfband2x<3, 3>,
    up1: Halfband2x<2, 1>,
    up2: Halfband2x<1, 1>,
    up3: Halfband2x<1, 1>,
    dn0: Halfband2xDual<3, 3>,
    dn1: Halfband2xDual<2, 1>,
    dn2: Halfband2xDual<1, 1>,
    dn3: Halfband2xDual<1, 1>,
}

impl OversamplerPresenceDual {
    fn reset(&mut self) {
        self.up0.reset();
        self.up1.reset();
        self.up2.reset();
        self.up3.reset();
        self.dn0.reset();
        self.dn1.reset();
        self.dn2.reset();
        self.dn3.reset();
    }

    fn reset_stage3(&mut self) {
        self.up3.reset();
        self.dn3.reset();
    }

    /// Upsample 1 base-rate sample -> 8 oversampled samples (standard 8x mode).
    #[inline]
    fn upsample_8(&mut self, x: f64) -> [f64; 8] {
        let s1 = self.up0.upsample(x, &HB_S0_A, &HB_S0_B);
        let s2_0 = self.up1.upsample(s1[0], &HB_S1_A, &HB_S1_B);
        let s2_1 = self.up1.upsample(s1[1], &HB_S1_A, &HB_S1_B);
        let a = self.up2.upsample(s2_0[0], &HB_S2_A, &HB_S2_B);
        let b = self.up2.upsample(s2_0[1], &HB_S2_A, &HB_S2_B);
        let c = self.up2.upsample(s2_1[0], &HB_S2_A, &HB_S2_B);
        let d = self.up2.upsample(s2_1[1], &HB_S2_A, &HB_S2_B);
        [a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]]
    }

    /// Upsample 1 base-rate sample -> two 8-sample halves (HQ 16x mode).
    #[inline]
    fn upsample_16(&mut self, x: f64) -> ([f64; 8], [f64; 8]) {
        let s8 = self.upsample_8(x);
        let a = self.up3.upsample(s8[0], &HB_S3_A, &HB_S3_B);
        let b = self.up3.upsample(s8[1], &HB_S3_A, &HB_S3_B);
        let c = self.up3.upsample(s8[2], &HB_S3_A, &HB_S3_B);
        let d = self.up3.upsample(s8[3], &HB_S3_A, &HB_S3_B);
        let e = self.up3.upsample(s8[4], &HB_S3_A, &HB_S3_B);
        let f = self.up3.upsample(s8[5], &HB_S3_A, &HB_S3_B);
        let g = self.up3.upsample(s8[6], &HB_S3_A, &HB_S3_B);
        let h = self.up3.upsample(s8[7], &HB_S3_A, &HB_S3_B);
        (
            [a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]],
            [e[0], e[1], f[0], f[1], g[0], g[1], h[0], h[1]],
        )
    }

    /// Downsample 8 `(core, harm)` pairs -> 1 base-rate `(core, harm)` pair.
    #[inline]
    fn downsample_8_dual(&mut self, core: [f64; 8], harm: [f64; 8]) -> (f64, f64) {
        let p2_0 = self.dn2.downsample([core[0], harm[0]], [core[1], harm[1]], &HB_S2_A, &HB_S2_B);
        let p2_1 = self.dn2.downsample([core[2], harm[2]], [core[3], harm[3]], &HB_S2_A, &HB_S2_B);
        let p2_2 = self.dn2.downsample([core[4], harm[4]], [core[5], harm[5]], &HB_S2_A, &HB_S2_B);
        let p2_3 = self.dn2.downsample([core[6], harm[6]], [core[7], harm[7]], &HB_S2_A, &HB_S2_B);
        let p1_0 = self.dn1.downsample(p2_0, p2_1, &HB_S1_A, &HB_S1_B);
        let p1_1 = self.dn1.downsample(p2_2, p2_3, &HB_S1_A, &HB_S1_B);
        let out = self.dn0.downsample(p1_0, p1_1, &HB_S0_A, &HB_S0_B);
        (out[0], out[1])
    }

    /// Downsample two 8-sample halves (16 oversampled samples) -> 1 base-rate pair.
    #[inline]
    fn downsample_16_dual(
        &mut self,
        core_lo: [f64; 8],
        harm_lo: [f64; 8],
        core_hi: [f64; 8],
        harm_hi: [f64; 8],
    ) -> (f64, f64) {
        let p3_0 = self.dn3.downsample([core_lo[0], harm_lo[0]], [core_lo[1], harm_lo[1]], &HB_S3_A, &HB_S3_B);
        let p3_1 = self.dn3.downsample([core_lo[2], harm_lo[2]], [core_lo[3], harm_lo[3]], &HB_S3_A, &HB_S3_B);
        let p3_2 = self.dn3.downsample([core_lo[4], harm_lo[4]], [core_lo[5], harm_lo[5]], &HB_S3_A, &HB_S3_B);
        let p3_3 = self.dn3.downsample([core_lo[6], harm_lo[6]], [core_lo[7], harm_lo[7]], &HB_S3_A, &HB_S3_B);
        let p3_4 = self.dn3.downsample([core_hi[0], harm_hi[0]], [core_hi[1], harm_hi[1]], &HB_S3_A, &HB_S3_B);
        let p3_5 = self.dn3.downsample([core_hi[2], harm_hi[2]], [core_hi[3], harm_hi[3]], &HB_S3_A, &HB_S3_B);
        let p3_6 = self.dn3.downsample([core_hi[4], harm_hi[4]], [core_hi[5], harm_hi[5]], &HB_S3_A, &HB_S3_B);
        let p3_7 = self.dn3.downsample([core_hi[6], harm_hi[6]], [core_hi[7], harm_hi[7]], &HB_S3_A, &HB_S3_B);

        let p2_0 = self.dn2.downsample(p3_0, p3_1, &HB_S2_A, &HB_S2_B);
        let p2_1 = self.dn2.downsample(p3_2, p3_3, &HB_S2_A, &HB_S2_B);
        let p2_2 = self.dn2.downsample(p3_4, p3_5, &HB_S2_A, &HB_S2_B);
        let p2_3 = self.dn2.downsample(p3_6, p3_7, &HB_S2_A, &HB_S2_B);
        let p1_0 = self.dn1.downsample(p2_0, p2_1, &HB_S1_A, &HB_S1_B);
        let p1_1 = self.dn1.downsample(p2_2, p2_3, &HB_S1_A, &HB_S1_B);
        let out = self.dn0.downsample(p1_0, p1_1, &HB_S0_A, &HB_S0_B);
        (out[0], out[1])
    }
}

// ============================================================================
// Dynamic Vacuum Tube Models (Presence 8x/16x Class-A Triode & Airy 4x)
// ============================================================================

/// Precomputed oversampled-rate filter and RC envelope coefficients for
/// `DynamicTriodeStage` (stored for both 8x and HQ 16x so switching is instant).
#[derive(Debug, Clone, Copy, Default)]
struct TriodeRateCoeffs {
    w_miller_base: f64,
    w_miller_one_plus: f64,
    a_bite: f64,
    a_grid_att: f64,
    a_grid_rel: f64,
    a_cath: f64,
    a_sag_att: f64,
    a_sag_rel: f64,
    a_flux: f64,
}

impl TriodeRateCoeffs {
    fn for_rate(sr_os: f64, tol_miller: f64) -> Self {
        let w_miller_base = 2.0 * PI * (38_000.0 * tol_miller) / sr_os;
        Self {
            w_miller_base,
            w_miller_one_plus: 1.0 + w_miller_base,
            a_bite: 1.0 - (-2.0 * PI * DynamicTriodeStage::BITE_CORNER_HZ / sr_os).exp(),
            // Original full-OS-rate asymmetric RC envelopes (preserves exact HF peak rectification)
            a_grid_att: 1.0 - (-1.0 / (0.0012 * sr_os)).exp(),
            a_grid_rel: 1.0 - (-1.0 / (0.038 * sr_os)).exp(),
            a_cath: 1.0 - (-1.0 / (0.014 * sr_os)).exp(),
            a_sag_att: 1.0 - (-1.0 / (0.016 * sr_os)).exp(),
            a_sag_rel: 1.0 - (-1.0 / (0.085 * sr_os)).exp(),
            a_flux: 1.0 - (-2.0 * PI * 4_600.0 / sr_os).exp(),
        }
    }
}

/// Dynamic Class-A single-ended triode + output transformer hysteresis model
/// (Presence branch, selectable 8x low-CPU or HQ 16x oversampling).
///
/// Models real time-dependent vacuum tube physics rather than a static curve:
/// - **Dynamic Miller capacitance**: instantaneous level modulates the HF grid
///   pole, producing organic frequency-dependent reactive hysteresis.
/// - **Grid-current conduction & cathode self-bias RC**: fast transients hit
///   an uncharged grid for articulate foreground focus while sustained energy
///   shifts the operating point and blooms warm even (2nd) harmonics behind it.
/// - **B+ power supply sag**: plate current demand droops local decoupling and
///   couples gently with the shared stereo PSU rail, lowering transconductance
///   and headroom under load and recovering organically on release.
/// - **Output transformer magnetic flux hysteresis**: low-passed magnetic flux
///   `B` lags signal `H` through a smooth Fröhlich core saturation curve.
/// - **Exact harmonic residual output**: emits `(core, harm)` where `harm`
///   subtracts the instantaneous small-signal slope `sech^2(bias) * sqrt(B+)`
///   so the downstream 3D depth halo disperses pure harmonics with zero comb
///   filtering on the dry signal.
#[derive(Debug, Clone, Copy, Default)]
struct DynamicTriodeStage {
    // Component-tolerance offsets (per-channel analog tube matching ~3%)
    drive_gain: f64,
    tol_bias: f64,
    // Precomputed oversampled-rate audio & RC envelope coefficients (8x and HQ 16x)
    rate_8x: TriodeRateCoeffs,
    rate_16x: TriodeRateCoeffs,
    // Dynamic circuit states
    lp_bite: f64,
    miller_z: f64,
    grid_env: f64,
    cath_v: f64,
    sag_env: f64,
    flux_state: f64,
}

impl DynamicTriodeStage {
    /// Softplus knee width for tactile grid-current bite (`0.5 * sqrt(0.015)`).
    const GRID_KNEE_EPS: f64 = 0.015;
    const GRID_KNEE_HALF_SQRT: f64 = 0.061_237_243_569_579_45;
    /// Thin +0.60 dB pre-saturation high-end grid bias (`10^(0.6/20) - 1`).
    const BITE_PRE_EMPH: f64 = 0.071_519_305;
    /// Presence bite crossover centered in `2137–2215 Hz` (`2176 Hz`).
    const BITE_CORNER_HZ: f64 = 2_176.0;
    /// Smooth C^inf low-level space-charge micro-knee (restores midrange presence
    /// density across real bus RMS levels `-26..-12 dBFS` and self-limits on peaks).
    const MICRO_KNEE_WEIGHT: f64 = 0.068;
    const MICRO_KNEE_GAIN: f64 = 6.2;
    const MICRO_KNEE_BIAS: f64 = 0.34;
    const MICRO_KNEE_DF_SCALE: f64 = 0.62 * Self::MICRO_KNEE_GAIN * Self::MICRO_KNEE_GAIN;

    fn configure(&mut self, sr_base: f64, ch_idx: usize) {
        let sr_base = sr_base.max(8_000.0);
        // Subtle real-world L/R matched-pair tube tolerance (~3% drive, ~6% bias/Miller)
        let (td, tb, tm) = if ch_idx == 0 {
            (1.0, 1.0, 1.0)
        } else {
            (1.032, 0.94, 1.06)
        };
        self.drive_gain = PRESENCE_TUBE_DRIVE * td;
        self.tol_bias = tb;
        self.rate_8x = TriodeRateCoeffs::for_rate(sr_base * 8.0, tm);
        self.rate_16x = TriodeRateCoeffs::for_rate(sr_base * 16.0, tm);
    }

    fn reset(&mut self) {
        self.lp_bite = 0.0;
        self.miller_z = 0.0;
        self.grid_env = 0.0;
        self.cath_v = 0.0;
        self.sag_env = 0.0;
        self.flux_state = 0.0;
    }

    #[inline]
    fn sag_state(&self) -> f64 {
        self.sag_env
    }

    /// Process one oversampled sample with the exact original per-sample dynamic
    /// triode equations (grid/cathode/B+ envelopes evaluated at full OS rate),
    /// using branchless `fast_tanh` and precomputed Miller algebra.
    #[inline]
    fn process_os_exact(
        &mut self,
        x: f64,
        shared_psu_sag: f64,
        rc: &TriodeRateCoeffs,
    ) -> (f64, f64) {
        let v_raw = x * self.drive_gain;

        // 0. Thin +0.60 dB high-end bias into grid centered at 2.176 kHz (2137–2215 Hz)
        self.lp_bite += rc.a_bite * (v_raw - self.lp_bite);
        let v_in = v_raw + Self::BITE_PRE_EMPH * (v_raw - self.lp_bite);

        // 1. Open dynamic Miller capacitance (~38 kHz idle -> ~19 kHz hot)
        let inst_mag = fast_min(v_in.abs(), 2.5);
        let g_m = rc.w_miller_base / (rc.w_miller_one_plus + 0.50 * inst_mag);
        self.miller_z += g_m * (v_in - self.miller_z);
        let vg = self.miller_z;

        // 2. Grid-current conduction rectification on positive excursions (exact OS rate)
        let pos_excess = fast_max(vg - 0.09, 0.0);
        let a_g = if pos_excess > self.grid_env {
            rc.a_grid_att
        } else {
            rc.a_grid_rel
        };
        self.grid_env += a_g * (pos_excess - self.grid_env);

        // 3. Plate supply B+ sag (65% local decoupling + 35% shared stereo PSU rail)
        let demand = fast_min(vg * vg, 3.0);
        let a_s = if demand > self.sag_env {
            rc.a_sag_att
        } else {
            rc.a_sag_rel
        };
        self.sag_env += a_s * (demand - self.sag_env);
        let eff_sag = 0.65 * self.sag_env + 0.35 * shared_psu_sag;
        let b_plus = 1.0 / (1.0 + 0.24 * eff_sag);
        let sqrt_b = b_plus.sqrt();
        let inv_sqrt_b = 1.0 / sqrt_b;

        // 4. Class-A triode transfer with quiescent + dynamic grid/cathode bias
        let bias = 0.24 * self.tol_bias + 0.36 * self.grid_env + 0.28 * self.cath_v;
        let u = vg * inv_sqrt_b;

        // Tactile C^inf softplus grid-current knee on positive peaks (zero slope kink at u = 0)
        let g_pos = 0.5 * (u + (u * u + Self::GRID_KNEE_EPS).sqrt()) - Self::GRID_KNEE_HALF_SQRT;
        let u_grid = u - 0.19 * (g_pos * g_pos) / (1.0 + g_pos);

        let tanh_b = fast_tanh(bias);
        // Low-level space-charge micro-knee: keeps midrange presence alive at -26..-12 dBFS
        // and self-limits smoothly as main triode saturation + B+ sag take over on peaks
        let micro_bias = Self::MICRO_KNEE_BIAS * self.tol_bias + 0.14 * self.grid_env;
        let tanh_mb = fast_tanh(micro_bias);
        let micro =
            Self::MICRO_KNEE_WEIGHT * (fast_tanh(Self::MICRO_KNEE_GAIN * u + micro_bias) - tanh_mb);

        let y_plate = ((fast_tanh(u_grid + bias) - tanh_b) + micro) * b_plus;

        // 5. Cathode bypass capacitor tracks rectified plate current (exact OS rate)
        self.cath_v += rc.a_cath * (fast_max(y_plate, 0.0) - self.cath_v);

        // 6. Output transformer magnetic flux lag + smooth Fröhlich core saturation
        self.flux_state += rc.a_flux * (y_plate - self.flux_state);
        let f_val = self.flux_state;
        let f_sat = f_val / (1.0 + 0.5184 * f_val * f_val).sqrt();
        let y_xfmr = y_plate + 0.26 * (f_sat - f_val);

        // 7. Describing-function fundamental cancellation -> pure harmonic + hysteresis residual
        let u_peak_sq = 2.0 * self.sag_env / b_plus;
        let g_micro_df = Self::MICRO_KNEE_WEIGHT
            * Self::MICRO_KNEE_GAIN
            * (1.0 - tanh_mb * tanh_mb)
            / (1.0 + Self::MICRO_KNEE_DF_SCALE * u_peak_sq).sqrt();
        let g_inst = ((1.0 - tanh_b * tanh_b) + g_micro_df) * sqrt_b;
        let y_harm = y_xfmr - g_inst * vg;

        (y_xfmr * TUBE_POST_GAIN, y_harm * TUBE_POST_GAIN)
    }

    /// Process an 8x-oversampled frame for one base-rate sample.
    #[inline]
    fn process_frame_8x(
        &mut self,
        xs: [f64; 8],
        shared_psu_sag: f64,
    ) -> ([f64; 8], [f64; 8]) {
        let rc = self.rate_8x;
        let mut out_core = [0.0; 8];
        let mut out_harm = [0.0; 8];
        for k in 0..8 {
            let (c, h) = self.process_os_exact(xs[k], shared_psu_sag, &rc);
            out_core[k] = c;
            out_harm[k] = h;
        }
        (out_core, out_harm)
    }

    /// Process a 16x-oversampled HQ frame (two 8-sample chunks) for one base-rate sample.
    #[inline]
    fn process_frame_16x(
        &mut self,
        xs_lo: [f64; 8],
        xs_hi: [f64; 8],
        shared_psu_sag: f64,
    ) -> ([f64; 8], [f64; 8], [f64; 8], [f64; 8]) {
        let rc = self.rate_16x;
        let mut c_lo = [0.0; 8];
        let mut h_lo = [0.0; 8];
        let mut c_hi = [0.0; 8];
        let mut h_hi = [0.0; 8];
        for k in 0..8 {
            let (c, h) = self.process_os_exact(xs_lo[k], shared_psu_sag, &rc);
            c_lo[k] = c;
            h_lo[k] = h;
        }
        for k in 0..8 {
            let (c, h) = self.process_os_exact(xs_hi[k], shared_psu_sag, &rc);
            c_hi[k] = c;
            h_hi[k] = h;
        }
        (c_lo, h_lo, c_hi, h_hi)
    }
}

/// Precomputed oversampled-rate audio filter poles for `DynamicPushPullStage`
/// (stored for both 8x and HQ 16x so toggling HQ is instant and click-free).
#[derive(Debug, Clone, Copy, Default)]
struct PushPullRateCoeffs {
    w_miller_base: f64,
    w_miller_one_plus: f64,
    a_air: f64,
}

impl PushPullRateCoeffs {
    fn for_rate(sr_os: f64) -> Self {
        let w_miller_base = 2.0 * PI * 30_000.0 / sr_os;
        Self {
            w_miller_base,
            w_miller_one_plus: 1.0 + w_miller_base,
            // Gentle air pre-emphasis corner at 6.2 kHz
            a_air: 1.0 - (-2.0 * PI * 6_200.0 / sr_os).exp(),
        }
    }
}

/// Dynamic symmetric Class-AB push-pull bright valve model
/// (Airy branch, selectable 8x low-CPU or HQ 16x oversampling).
///
/// Strictly odd-symmetric (`f(-x) = -f(x)`) so Airy retains its clean, silky
/// odd-harmonic bus sheen while responding dynamically like a real push-pull
/// output stage:
/// - **HF air pre-emphasis** into the valve pair.
/// - **Symmetric dynamic Miller capacitance** (depends solely on `|v|`).
/// - **Fast transient screen-grid envelope** for open micro-transient sheen.
/// - **Shared B+ power supply sag** with physical `sqrt(B+)` transconductance
///   modulation and smooth rail recovery.
#[derive(Debug, Clone, Copy, Default)]
struct DynamicPushPullStage {
    rate_8x: PushPullRateCoeffs,
    rate_16x: PushPullRateCoeffs,
    a_fast_att: f64,
    a_fast_rel: f64,
    a_sag_att: f64,
    a_sag_rel: f64,
    lp_air: f64,
    miller_z: f64,
    fast_env: f64,
    sag_env: f64,
}

impl DynamicPushPullStage {
    fn configure(&mut self, sr_base: f64) {
        let sr_base = sr_base.max(8_000.0);
        self.rate_8x = PushPullRateCoeffs::for_rate(sr_base * 8.0);
        self.rate_16x = PushPullRateCoeffs::for_rate(sr_base * 16.0);
        // Base-rate transient screen & PSU sag envelopes (0.9 ms .. 80 ms)
        self.a_fast_att = 1.0 - (-1.0 / (0.0009 * sr_base)).exp();
        self.a_fast_rel = 1.0 - (-1.0 / (0.024 * sr_base)).exp();
        self.a_sag_att = 1.0 - (-1.0 / (0.014 * sr_base)).exp();
        self.a_sag_rel = 1.0 - (-1.0 / (0.080 * sr_base)).exp();
    }

    fn reset(&mut self) {
        self.lp_air = 0.0;
        self.miller_z = 0.0;
        self.fast_env = 0.0;
        self.sag_env = 0.0;
    }

    #[inline]
    fn sag_state(&self) -> f64 {
        self.sag_env
    }

    #[inline]
    fn process_chunk_8(
        &mut self,
        xs: [f64; 8],
        u_scale: f64,
        out_scale: f64,
        rc: PushPullRateCoeffs,
    ) -> ([f64; 8], (f64, f64)) {
        let a_air = rc.a_air;
        let w_m = rc.w_miller_base;
        let w_m1 = rc.w_miller_one_plus;

        let mut lp_air = self.lp_air;
        let mut v_air = [0.0; 8];
        for k in 0..8 {
            let v_in = xs[k] * AIRY_TUBE_DRIVE;
            lp_air += a_air * (v_in - lp_air);
            v_air[k] = v_in + 0.28 * (v_in - lp_air);
        }
        self.lp_air = lp_air;

        let mut g_m = [0.0; 8];
        for k in 0..8 {
            g_m[k] = w_m / (w_m1 + 0.50 * fast_min(v_air[k].abs(), 2.5));
        }
        let mut miller_z = self.miller_z;
        let mut vg = [0.0; 8];
        for k in 0..8 {
            miller_z += g_m[k] * (v_air[k] - miller_z);
            vg[k] = miller_z;
        }
        self.miller_z = miller_z;

        let mut out = [0.0; 8];
        for k in 0..8 {
            let u = vg[k] * u_scale;
            out[k] = (0.72 * fast_tanh(u) + 0.28 * (u / (1.0 + u * u).sqrt())) * out_scale;
        }

        let mut mag_acc = 0.0;
        let mut dem_acc = 0.0;
        for v in vg {
            mag_acc += v.abs();
            dem_acc += fast_min(v * v, 3.0);
        }
        (out, (mag_acc, dem_acc))
    }

    #[inline]
    fn commit_envelopes(&mut self, mag_avg: f64, dem_avg: f64) {
        let a_f = if mag_avg > self.fast_env {
            self.a_fast_att
        } else {
            self.a_fast_rel
        };
        self.fast_env += a_f * (mag_avg - self.fast_env);

        let a_s = if dem_avg > self.sag_env {
            self.a_sag_att
        } else {
            self.a_sag_rel
        };
        self.sag_env += a_s * (dem_avg - self.sag_env);
    }

    /// Process an 8x-oversampled frame for one base-rate sample.
    #[inline]
    fn process_frame_8x(&mut self, xs: [f64; 8], shared_psu_sag: f64) -> [f64; 8] {
        let eff_sag = 0.65 * self.sag_env + 0.35 * shared_psu_sag;
        let b_plus = 1.0 / (1.0 + 0.24 * eff_sag);
        let u_scale = (1.0 + 0.16 * self.fast_env) / b_plus.sqrt();
        let out_scale = b_plus * TUBE_POST_GAIN;

        let (out, (mag_acc, dem_acc)) =
            self.process_chunk_8(xs, u_scale, out_scale, self.rate_8x);
        const INV_8: f64 = 0.125;
        self.commit_envelopes(mag_acc * INV_8, dem_acc * INV_8);
        out
    }

    /// Process a 16x-oversampled HQ frame (two 8-sample chunks) for one base-rate sample.
    #[inline]
    fn process_frame_16x(
        &mut self,
        xs_lo: [f64; 8],
        xs_hi: [f64; 8],
        shared_psu_sag: f64,
    ) -> ([f64; 8], [f64; 8]) {
        let eff_sag = 0.65 * self.sag_env + 0.35 * shared_psu_sag;
        let b_plus = 1.0 / (1.0 + 0.24 * eff_sag);
        let u_scale = (1.0 + 0.16 * self.fast_env) / b_plus.sqrt();
        let out_scale = b_plus * TUBE_POST_GAIN;
        let rc = self.rate_16x;

        let (lo, (m0, d0)) = self.process_chunk_8(xs_lo, u_scale, out_scale, rc);
        let (hi, (m1, d1)) = self.process_chunk_8(xs_hi, u_scale, out_scale, rc);
        const INV_16: f64 = 0.0625;
        self.commit_envelopes((m0 + m1) * INV_16, (d0 + d1) * INV_16);
        (lo, hi)
    }
}

// ============================================================================
// Presence 3D Harmonic Depth Stage (Allpass Dispersion + Sub-ms Halo Delay)
// ============================================================================

/// 1st-order unity-magnitude allpass filter for smooth phase dispersion.
#[derive(Debug, Clone, Copy, Default)]
struct Allpass1 {
    a: f64,
    x1: f64,
    y1: f64,
}

impl Allpass1 {
    fn configure(&mut self, fc: f64, sr: f64) {
        let fc = fc.clamp(40.0, sr * 0.45);
        let t = (PI * fc / sr).tan();
        self.a = (t - 1.0) / (t + 1.0);
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.a * (x - self.y1) + self.x1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

/// Zero-allocation fixed ring buffer for sub-millisecond early-field harmonic delay.
#[derive(Clone)]
struct MicroDelay {
    buf: [f64; HALO_DELAY_BUF_LEN],
    write_pos: usize,
    delay_samples: usize,
}

impl Default for MicroDelay {
    fn default() -> Self {
        Self {
            buf: [0.0; HALO_DELAY_BUF_LEN],
            write_pos: 0,
            delay_samples: 1,
        }
    }
}

impl MicroDelay {
    fn configure(&mut self, delay_ms: f64, sr: f64) {
        let samples = ((delay_ms * 0.001 * sr).round() as usize)
            .clamp(1, HALO_DELAY_BUF_LEN - 1);
        self.delay_samples = samples;
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        self.buf[self.write_pos] = x;
        let read_pos = (self.write_pos + HALO_DELAY_BUF_LEN - self.delay_samples)
            & HALO_DELAY_BUF_MASK;
        let y = self.buf[read_pos];
        self.write_pos = (self.write_pos + 1) & HALO_DELAY_BUF_MASK;
        y
    }
}

/// Per-channel Presence 3D harmonic depth processor.
///
/// Operates on two aligned streams from the 16x dynamic triode:
/// - **Core**: Fruity Filter -> thin, mastering-grade high shelf
///   (`+0.9 dB @ 5.2 kHz`) so upper harmonics stay open without low-mid
///   darkening or top-end hype. Stays phase-coherent with dry and with the
///   Airy branch in `Both` mode.
/// - **3D Halo** (from pure nonlinear harmonic residual only, zero dry
///   fundamental): DC block -> Fruity Filter -> subtle `+0.6 dB @ 5.2 kHz`
///   sheen -> stereo-staggered 2-stage allpass phase dispersion -> sub-ms
///   early-field micro-delay (`0.48 ms` L, `0.73 ms` R) -> `14.5 kHz` air
///   damping so harmonics wrap smoothly *behind* the crisp dry foreground.
#[derive(Clone)]
struct PresenceDepthStage {
    // Core contour
    air_eq: Biquad,
    // 3D harmonic halo path
    halo_dc: DcBlocker,
    halo_filter: FruityFilterSvf,
    halo_air_eq: Biquad,
    ap1: Allpass1,
    ap2: Allpass1,
    micro_delay: MicroDelay,
    damp_alpha: f64,
    damp_z: f64,
}

impl Default for PresenceDepthStage {
    fn default() -> Self {
        Self {
            air_eq: Biquad::identity(),
            halo_dc: DcBlocker::default(),
            halo_filter: FruityFilterSvf::default(),
            halo_air_eq: Biquad::identity(),
            ap1: Allpass1::default(),
            ap2: Allpass1::default(),
            micro_delay: MicroDelay::default(),
            damp_alpha: 0.5,
            damp_z: 0.0,
        }
    }
}

impl PresenceDepthStage {
    fn configure(&mut self, sr: f64, ch_idx: usize) {
        // Thin, mastering-grade air lift on the wet core (no low-mid body darkening)
        self.air_eq.set_high_shelf(5_200.0, 0.65, 0.9, sr);

        // Pure-harmonic 3D depth halo with subtle upper-harmonic openness
        self.halo_dc.configure(15.0, sr);
        self.halo_filter
            .configure(FRUITY_FILTER_CUTOFF_HZ, FRUITY_FILTER_RESO, sr);
        self.halo_air_eq.set_high_shelf(5_200.0, 0.65, 0.6, sr);

        // Stereo-staggered allpass frequencies & prime-ratio sub-ms micro-delays
        // (well below Haas echo threshold, pure holographic depth around dry image)
        let (fc1, fc2, delay_ms) = if ch_idx == 0 {
            (1_850.0, 5_100.0, 0.48)
        } else {
            (2_230.0, 6_150.0, 0.73)
        };
        self.ap1.configure(fc1, sr);
        self.ap2.configure(fc2, sr);
        self.micro_delay.configure(delay_ms, sr);

        // Open 14.5 kHz air-absorption damping on the diffused halo
        let fc_damp = 14_500.0_f64.min(sr * 0.45);
        self.damp_alpha = 1.0 - (-2.0 * PI * fc_damp / sr).exp();
    }

    fn reset(&mut self) {
        self.air_eq.reset();
        self.halo_dc.reset();
        self.halo_filter.reset();
        self.halo_air_eq.reset();
        self.ap1.reset();
        self.ap2.reset();
        self.micro_delay.reset();
        self.damp_z = 0.0;
    }

    #[inline]
    fn shape_core(&mut self, filtered_core: f64) -> f64 {
        self.air_eq.process(filtered_core)
    }

    #[inline]
    fn process_halo(&mut self, raw_harm: f64) -> f64 {
        let dc_clean = self.halo_dc.process(raw_harm);
        let shaped = self.halo_air_eq.process(self.halo_filter.process(dc_clean));
        let disp = self.ap2.process(self.ap1.process(shaped));
        let delayed = self.micro_delay.process(disp);
        self.damp_z += self.damp_alpha * (delayed - self.damp_z);
        self.damp_z
    }
}

// ============================================================================
// One-Pole DC Blocker (WaveShaper `Center` mode + safety)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
struct DcBlocker {
    r: f64,
    x1: f64,
    y1: f64,
}

impl DcBlocker {
    fn configure(&mut self, cutoff_hz: f64, sr: f64) {
        self.r = (-2.0 * PI * cutoff_hz / sr).exp();
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

// ============================================================================
// ITU-R BS.1770-4 K-Weighting Filter + Smoothed Automatic Gain Staging
// ============================================================================

/// Sample-rate-agnostic ITU-R BS.1770-4 K-weighting filter (LUFS loudness curve).
///
/// Two cascaded biquads:
/// 1. Pre-filter high shelf (`+4.0 dB` above `1681.97 Hz`, `Q = 0.7072`) modeling
///    acoustic head diffraction and upper-mid/high ear sensitivity.
/// 2. Revised low-frequency B-curve (RLB) 2nd-order high-pass (`38.14 Hz`, `Q = 0.5003`)
///    so sub-bass energy below the hearing curve cannot mask upper-band EQ changes.
#[derive(Debug, Clone, Copy)]
struct KWeightFilter {
    shelf: Biquad,
    hp: Biquad,
}

impl Default for KWeightFilter {
    fn default() -> Self {
        Self {
            shelf: Biquad::identity(),
            hp: Biquad::identity(),
        }
    }
}

impl KWeightFilter {
    fn configure(&mut self, sr: f64) {
        // Exact ITU-R BS.1770-4 analog prototype parameters (matches official 48 kHz
        // reference coefficients to 14 significant digits and scales accurately to any SR).
        let db = 3.999_843_853_973_347_f64;
        let f0_shelf = 1_681.974_450_955_533_f64.min(sr * 0.45);
        let q_shelf = 0.707_175_236_955_419_6_f64;
        let vh = 10.0_f64.powf(db / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let k_s = (PI * f0_shelf / sr).tan();
        let inv_a0_s = 1.0 / (1.0 + k_s / q_shelf + k_s * k_s);
        self.shelf = Biquad {
            b0: (vh + vb * k_s / q_shelf + k_s * k_s) * inv_a0_s,
            b1: 2.0 * (k_s * k_s - vh) * inv_a0_s,
            b2: (vh - vb * k_s / q_shelf + k_s * k_s) * inv_a0_s,
            a1: 2.0 * (k_s * k_s - 1.0) * inv_a0_s,
            a2: (1.0 - k_s / q_shelf + k_s * k_s) * inv_a0_s,
            z1: 0.0,
            z2: 0.0,
        };

        let f0_hp = 38.135_470_876_024_44_f64.min(sr * 0.45);
        let q_hp = 0.500_327_037_323_877_3_f64;
        let k_h = (PI * f0_hp / sr).tan();
        let inv_a0_h = 1.0 / (1.0 + k_h / q_hp + k_h * k_h);
        self.hp = Biquad {
            b0: inv_a0_h,
            b1: -2.0 * inv_a0_h,
            b2: inv_a0_h,
            a1: 2.0 * (k_h * k_h - 1.0) * inv_a0_h,
            a2: (1.0 - k_h / q_hp + k_h * k_h) * inv_a0_h,
            z1: 0.0,
            z2: 0.0,
        };
    }

    fn reset(&mut self) {
        self.shelf.reset();
        self.hp.reset();
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        self.hp.process(self.shelf.process(x))
    }
}

/// Bus-grade smoothed K-weighted (ITU-R BS.1770-4 / LUFS) loudness matcher.
///
/// Measures the time-aligned pre-processing (dry) and post-EQ (wet) signals
/// through matched K-weighting filters using a 350 ms energy integration window,
/// computes the exact perceptual loudness ratio, holds the last valid gain below
/// `-54 dBFS` so pauses and phrase gaps never cause gain jumps on re-entry,
/// clamps compensation to `[-3.0, +3.0] dB`, and slews applied gain smoothly
/// with a 250 ms one-pole envelope.
#[derive(Debug, Clone, Copy)]
struct AutoGainMatcher {
    rms_alpha: f64,
    gain_alpha: f64,
    bypass_alpha: f64,
    in_sq: f64,
    out_sq: f64,
    gain_lin: f64,
    k_in: [KWeightFilter; MAX_CHANNELS],
    k_out: [KWeightFilter; MAX_CHANNELS],
}

impl Default for AutoGainMatcher {
    fn default() -> Self {
        Self {
            rms_alpha: 0.001,
            gain_alpha: 0.001,
            bypass_alpha: 0.01,
            in_sq: 0.0,
            out_sq: 0.0,
            gain_lin: 1.0,
            k_in: [KWeightFilter::default(); MAX_CHANNELS],
            k_out: [KWeightFilter::default(); MAX_CHANNELS],
        }
    }
}

impl AutoGainMatcher {
    /// Silence gate threshold: -54 dBFS in K-weighted mean-square power.
    const GATE_POWER: f64 = 3.981e-6; // 10^(-54/10)
    /// Maximum correction bounds: ±3.0 dB.
    const MIN_GAIN: f64 = 0.707_945_8; // -3 dB
    const MAX_GAIN: f64 = 1.412_537_5; // +3 dB

    fn configure(&mut self, sr: f64) {
        self.rms_alpha = 1.0 - (-1.0 / (0.350 * sr)).exp();
        self.gain_alpha = 1.0 - (-1.0 / (0.250 * sr)).exp();
        self.bypass_alpha = 1.0 - (-1.0 / (0.020 * sr)).exp();
        for ch in 0..MAX_CHANNELS {
            self.k_in[ch].configure(sr);
            self.k_out[ch].configure(sr);
        }
    }

    fn reset(&mut self) {
        self.in_sq = 0.0;
        self.out_sq = 0.0;
        self.gain_lin = 1.0;
        for ch in 0..MAX_CHANNELS {
            self.k_in[ch].reset();
            self.k_out[ch].reset();
        }
    }

    /// Clear energy/filter history while holding the learned `gain_lin`
    /// (used while master bypass is active so stale pre-bypass energy cannot
    /// skew the first frames on re-engage).
    fn clear_detectors(&mut self) {
        self.in_sq = 0.0;
        self.out_sq = 0.0;
        for ch in 0..MAX_CHANNELS {
            self.k_in[ch].reset();
            self.k_out[ch].reset();
        }
    }

    /// Update K-weighted loudness trackers with time-aligned dry/wet frames and
    /// return the smoothed linear makeup gain to apply to the wet output.
    ///
    /// - Below `-54 dBFS`, the last valid gain is held (no silence reset) so
    ///   phrase gaps and transport stops do not drop compensation on re-entry.
    /// - When `enabled` is false, detectors stay warm for click-free re-engage
    ///   while applied gain smoothly releases to unity (`1.0`).
    #[inline]
    fn tick(
        &mut self,
        dry_frame: &[f64; MAX_CHANNELS],
        wet_frame: &[f64; MAX_CHANNELS],
        num_ch: usize,
        enabled: bool,
    ) -> f64 {
        let mut in_pow = 0.0;
        let mut out_pow = 0.0;
        for ch in 0..num_ch {
            let kd = self.k_in[ch].process(dry_frame[ch]);
            let kw = self.k_out[ch].process(wet_frame[ch]);
            in_pow += kd * kd;
            out_pow += kw * kw;
        }
        let inv_ch = 1.0 / (num_ch as f64);
        self.in_sq += self.rms_alpha * (in_pow * inv_ch - self.in_sq);
        self.out_sq += self.rms_alpha * (out_pow * inv_ch - self.out_sq);

        if !enabled {
            self.gain_lin += self.bypass_alpha * (1.0 - self.gain_lin);
            return self.gain_lin;
        }

        let target = if self.in_sq > Self::GATE_POWER && self.out_sq > Self::GATE_POWER {
            (self.in_sq / self.out_sq)
                .sqrt()
                .clamp(Self::MIN_GAIN, Self::MAX_GAIN)
        } else {
            self.gain_lin
        };

        self.gain_lin += self.gain_alpha * (target - self.gain_lin);
        self.gain_lin
    }

    #[inline]
    fn current_gain_db(&self) -> f32 {
        (20.0 * self.gain_lin.max(1e-6).log10()) as f32
    }
}

// ============================================================================
// Per-Channel Processing Chain
// ============================================================================

#[derive(Clone)]
struct ChannelChain {
    hp_minphase: Biquad,
    hp_linphase: LinPhaseSplitter,
    tone_eq: Biquad,
    presence_pre_eq: Biquad,
    os_presence: OversamplerPresenceDual,
    os_airy: OversamplerAiry,
    tube_presence: DynamicTriodeStage,
    tube_airy: DynamicPushPullStage,
    dc_presence: DcBlocker,
    dc_airy: DcBlocker,
    filter_presence: FruityFilterSvf,
    filter_airy: FruityFilterSvf,
    presence_depth: PresenceDepthStage,
    final_mid_eq: Biquad,
    final_high_eq: Biquad,
}

impl Default for ChannelChain {
    fn default() -> Self {
        Self {
            hp_minphase: Biquad::identity(),
            hp_linphase: LinPhaseSplitter::default(),
            tone_eq: Biquad::identity(),
            presence_pre_eq: Biquad::identity(),
            os_presence: OversamplerPresenceDual::default(),
            os_airy: OversamplerAiry::default(),
            tube_presence: DynamicTriodeStage::default(),
            tube_airy: DynamicPushPullStage::default(),
            dc_presence: DcBlocker::default(),
            dc_airy: DcBlocker::default(),
            filter_presence: FruityFilterSvf::default(),
            filter_airy: FruityFilterSvf::default(),
            presence_depth: PresenceDepthStage::default(),
            final_mid_eq: Biquad::identity(),
            final_high_eq: Biquad::identity(),
        }
    }
}

impl ChannelChain {
    fn reset_filters(&mut self) {
        self.hp_minphase.reset();
        self.hp_linphase.reset();
        self.tone_eq.reset();
        self.presence_pre_eq.reset();
        self.os_presence.reset();
        self.os_airy.reset();
        self.tube_presence.reset();
        self.tube_airy.reset();
        self.dc_presence.reset();
        self.dc_airy.reset();
        self.filter_presence.reset();
        self.filter_airy.reset();
        self.presence_depth.reset();
        self.final_mid_eq.reset();
        self.final_high_eq.reset();
    }
}

// ============================================================================
// Top-Level MixboxDsp
// ============================================================================

/// Complete per-instance zero-allocation DSP state for `Mixbox`.
pub struct MixboxDsp {
    pub sample_rate: f64,
    pub linear_phase_active: bool,
    hq_oversampling_active: bool,
    channels: [ChannelChain; MAX_CHANNELS],
    agc: AutoGainMatcher,
    // Smooth crossfade weights (0..1) for click-free saturation mode switching
    presence_gain: f64,
    airy_gain: f64,
    mode_smooth_alpha: f64,
    // Cached final EQ & trim gains to avoid recalculating trig/powf when stationary
    last_mid_db: f64,
    last_high_db: f64,
    last_trim_db: f64,
    last_trim_lin: f64,
    // Meter decay envelopes
    meter_in: [f32; MAX_CHANNELS],
    meter_out: [f32; MAX_CHANNELS],
    meter_release: f32,
}

impl Default for MixboxDsp {
    fn default() -> Self {
        let mut s = Self {
            sample_rate: 44_100.0,
            linear_phase_active: false,
            hq_oversampling_active: false,
            channels: [ChannelChain::default(), ChannelChain::default()],
            agc: AutoGainMatcher::default(),
            presence_gain: 0.0,
            airy_gain: 0.0,
            mode_smooth_alpha: 0.01,
            last_mid_db: f64::NAN,
            last_high_db: f64::NAN,
            last_trim_db: 0.0,
            last_trim_lin: 1.0,
            meter_in: [0.0; MAX_CHANNELS],
            meter_out: [0.0; MAX_CHANNELS],
            meter_release: 0.999,
        };
        s.reset_for_rate(44_100.0, false, SaturationMode::Off, 0.0, 0.0);
        s
    }
}

impl MixboxDsp {
    /// Current processing latency in samples (for host PDC).
    #[inline]
    #[must_use]
    pub fn latency_samples(&self) -> u32 {
        if self.linear_phase_active {
            LINPHASE_LATENCY as u32
        } else {
            0
        }
    }

    /// Reconfigure all sample-rate-dependent filters, FIR kernel, and smoothers.
    pub fn reset_for_rate(
        &mut self,
        sample_rate: f64,
        linear_phase: bool,
        sat_mode: SaturationMode,
        mid_db: f64,
        high_db: f64,
    ) {
        let sr = sample_rate.max(8_000.0);
        self.sample_rate = sr;
        self.linear_phase_active = linear_phase;
        self.mode_smooth_alpha = 1.0 - (-1.0 / (0.015 * sr)).exp();
        self.meter_release = (-1.0 / (0.180 * sr)).exp() as f32;

        let lin_kernel = design_linphase_hp6_kernel(SPLITTER_FREQ_HZ, sr);

        for (ch_idx, ch) in self.channels.iter_mut().enumerate() {
            ch.hp_minphase.set_highpass_6db(SPLITTER_FREQ_HZ, sr);
            ch.hp_linphase.set_kernel(&lin_kernel);
            ch.tone_eq.set_peaking(
                TONE_SHAPING_FREQ_HZ,
                TONE_SHAPING_Q,
                TONE_SHAPING_GAIN_DB,
                sr,
            );
            // Gentle pre-triode mid-presence focus (+0.65 dB @ 1.85 kHz, wide Q=0.85)
            // drives midrange harmonics (3.4–6.0 kHz) without low-mid mud
            ch.presence_pre_eq.set_peaking(1_850.0, 0.85, 0.65, sr);
            ch.tube_presence.configure(sr, ch_idx);
            ch.tube_airy.configure(sr);
            ch.dc_presence.configure(5.0, sr);
            ch.dc_airy.configure(12.0, sr);
            ch.filter_presence
                .configure(FRUITY_FILTER_CUTOFF_HZ, FRUITY_FILTER_RESO, sr);
            ch.filter_airy
                .configure(FRUITY_FILTER_CUTOFF_HZ, FRUITY_FILTER_RESO, sr);
            ch.presence_depth.configure(sr, ch_idx);
            ch.final_mid_eq
                .set_peaking(FINAL_EQ_MID_FREQ_HZ, FINAL_EQ_MID_Q, mid_db, sr);
            ch.final_high_eq.set_high_shelf(
                FINAL_EQ_HIGH_FREQ_HZ,
                FINAL_EQ_HIGH_SHELF_S,
                high_db,
                sr,
            );
            ch.reset_filters();
        }

        self.last_mid_db = mid_db;
        self.last_high_db = high_db;

        let (p_gain, a_gain) = sat_mode.branch_targets();
        self.presence_gain = p_gain;
        self.airy_gain = a_gain;

        self.agc.configure(sr);
        self.agc.reset();
        self.meter_in = [0.0; MAX_CHANNELS];
        self.meter_out = [0.0; MAX_CHANNELS];
    }

    #[inline]
    fn update_final_eq(&mut self, mid_db: f64, high_db: f64) {
        if (mid_db - self.last_mid_db).abs() > 1e-5 {
            self.last_mid_db = mid_db;
            let sr = self.sample_rate;
            for ch in &mut self.channels {
                ch.final_mid_eq
                    .set_peaking(FINAL_EQ_MID_FREQ_HZ, FINAL_EQ_MID_Q, mid_db, sr);
            }
        }
        if (high_db - self.last_high_db).abs() > 1e-5 {
            self.last_high_db = high_db;
            let sr = self.sample_rate;
            for ch in &mut self.channels {
                ch.final_high_eq.set_high_shelf(
                    FINAL_EQ_HIGH_FREQ_HZ,
                    FINAL_EQ_HIGH_SHELF_S,
                    high_db,
                    sr,
                );
            }
        }
    }

    /// Process a stereo or mono audio block in-place with zero allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn process_block(
        &mut self,
        buffer: &mut AudioBuffer,
        mid_eq_param: &FloatParam,
        high_eq_param: &FloatParam,
        sat_amount_param: &FloatParam,
        out_gain_param: &FloatParam,
        sat_mode: SaturationMode,
        linear_phase: bool,
        hq_oversampling: bool,
        agc_enabled: bool,
        bypass: bool,
        telemetry: &UiTelemetry,
    ) {
        let num_samples = buffer.num_samples();
        let num_ch = buffer.channels().min(MAX_CHANNELS);
        if num_samples == 0 || num_ch == 0 {
            return;
        }

        // Track latency state live when Linear Phase is toggled.
        if linear_phase != self.linear_phase_active {
            self.linear_phase_active = linear_phase;
            for ch in &mut self.channels {
                ch.hp_linphase.reset();
                ch.hp_minphase.reset();
            }
        }

        // Flush stage-3 oversampler history cleanly when toggling 8x <-> HQ 16x.
        if hq_oversampling != self.hq_oversampling_active {
            self.hq_oversampling_active = hq_oversampling;
            for ch in &mut self.channels {
                ch.os_presence.reset_stage3();
                ch.os_airy.reset_stage3();
            }
        }

        let (target_presence, target_airy) = sat_mode.branch_targets();

        let mut peak_in = [0.0f32; MAX_CHANNELS];
        let mut peak_out = [0.0f32; MAX_CHANNELS];

        // Fast bypass path: advance smoothers so there is no jump on un-bypass,
        // keep dry delay coherent in linear-phase mode, and flush stale AGC detectors
        // while preserving the learned gain_lin for click-free A/B re-engage.
        if bypass {
            self.agc.clear_detectors();
            for i in 0..num_samples {
                let _ = mid_eq_param.read();
                let _ = high_eq_param.read();
                let _ = sat_amount_param.read();
                let _ = out_gain_param.read();
                for ch in 0..num_ch {
                    let (inp, out) = buffer.io(ch);
                    let x = inp[i];
                    let y = if self.linear_phase_active {
                        self.channels[ch].hp_linphase.push_dry_only(f64::from(x)) as f32
                    } else {
                        x
                    };
                    out[i] = y;
                    peak_in[ch] = peak_in[ch].max(x.abs());
                    peak_out[ch] = peak_out[ch].max(y.abs());
                }
            }
            self.update_telemetry(num_ch, peak_in, peak_out, 0.0, num_samples, telemetry);
            return;
        }

        let mode_alpha = self.mode_smooth_alpha;

        for i in 0..num_samples {
            let mid_db = f64::from(mid_eq_param.read());
            let high_db = f64::from(high_eq_param.read());
            let sat_amount = (f64::from(sat_amount_param.read()) * 0.01).clamp(0.0, 1.0);
            let out_trim_db = f64::from(out_gain_param.read());
            if (out_trim_db - self.last_trim_db).abs() > 1e-6 {
                self.last_trim_db = out_trim_db;
                self.last_trim_lin = 10.0_f64.powf(out_trim_db / 20.0);
            }
            let out_trim_lin = self.last_trim_lin;

            self.update_final_eq(mid_db, high_db);

            self.presence_gain += mode_alpha * (target_presence - self.presence_gain);
            self.airy_gain += mode_alpha * (target_airy - self.airy_gain);
            let eff_presence_gain = self.presence_gain * sat_amount;
            let eff_airy_gain = self.airy_gain * sat_amount;
            let run_presence = eff_presence_gain > 1e-6;
            let run_airy = eff_airy_gain > 1e-6;

            // Shared stereo B+ power-supply rail sag snapshots (natural hardware PSU coupling)
            let shared_pres_sag = if num_ch == 2 {
                0.5 * (self.channels[0].tube_presence.sag_state()
                    + self.channels[1].tube_presence.sag_state())
            } else {
                self.channels[0].tube_presence.sag_state()
            };
            let shared_airy_sag = if num_ch == 2 {
                0.5 * (self.channels[0].tube_airy.sag_state()
                    + self.channels[1].tube_airy.sag_state())
            } else {
                self.channels[0].tube_airy.sag_state()
            };

            let mut dry_frame = [0.0f64; MAX_CHANNELS];
            let mut pres_core = [0.0f64; MAX_CHANNELS];
            let mut pres_halo = [0.0f64; MAX_CHANNELS];
            let mut airy_wet = [0.0f64; MAX_CHANNELS];

            // 1. Frequency Splitter + Per-Channel Dynamic Tube Branches
            for ch_idx in 0..num_ch {
                let x_f32 = buffer.input(ch_idx)[i];
                let x = f64::from(x_f32);
                peak_in[ch_idx] = peak_in[ch_idx].max(x_f32.abs());

                let chain = &mut self.channels[ch_idx];

                let (hp_sig, dry) = if self.linear_phase_active {
                    if run_presence || run_airy {
                        chain.hp_linphase.process(x)
                    } else {
                        (0.0, chain.hp_linphase.push_dry_only(x))
                    }
                } else {
                    (chain.hp_minphase.process(x), x)
                };
                dry_frame[ch_idx] = dry;

                if run_presence || run_airy {
                    // Tone Shaping 
                    let shaped_in = chain.tone_eq.process(hp_sig);

                    if run_presence {
                        // Setting 1 (Presence): gentle 1.85 kHz pre-presence focus into 8x (or HQ 16x)
                        // dynamic Class-A triode + transformer hysteresis -> matched (core, harmonic_residual).
                        let pres_in = chain.presence_pre_eq.process(shaped_in);
                        let (core_raw, harm_raw) = if hq_oversampling {
                            let (os_lo, os_hi) = chain.os_presence.upsample_16(pres_in);
                            let (c_lo, h_lo, c_hi, h_hi) = chain
                                .tube_presence
                                .process_frame_16x(os_lo, os_hi, shared_pres_sag);
                            chain
                                .os_presence
                                .downsample_16_dual(c_lo, h_lo, c_hi, h_hi)
                        } else {
                            let os_in = chain.os_presence.upsample_8(pres_in);
                            let (os_core, os_harm) =
                                chain.tube_presence.process_frame_8x(os_in, shared_pres_sag);
                            chain.os_presence.downsample_8_dual(os_core, os_harm)
                        };

                        // Gentle 5 Hz DC safety so dynamic asymmetric bias never shifts headroom
                        let core_clean = chain.dc_presence.process(core_raw);
                        let core_filtered = chain.filter_presence.process(core_clean);
                        pres_core[ch_idx] = chain.presence_depth.shape_core(core_filtered);
                        pres_halo[ch_idx] = chain.presence_depth.process_halo(harm_raw);
                    }

                    if run_airy {
                        // Setting 2 (Airy): 8x (or HQ 16x) dynamic symmetric push-pull bright valve
                        let valve_out = if hq_oversampling {
                            let (os_lo, os_hi) = chain.os_airy.upsample_16(shaped_in);
                            let (out_lo, out_hi) =
                                chain.tube_airy.process_frame_16x(os_lo, os_hi, shared_airy_sag);
                            chain.os_airy.downsample_16(out_lo, out_hi)
                        } else {
                            let os_in = chain.os_airy.upsample_8(shaped_in);
                            let os_out = chain.tube_airy.process_frame_8x(os_in, shared_airy_sag);
                            chain.os_airy.downsample_8(os_out)
                        };
                        let valve_centered = chain.dc_airy.process(valve_out);
                        airy_wet[ch_idx] = chain.filter_airy.process(valve_centered);
                    }
                }
            }

            // 2. Presence 3D Stereo M/S Harmonic Depth Matrix (forward Mid presence, open 3D Side halo)
            let mut pres_wet = [0.0f64; MAX_CHANNELS];
            if run_presence {
                if num_ch == 2 {
                    let core_m = 0.5 * (pres_core[0] + pres_core[1]);
                    let core_s = 0.5 * (pres_core[0] - pres_core[1]);
                    let core_l = 1.05 * core_m + 1.22 * core_s;
                    let core_r = 1.05 * core_m - 1.22 * core_s;

                    let halo_m = 0.5 * (pres_halo[0] + pres_halo[1]);
                    let halo_s = 0.5 * (pres_halo[0] - pres_halo[1]);
                    let halo_l = 0.78 * halo_m + 1.20 * halo_s;
                    let halo_r = 0.78 * halo_m - 1.20 * halo_s;

                    pres_wet[0] = core_l + 0.55 * halo_l;
                    pres_wet[1] = core_r + 0.55 * halo_r;
                } else {
                    // Mono bus: full forward midrange presence + dispersed 3D harmonic depth
                    pres_wet[0] = 1.05 * pres_core[0] + 0.48 * pres_halo[0];
                }
            }

            // 3. Dry + Wet sum -> Final 2-Band EQ (2428 Hz Peak cut, 5143 Hz High Shelf boost)
            let pres_scale = WET_BLEND_GAIN * eff_presence_gain;
            let airy_scale = WET_BLEND_GAIN * eff_airy_gain;
            let mut eq_frame = [0.0f64; MAX_CHANNELS];

            for ch_idx in 0..num_ch {
                let chain = &mut self.channels[ch_idx];
                let dry = dry_frame[ch_idx];
                let wet_sum = pres_wet[ch_idx] * pres_scale + airy_wet[ch_idx] * airy_scale;
                let pre_eq = dry + wet_sum;
                let after_mid = chain.final_mid_eq.process(pre_eq);
                let after_eq = chain.final_high_eq.process(after_mid);
                eq_frame[ch_idx] = after_eq;
            }

            // 4. Stereo-linked K-weighted (BS.1770-4) automatic gain staging + Out Gain trim
            let agc_gain = self.agc.tick(&dry_frame, &eq_frame, num_ch, agc_enabled);
            let total_gain = agc_gain * out_trim_lin;

            for ch_idx in 0..num_ch {
                let y = (eq_frame[ch_idx] * total_gain) as f32;
                buffer.output(ch_idx)[i] = y;
                peak_out[ch_idx] = peak_out[ch_idx].max(y.abs());
            }
        }

        let agc_db = self.agc.current_gain_db();
        self.update_telemetry(num_ch, peak_in, peak_out, agc_db, num_samples, telemetry);
    }

    fn update_telemetry(
        &mut self,
        num_ch: usize,
        peak_in: [f32; MAX_CHANNELS],
        peak_out: [f32; MAX_CHANNELS],
        agc_db: f32,
        num_samples: usize,
        telemetry: &UiTelemetry,
    ) {
        let block_decay = self.meter_release.powi(num_samples as i32);
        for ch in 0..MAX_CHANNELS {
            let src_ch = ch.min(num_ch - 1);
            self.meter_in[ch] = (self.meter_in[ch] * block_decay).max(peak_in[src_ch]);
            self.meter_out[ch] = (self.meter_out[ch] * block_decay).max(peak_out[src_ch]);
        }
        telemetry.store_meters(
            self.meter_in[0],
            self.meter_in[1],
            self.meter_out[0],
            self.meter_out[1],
            agc_db,
        );
    }
}
