# Mixbox

![Mixbox 1U Faceplate](screenshots/default.png)

**Mixbox** is a subtle enhancer and saturation plugin (CLAP, VST3, VST2, LV2, and Standalone) for your mix bus, instrument groups, or individual tracks. It is built in Rust with the [Truce](https://truce.audio) framework.

Mixbox adds gentle top-end sheen and increases clarity without taking away low-end weight or punch. Built as a native translation of a custom FL Studio Patcher preset I refined and used for years, it's now its own plugin. Great on mixes, vocals and even for mastering.

## What It Does

Mixbox focuses dynamic subtle tube saturation on the upper frequencies From there, a gentle two-band EQ lets you de-mud upper-mid frequencies and lift the highs without sounding harsh, followed by auto-gain and a final output trim.

## Controls

| Control | Options / Range | What It Does |
| --- | --- | --- |
| **ON / PWR** | Active / Bypass | Turns processing on or off. |
| **LIN / MIN** | Minimum / Linear Phase | **Minimum Phase** is zero-latency for tracking and live playing. **Linear Phase** keeps the blend maximally clean and transparent for mixing and mastering (adds a tiny bit of latency your DAW compensates for automatically). |
| **2.42 kHz** | `0.00` to `-1.00 dB` | Gently pulls back upper-mids to clean them up and tame harshness. |
| **5.14 kHz** | `0.00` to `+1.00 dB` | Opens up the top end for extra air and clarity. |
| **TUBE SAT** | `OFF` / `1` / `2` / `3` | Adds subtle upper-frequency tube saturation: **OFF** (clean EQ only), **1 – Presence** (warm, forward), **2 – Airy** (bright, open top-end sparkle), **3 – Pres + Airy** (both together). |
| **SAT AMT** | `0%` to `100%` | Scales the saturation blend amount (defaults to `100%`, matching the full calibrated saturation level; dial down for an even subtler touch). |
| **AGC ON / OFF** | On / Off | Automatically keeps your output loudness matched to your dry signal as you dial in EQ and saturation, with a live readout of the adjustment. |
| **OUT TRIM** | `-6.0` to `+6.0 dB` | Fine output volume control after auto-gain. |

## Building & Installing

Requires Rust and [`cargo-truce`](https://truce.audio/docs/guide/install):

```bash
# Install cargo-truce (one-time)
cargo install cargo-truce

# Run standalone without a DAW
cargo truce run

# Build release plugin bundles into target/bundles/
cargo truce build --clap --vst3 --vst2

# Build and install directly into your DAW plug-in folders
cargo truce install --clap --vst3 --vst2

# Optional: build/install LV2 bundle (requires `cargo install truce-format-lv2`)
cargo truce install --lv2
```

## Testing

```bash
cargo test --features rt-paranoid
cargo clippy --all-targets --features rt-paranoid -- -D warnings
```
