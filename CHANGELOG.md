# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenblend/latest?style=flat-square)](https://github.com/imazen/zenblend/releases)

## [Unreleased]

### QUEUED BREAKING CHANGES

None.

## [0.2.0] - 2026-12-22

### Added

- Use `BlendPlan` to blend zenpixels 0.6 views in place or finish two borrowed strips into a separate output. Conversion, opacity and compositing share bounded tile storage.
- Pass an optional `how_far::Pulse` for cancellation and pixel progress. Invalid descriptors, pixel limits and stops return `At<BlendError>`.
- The optional `avx512` feature adds native V4 source-over for pixel views. Byte and word sRGB formats use the same quantization across SIMD tiers.

### Changed

- Rename the internal benchmark feature from `_dev` to `__dev`.
- Adopt `attune` dispatch. The last complete RGBA pixel on x86 uses a 128-bit kernel.
- Vectorize eight Porter-Duff modes and additional artistic modes. Use premultiplied formulas to reduce or eliminate divisions in the hot loop.
- Refresh the API snapshots and require archmage and magetypes 0.9.33.

### Fixed

- Restore bare-metal builds with `--no-default-features`. This removes the downstream standard-library requirement reported in zenresize.
- Initialize the opaque and transparent pixels absorbed when mask spans widen to SIMD boundaries.
- Clamp both ends of `BlendMode::Plus` and validate mask spans before blending.

## [0.1.3] - 2026-04-17

### Added
- SIMD tier consistency tests verifying portable/SSE2/AVX2 produce identical results (cb92f72)

### Changed
- Migrated `Cargo.toml` from `exclude` to `include` whitelist for cleaner packages (8fb609d)
- Fixed nightly clippy `collapsible_match` warnings in `mask.rs`

## [0.1.2] - 2026-04-01

### Changed
- Version bump for release (9e0dcf8)

## [0.1.1] - 2026-04-01

### Changed
- Migrated SIMD from `wide` to `magetypes` (fa722bc)
- Updated archmage and magetypes to 0.9.16 (7af4b5a)
- Added i686-unknown-linux-gnu CI target via cross (9469a18)

### Fixed
- Stripped path overrides so crates resolve from registry (ed740d0, 3653a2b)
- Fixed broken intra-doc link (eda6313)

## [0.1.0] - 2026-03-29

### Added
- Porter-Duff and artistic blend modes on premultiplied linear f32 RGBA rows (1785bd4)
- 9 separable blend modes: Multiply, Screen, Overlay, Darken, Lighten, ColorDodge, ColorBurn, HardLight, SoftLight (a010c82)
- Mask system with per-pixel alpha modulation and rounded rect mask (32122a0)
- LinearGradientMask and RadialGradientMask (624abd9)
- MaskSpans for span-based mask application with alignment (b8af8d3, e865ef4)
- `mask_row_rgb` and `lerp_row` with full SIMD (206957c)
- SIMD acceleration via archmage: SSE2 + AVX2 tiers with portable fallback (fa722bc)
