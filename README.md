# <img src="https://raw.githubusercontent.com/imazen/zenblend/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenblend

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenblend/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenblend/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/zenblend?style=flat-square)](https://crates.io/crates/zenblend)
[![lib.rs](https://img.shields.io/badge/lib.rs-zenblend-1d4ed8?style=flat-square)](https://lib.rs/crates/zenblend)
[![docs.rs](https://img.shields.io/docsrs/zenblend/latest?style=flat-square)](https://docs.rs/zenblend/latest/zenblend/)
[![deps.rs](https://deps.rs/crate/zenblend/latest/status.svg?style=flat-square)](https://deps.rs/crate/zenblend)
[![MSRV](https://img.shields.io/badge/MSRV-1.93-52525b?style=flat-square)](https://github.com/imazen/zenblend/blob/main/Cargo.toml)
[![crates.io downloads](https://img.shields.io/crates/d/zenblend?style=flat-square)](https://crates.io/crates/zenblend)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenblend-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenblend-light.svg">
    <img alt="Imazen-Supported zenblend spec plate" src="https://www.imazen.io/badges/zenblend.svg">
  </picture>
</a>

Pure safe-Rust compositing for strided [zenpixels](https://crates.io/crates/zenpixels) views and linear RGBA rows. Blend an overlay onto an image or finish a strip from a resizer directly into the output buffer. All 32 modes work in linear light.

## Quick start

```toml
[dependencies]
zenblend = "0.2"
```

```rust
use zenblend::{BlendMode, BlendPlan, PixelBuf, PixelFormat, PixelView};

let format = PixelFormat::RGBA8_SRGB;
let red = [255, 0, 0, 128];
let blue = [0, 0, 255, 255];
let foreground = PixelView::from_bytes(&red, 1, 1, &format)?;
let background = PixelView::from_bytes(&blue, 1, 1, &format)?;
let mut output = PixelBuf::new(1, 1, format.clone())?;

let plan = BlendPlan::new(&format, &format, 1_000_000)?;
plan.blend_to(foreground, background, output.as_view_mut(), BlendMode::SrcOver, None)?;
assert_eq!(output.as_view().row(0), &[188, 0, 187, 255]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Reuse a plan across strips

The first input is the top layer. Use `blend_into` to overwrite it, or `blend_to` to preserve both inputs and choose a separate output format. Set `.with_opacity(0.6)?` once to scale foreground color and alpha together.

| Format | Use |
| --- | --- |
| Straight sRGB RGBA8, BGRA8, RGBA16 | Either input or output |
| Linear RGBAF32 with sRGB primaries and premultiplied alpha | Either input or output, including HDR values |
| sRGB RGB8 | Opaque background |

Pass matching dimensions and orientations. Clip by taking views before the call. Other descriptors return `BlendError::Format`. Convert other color spaces separately. The plan preserves padding and works in storage order.

The third constructor argument limits pixels per call. A plan uses at most 2,560 bytes of tile storage and allocates no image buffers. Aligned premultiplied f32 views blend in place without conversion. A separate output can encode a linear row as sRGB in the same pass.

Pass `Some(&pulse)` for progress in pixels and cancellation checks at most 4,096 pixels apart. On cancellation, `At<BlendError>` carries the stop reason and a prefix may already be written. Use the original foreground when retrying an in-place operation.

## Blend modes

**Porter-Duff (12):** Clear, Src, Dst, SrcOver, DstOver, SrcIn, DstIn, SrcOut,
DstOut, SrcAtop, DstAtop, Xor

**Artistic (20):** Multiply, Screen, Overlay, Darken, Lighten, HardLight, SoftLight,
ColorDodge, ColorBurn, Difference, Exclusion, LinearBurn, LinearDodge, VividLight,
LinearLight, PinLight, HardMix, Divide, Subtract, Plus

## Low-level rows

Use the slice functions for interleaved premultiplied linear RGBA f32. Each slice has four samples per pixel. The foreground is overwritten. The legacy x86 source-over row kernel may fuse the multiply and add. The view API uses separate rounding for consistent integer output.

```rust
use zenblend::{BlendMode, blend_row, blend_row_solid, blend_row_solid_opaque};

// fg = TOP layer (Src), bg = BOTTOM layer (Dst).
// Both are premultiplied linear f32, 4ch RGBA, equal length, divisible by 4.
// fg is modified in place to contain the blended result (bg is read-only).
let mut fg = vec![0.5, 0.0, 0.0, 0.5,  0.0, 0.3, 0.0, 1.0];
let bg =     vec![0.0, 0.3, 0.0, 1.0,  0.0, 0.0, 0.5, 0.5];
blend_row(&mut fg, &bg, BlendMode::SrcOver); // fg over bg

// Blend against a solid color -- no row buffer needed for background.
let mut row = vec![0.5, 0.0, 0.0, 0.5,  0.0, 0.3, 0.0, 1.0];
blend_row_solid(&mut row, &[0.2, 0.0, 0.0, 0.5], BlendMode::Multiply);

// Optimized path when the background is opaque (alpha = 1.0).
let mut row2 = vec![0.5, 0.0, 0.0, 0.5,  0.0, 0.3, 0.0, 1.0];
blend_row_solid_opaque(&mut row2, &[0.2, 0.1, 0.05, 1.0], BlendMode::SrcOver);
```

### Masking

```rust
use zenblend::mask::{RoundedRectMask, MaskSource};
use zenblend::{mask_row, mask_row_constant, mask_row_rgb, apply_mask_spans};

let mut pixels = vec![0.5, 0.0, 0.0, 0.5,  0.0, 0.3, 0.0, 1.0];

// Per-pixel mask: one f32 per pixel, broadcast to all 4 channels.
let mask_values = vec![0.8, 1.0];
mask_row(&mut pixels, &mask_values);

// Uniform opacity -- no mask buffer needed.
mask_row_constant(&mut pixels, 0.7);

// RGB-only mask: multiplies R, G, B but leaves alpha untouched.
// Use case: gain map application, vignette without opacity change.
let rgb_mask = vec![0.9, 1.0];
mask_row_rgb(&mut pixels, &rgb_mask);

// Span-optimized masking -- skips fully opaque/transparent regions.
let width = 64;
let height = 64;
let mask = RoundedRectMask::new(width, height, [10.0, 10.0, 10.0, 10.0]);
let mut row = vec![0.5f32; (width as usize) * 4];
let mut mask_buf = vec![0.0f32; width as usize];
apply_mask_spans(&mut row, &mut mask_buf, &mask, 0);
```

Use `RoundedRectMask`, `LinearGradientMask` or `RadialGradientMask`, or implement `MaskSource`. Invalid span lists fall back to filling the whole mask row. Custom sources must stay within the supplied buffer.

### Interpolation

```rust
use zenblend::lerp_row;

// Per-pixel blend factor t in [0, 1]. One f32 per pixel.
// t=0 -> a, t=1 -> b.
let a   = vec![1.0, 0.0, 0.0, 1.0,  0.0, 0.0, 0.0, 0.0];
let b   = vec![0.0, 0.0, 1.0, 1.0,  0.0, 1.0, 0.0, 1.0];
let t   = vec![0.5, 0.5];
let mut out = vec![0.0f32; 8];
lerp_row(&a, &b, &t, &mut out);
```

## Features

- `std` is enabled by default. Disable default features for `no_std` with `alloc`.
- Runtime dispatch selects AVX2, NEON, WASM SIMD128 or scalar kernels. Enable `avx512` for the additional AVX-512 source-over path on supported CPUs.

<!-- crates.io:skip-start -->
Run `cargo bench --bench pixels --features __dev` to compare conversion and compositing with the row kernels.
<!-- crates.io:skip-end -->

## License & Support
Dual-licensed: [AGPL-3.0](https://github.com/imazen/zenblend/blob/main/LICENSE-AGPL3) or [commercial](https://github.com/imazen/zenblend/blob/main/LICENSE-COMMERCIAL).

I've maintained and developed open-source image server software -- and the 40+
library ecosystem it depends on -- full-time since 2011. Fifteen years of
continual maintenance, backwards compatibility, support, and the (very rare)
security patch. That kind of stability requires sustainable funding, and
dual-licensing is how I make it work without venture capital or rug-pulls.
Support sustainable and secure software; swap patch tuesday for patch leap-year.

[Our open-source products](https://www.imazen.io/open-source)

**Your options:**

- **Startup license** -- $1 if your company has under $1M revenue and fewer
  than 5 employees. [Get a key](https://www.imazen.io/pricing)
- **Commercial subscription** -- Governed by the Imazen Site-wide Subscription
  License v1.1 or later. Apache 2.0-like terms, no source-sharing requirement.
  Sliding scale by company size.
  [Pricing & 60-day free trial](https://www.imazen.io/pricing)
- **AGPL v3** -- Free and open. Share your source if you distribute.

See [LICENSE-COMMERCIAL](https://github.com/imazen/zenblend/blob/main/LICENSE-COMMERCIAL) for details.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · **zenblend** · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
