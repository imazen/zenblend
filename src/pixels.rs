//! Compositing into strided zenpixels views.

use core::fmt;

use how_far::{Stop, StopReason};
use whereat::{At, at};
use zenpixels::{AlphaMode, PixelFormat, PixelView, PixelViewMut};
use zenpixels_convert::{Accelerators, ConvertPolicy, RowPlan};

use crate::{BlendMode, blend_row};

const TILE_PIXELS: usize = 64;
const TILE_SAMPLES: usize = TILE_PIXELS * 4;
const BORROWED_SAMPLES: usize = 4096 * 4;

/// A compositing request could not use its views, format, or work budget.
#[derive(Debug)]
#[non_exhaustive]
pub enum BlendPixelsError {
    /// The two views differ in size or orientation.
    Geometry,
    /// A view's format differs from the plan, or the conversion is unavailable.
    Format,
    /// The image exceeds the plan's pixel limit.
    PixelLimit,
    /// Processing stopped after zero or more complete tiles.
    Stopped(StopReason),
}

impl fmt::Display for BlendPixelsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Geometry => f.write_str("blend views differ in size or orientation"),
            Self::Format => f.write_str("unsupported blend view format or conversion"),
            Self::PixelLimit => f.write_str("blend exceeds its pixel limit"),
            Self::Stopped(reason) => write!(f, "blend stopped ({reason})"),
        }
    }
}

impl core::error::Error for BlendPixelsError {}

impl how_far::AsStopReason for BlendPixelsError {
    fn as_stop_reason(&self) -> Option<StopReason> {
        match self {
            Self::Stopped(reason) => Some(*reason),
            _ => None,
        }
    }
}

/// A reusable plan for blending background pixels into a foreground view.
///
/// The foreground's format describes the result. The working format is
/// premultiplied linear RGBA f32 with the foreground's RGB primaries when
/// available, and sRGB primaries otherwise.
pub struct BlendPlan {
    foreground: PixelFormat,
    background: PixelFormat,
    foreground_native: bool,
    background_native: bool,
    to_foreground_tile: RowPlan,
    to_background_tile: RowPlan,
    from_foreground_tile: RowPlan,
    max_pixels: u64,
}

impl BlendPlan {
    /// Bytes in the two float tiles and the byte-layout scratch tile.
    pub const WORKING_BYTES: usize = TILE_SAMPLES * (2 * size_of::<f32>() + size_of::<u16>());

    /// Prepare the format conversions and set a per-call pixel limit.
    ///
    /// Conversion uses the linear working-space policy with round-to-nearest
    /// integer output, gamut clipping at bounded outputs, and no tone mapping
    /// or ICC profile substitution. Formats that need an unsupported profile
    /// conversion or that would lose alpha are rejected.
    pub fn new(
        foreground: &PixelFormat,
        background: &PixelFormat,
        max_pixels: u64,
    ) -> Result<Self, At<BlendPixelsError>> {
        let mut working = PixelFormat::RGBAF32_LINEAR
            .with_alpha(AlphaMode::Premultiplied)
            .map_err(|_| at!(BlendPixelsError::Format))?;
        if let Some(primaries) = foreground.primaries() {
            working = working
                .with_primaries(primaries)
                .map_err(|_| at!(BlendPixelsError::Format))?;
        }

        let policy = ConvertPolicy::working_linear()
            .with_accelerators(Accelerators::ROW_PIPELINE)
            .with_icc_substitution(false);
        let plan = |src, dst| {
            RowPlan::build(src, dst, &policy, None)
                .map_err(|error| at!(BlendPixelsError::Format).at_data(|| error))
        };
        Ok(Self {
            foreground: foreground.clone(),
            background: background.clone(),
            foreground_native: *foreground == working,
            background_native: *background == working,
            to_foreground_tile: plan(foreground, &working)?,
            to_background_tile: plan(background, &working)?,
            from_foreground_tile: plan(&working, foreground)?,
            max_pixels,
        })
    }

    /// Blend equal-sized views in storage order into the foreground view.
    ///
    /// Both views must carry the formats used to build this plan and have equal
    /// orientations. Row padding is preserved. Checks the stop source before
    /// each 64-pixel conversion tile or 4,096-pixel borrowed block. On error,
    /// successful earlier tiles or blocks are already written.
    pub fn blend_into(
        &self,
        mut foreground: PixelViewMut<'_>,
        background: PixelView<'_>,
        mode: BlendMode,
        stop: &dyn Stop,
    ) -> Result<(), At<BlendPixelsError>> {
        if foreground.size() != background.size()
            || foreground.orientation() != background.orientation()
        {
            return Err(at!(BlendPixelsError::Geometry));
        }
        if foreground.format() != &self.foreground || background.format() != &self.background {
            return Err(at!(BlendPixelsError::Format));
        }
        let (width, height) = foreground.size();
        if u64::from(width) * u64::from(height) > self.max_pixels {
            return Err(at!(BlendPixelsError::PixelLimit));
        }
        if width == 0 || height == 0 || mode == BlendMode::Src {
            return Ok(());
        }
        let byte_formats = match (
            SrgbLayout::from_format(&self.foreground),
            SrgbLayout::from_format(&self.background),
        ) {
            (Some(fg @ (SrgbLayout::Rgba | SrgbLayout::Bgra | SrgbLayout::Rgba16)), Some(bg)) => {
                Some((fg, bg))
            }
            _ => None,
        };
        for y in 0..height {
            let fg_bytes = foreground.row_mut(y);
            let bg_bytes = background.row(y);
            if self.foreground_native
                && self.background_native
                && let Ok(fg) = bytemuck::try_cast_slice_mut::<u8, f32>(fg_bytes)
                && let Ok(bg) = bytemuck::try_cast_slice::<u8, f32>(bg_bytes)
            {
                for (fg, bg) in fg
                    .chunks_mut(BORROWED_SAMPLES)
                    .zip(bg.chunks(BORROWED_SAMPLES))
                {
                    check(stop)?;
                    composite(fg, bg, mode);
                }
            } else {
                self.convert_and_blend(fg_bytes, bg_bytes, byte_formats, mode, stop)?;
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn convert_and_blend(
        &self,
        fg_row: &mut [u8],
        bg_row: &[u8],
        byte_formats: Option<(SrgbLayout, SrgbLayout)>,
        mode: BlendMode,
        stop: &dyn Stop,
    ) -> Result<(), At<BlendPixelsError>> {
        let fg_bpp = self.foreground.layout().bytes_per_pixel();
        let bg_bpp = self.background.layout().bytes_per_pixel();
        let mut fg_tile = [0.0f32; TILE_SAMPLES];
        let mut bg_tile = [0.0f32; TILE_SAMPLES];
        let mut layout_scratch = [0u16; TILE_SAMPLES];
        let fg_tiles = fg_row.chunks_mut(TILE_PIXELS * fg_bpp);
        let bg_tiles = bg_row.chunks(TILE_PIXELS * bg_bpp);
        for (fg_bytes, bg_bytes) in fg_tiles.zip(bg_tiles) {
            check(stop)?;
            let pixels = fg_bytes.len() / fg_bpp;
            let fg = &mut fg_tile[..pixels * 4];
            let bg = &mut bg_tile[..pixels * 4];
            if let Some((fg_format, bg_format)) = byte_formats {
                let scratch = &mut layout_scratch[..pixels * 4];
                fg_format.decode(fg_bytes, fg, scratch)?;
                bg_format.decode(bg_bytes, bg, scratch)?;
                composite(fg, bg, mode);
                fg_format.encode(fg, fg_bytes, scratch)?;
            } else {
                convert(
                    &self.to_foreground_tile,
                    fg_bytes,
                    bytemuck::cast_slice_mut(fg),
                    pixels,
                )?;
                convert(
                    &self.to_background_tile,
                    bg_bytes,
                    bytemuck::cast_slice_mut(bg),
                    pixels,
                )?;
                composite(fg, bg, mode);
                convert(
                    &self.from_foreground_tile,
                    bytemuck::cast_slice(fg),
                    fg_bytes,
                    pixels,
                )?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum SrgbLayout {
    Rgba,
    Bgra,
    Rgb,
    Rgba16,
}

impl SrgbLayout {
    fn from_format(format: &PixelFormat) -> Option<Self> {
        match format {
            layout if layout == &PixelFormat::RGBA8_SRGB => Some(Self::Rgba),
            layout if layout == &PixelFormat::BGRA8_SRGB => Some(Self::Bgra),
            layout if layout == &PixelFormat::RGB8_SRGB => Some(Self::Rgb),
            layout if layout == &PixelFormat::RGBA16_SRGB => Some(Self::Rgba16),
            _ => None,
        }
    }

    fn decode(
        self,
        input: &[u8],
        output: &mut [f32],
        scratch: &mut [u16],
    ) -> Result<(), At<BlendPixelsError>> {
        if matches!(self, Self::Rgba16) {
            bytemuck::cast_slice_mut(scratch).copy_from_slice(input);
            linear_srgb::default::srgb_u16_to_linear_rgba_slice(scratch, output);
            for [r, g, b, alpha] in output.as_chunks_mut::<4>().0 {
                *r *= *alpha;
                *g *= *alpha;
                *b *= *alpha;
            }
            return Ok(());
        }
        let scratch = &mut bytemuck::cast_slice_mut(scratch)[..output.len()];
        let rgba = match self {
            Self::Rgba => input,
            Self::Bgra => {
                garb::bytes::rgba_to_bgra(input, scratch)
                    .map_err(|error| at!(BlendPixelsError::Format).at_data(|| error))?;
                scratch
            }
            Self::Rgba16 => unreachable!("handled by the 16-bit path"),
            Self::Rgb => {
                garb::bytes::rgb_to_rgba(input, scratch)
                    .map_err(|error| at!(BlendPixelsError::Format).at_data(|| error))?;
                scratch
            }
        };
        linear_srgb::default::srgb_u8_to_linear_premultiply_rgba_slice(rgba, output);
        Ok(())
    }

    fn encode(
        self,
        input: &[f32],
        output: &mut [u8],
        scratch: &mut [u16],
    ) -> Result<(), At<BlendPixelsError>> {
        use linear_srgb::default::unpremultiply_linear_to_srgb_u8_rgba_slice;
        match self {
            Self::Rgba => {
                unpremultiply_linear_to_srgb_u8_rgba_slice(input, output);
                Ok(())
            }
            Self::Bgra => {
                let scratch = &mut bytemuck::cast_slice_mut(scratch)[..input.len()];
                unpremultiply_linear_to_srgb_u8_rgba_slice(input, scratch);
                garb::bytes::rgba_to_bgra(scratch, output)
                    .map_err(|error| at!(BlendPixelsError::Format).at_data(|| error))
            }
            Self::Rgba16 => {
                use linear_srgb::default::linear_to_srgb_u16;

                for (src, dst) in input
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(scratch.as_chunks_mut::<4>().0)
                {
                    let alpha = src[3];
                    let inv = if alpha > 0.0 { 1.0 / alpha } else { 0.0 };
                    for (dst, &src) in dst[..3].iter_mut().zip(&src[..3]) {
                        *dst = linear_to_srgb_u16(src * inv);
                    }
                    dst[3] = (f64::from(alpha).clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                }
                output.copy_from_slice(bytemuck::cast_slice(scratch));
                Ok(())
            }
            Self::Rgb => Err(at!(BlendPixelsError::Format)),
        }
    }
}

#[inline]
fn check(stop: &dyn Stop) -> Result<(), At<BlendPixelsError>> {
    stop.check()
        .map_err(|why| at!(BlendPixelsError::Stopped(why)))
}

fn convert(
    plan: &RowPlan,
    src: &[u8],
    dst: &mut [u8],
    pixels: usize,
) -> Result<(), At<BlendPixelsError>> {
    plan.convert_row(src, dst, pixels as u32)
        .map_err(|error| at!(BlendPixelsError::Format).at_data(|| error))
}

#[inline]
fn composite(fg: &mut [f32], bg: &[f32], mode: BlendMode) {
    if mode == BlendMode::SrcOver {
        crate::simd::blend_src_over_exact(fg, bg);
    } else {
        blend_row(fg, bg, mode);
    }
}
