//! Compositing into strided zenpixels views.

use core::fmt;

use how_far::{ProgressExt, Pulse, StopReason, Total};
use whereat::{At, at};
use zenpixels::{AlphaMode, PixelFormat, PixelView, PixelViewMut};

use crate::{BlendMode, blend_row};

const TILE_PIXELS: usize = 64;
const TILE_SAMPLES: usize = TILE_PIXELS * 4;
const BORROWED_SAMPLES: usize = 4096 * 4;

/// A compositing request could not use its views, format, or work budget.
#[derive(Debug)]
#[non_exhaustive]
pub enum BlendError {
    /// Foreground opacity was outside 0..=1.
    Opacity,
    /// The two views differ in size or orientation.
    Geometry,
    /// A view's format differs from the plan, or the conversion is unavailable.
    Format,
    /// The image exceeds the plan's pixel limit.
    PixelLimit,
    /// Processing stopped after zero or more complete tiles.
    Stopped(StopReason),
}

impl fmt::Display for BlendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Opacity => f.write_str("invalid foreground opacity"),
            Self::Geometry => f.write_str("blend views differ in size or orientation"),
            Self::Format => f.write_str("unsupported blend view format or conversion"),
            Self::PixelLimit => f.write_str("blend exceeds its pixel limit"),
            Self::Stopped(reason) => write!(f, "blend stopped ({reason})"),
        }
    }
}

impl core::error::Error for BlendError {}

impl how_far::AsStopReason for BlendError {
    fn as_stop_reason(&self) -> Option<StopReason> {
        match self {
            Self::Stopped(reason) => Some(*reason),
            _ => None,
        }
    }
}

/// Prepared conversion and compositing for a pair of equally sized strips.
///
/// Supports straight sRGB RGBA8, BGRA8 and RGBA16, plus premultiplied
/// linear RGBA f32 with sRGB primaries. RGB8 sRGB is also a valid background.
/// Blend arithmetic uses premultiplied linear light. Integer outputs saturate.
/// No heap or frame scratch is needed. Reuse the plan for successive strips.
pub struct BlendPlan {
    foreground: Layout,
    background: Layout,
    max_pixels: u64,
    opacity: f32,
}

impl BlendPlan {
    /// Maximum tile storage in bytes, independent of image dimensions.
    pub const WORKING_BYTES: usize = TILE_SAMPLES * (2 * size_of::<f32>() + size_of::<u16>());

    /// Validate the formats and bound the number of pixels per call.
    pub fn new(
        foreground: &PixelFormat,
        background: &PixelFormat,
        max_pixels: u64,
    ) -> Result<Self, At<BlendError>> {
        Ok(Self {
            foreground: Layout::output(foreground)?,
            background: Layout::from_format(background).ok_or(at!(BlendError::Format))?,
            max_pixels,
            opacity: 1.0,
        })
    }

    /// Scale both color and alpha before blending. Accepts finite values in 0..=1.
    pub fn with_opacity(mut self, opacity: f32) -> Result<Self, At<BlendError>> {
        if !(0.0..=1.0).contains(&opacity) {
            return Err(at!(BlendError::Opacity));
        }
        self.opacity = opacity;
        Ok(self)
    }

    /// Composite in place, overwriting the foreground. Padding is untouched.
    /// Progress counts pixels. Cancellation may leave a completed prefix in
    /// storage order. Pass a fresh pulse for each call, or None to skip reporting.
    pub fn blend_into(
        &self,
        foreground: PixelViewMut<'_>,
        background: PixelView<'_>,
        mode: BlendMode,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<BlendError>> {
        self.run(None, background, foreground, mode, pulse)
    }

    /// Composite borrowed inputs directly into a separate output strip.
    /// The output may use any supported foreground format. This lets a
    /// premultiplied resize row finish directly into an encoded destination.
    /// Geometry, progress and cancellation follow [Self::blend_into].
    pub fn blend_to(
        &self,
        foreground: PixelView<'_>,
        background: PixelView<'_>,
        output: PixelViewMut<'_>,
        mode: BlendMode,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<BlendError>> {
        self.run(Some(foreground), background, output, mode, pulse)
    }

    fn run(
        &self,
        source: Option<PixelView<'_>>,
        background: PixelView<'_>,
        mut output: PixelViewMut<'_>,
        mode: BlendMode,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<BlendError>> {
        let (width, height) = output.size();
        for view in source.iter().chain(core::iter::once(&background)) {
            if view.size() != output.size() || view.orientation() != output.orientation() {
                return Err(at!(BlendError::Geometry));
            }
        }
        let fg_format = source
            .as_ref()
            .map_or_else(|| output.format(), |s| s.format());
        if Layout::from_format(fg_format) != Some(self.foreground)
            || Layout::from_format(background.format()) != Some(self.background)
        {
            return Err(at!(BlendError::Format));
        }
        let out = Layout::output(output.format())?;
        let total = u64::from(width) * u64::from(height);
        if total > self.max_pixels {
            return Err(at!(BlendError::PixelLimit));
        }
        let mut work = Progress::new(pulse, total)?;
        if total == 0 {
            return Ok(());
        }
        for y in 0..height {
            let dst = output.row_mut(y);
            let bg = background.row(y);
            if source.is_none()
                && out == Layout::Linear
                && self.background == Layout::Linear
                && let Ok(fg) = bytemuck::try_cast_slice_mut::<u8, f32>(dst)
                && let Ok(bg) = bytemuck::try_cast_slice::<u8, f32>(bg)
            {
                for (f, b) in fg
                    .chunks_mut(BORROWED_SAMPLES)
                    .zip(bg.chunks(BORROWED_SAMPLES))
                {
                    work.before((f.len() / 4) as u64)?;
                    self.composite(f, b, mode);
                }
                continue;
            }
            let mut scratch = [0u16; TILE_SAMPLES];
            let mut fg_tile = [0.0; TILE_SAMPLES];
            let mut bg_tile = [0.0; TILE_SAMPLES];
            let src = source.as_ref().map(|s| s.row(y));
            for (i, bytes) in dst.chunks_mut(TILE_PIXELS * out.bpp()).enumerate() {
                let n = bytes.len() / out.bpp();
                work.before(n as u64)?;
                let start = i * TILE_PIXELS;
                let range = |layout: Layout| start * layout.bpp()..(start + n) * layout.bpp();
                if mode == BlendMode::Src && self.opacity == 1.0 && self.foreground == out {
                    if let Some(src) = src {
                        bytes.copy_from_slice(&src[range(out)]);
                    }
                    continue;
                }
                let (f, b, tmp) = (
                    &mut fg_tile[..4 * n],
                    &mut bg_tile[..4 * n],
                    &mut scratch[..4 * n],
                );
                self.foreground.decode(
                    src.map_or(bytes, |s| &s[range(self.foreground)]),
                    f,
                    tmp,
                )?;
                self.background
                    .decode(&bg[range(self.background)], b, tmp)?;
                self.composite(f, b, mode);
                out.encode(f, bytes, tmp)?;
            }
        }
        work.finish()
    }

    fn composite(&self, fg: &mut [f32], bg: &[f32], mode: BlendMode) {
        if self.opacity != 1.0 {
            crate::mask_row_constant(fg, self.opacity);
        }
        if mode == BlendMode::SrcOver {
            crate::simd::blend_src_over_exact(fg, bg);
        } else {
            blend_row(fg, bg, mode);
        }
    }
}

// Charge the preceding tile only after its write has succeeded.
struct Progress<'a> {
    pulse: Option<&'a dyn Pulse>,
    pending: u64,
    since_check: u64,
    tile: u64,
}

impl<'a> Progress<'a> {
    fn new(pulse: Option<&'a dyn Pulse>, total: u64) -> Result<Self, At<BlendError>> {
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(BlendError::Stopped(r)))?;
            if p.may_report() {
                let _ = p.set_total(Total::Exact(total));
            }
        }
        Ok(Self {
            pulse: pulse.and_then(|p| p.live()),
            pending: 0,
            since_check: 0,
            tile: 0,
        })
    }

    #[inline]
    fn before(&mut self, n: u64) -> Result<(), At<BlendError>> {
        if let Some(p) = self.pulse {
            self.pending += self.tile;
            self.since_check += self.tile;
            self.tile = n;
            if self.since_check + n > 4096 {
                if self.pending >= 65536 && p.may_report() {
                    p.advance(core::mem::take(&mut self.pending));
                }
                self.since_check = 0;
                p.check().map_err(|r| at!(BlendError::Stopped(r)))?;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<(), At<BlendError>> {
        if let Some(p) = self.pulse {
            if p.may_report() {
                p.advance(self.pending + self.tile);
            }
            p.check().map_err(|r| at!(BlendError::Stopped(r)))?;
        }
        Ok(())
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Linear,
    Rgba,
    Bgra,
    Rgb,
    Rgba16,
}

impl Layout {
    fn bpp(self) -> usize {
        match self {
            Self::Linear => 16,
            Self::Rgba16 => 8,
            Self::Rgb => 3,
            _ => 4,
        }
    }
    fn output(f: &PixelFormat) -> Result<Self, At<BlendError>> {
        Self::from_format(f)
            .filter(|l| *l != Self::Rgb)
            .ok_or(at!(BlendError::Format))
    }
    fn from_format(format: &PixelFormat) -> Option<Self> {
        match format {
            f if Some(f)
                == PixelFormat::RGBAF32_LINEAR
                    .with_alpha(AlphaMode::Premultiplied)
                    .ok()
                    .as_ref() =>
            {
                Some(Self::Linear)
            }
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
    ) -> Result<(), At<BlendError>> {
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
            Self::Linear => {
                bytemuck::cast_slice_mut(output).copy_from_slice(input);
                return Ok(());
            }
            Self::Rgba => input,
            Self::Bgra => {
                garb::bytes::rgba_to_bgra(input, scratch)
                    .map_err(|error| at!(BlendError::Format).at_data(|| error))?;
                scratch
            }
            Self::Rgba16 => unreachable!("handled by the 16-bit path"),
            Self::Rgb => {
                garb::bytes::rgb_to_rgba(input, scratch)
                    .map_err(|error| at!(BlendError::Format).at_data(|| error))?;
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
    ) -> Result<(), At<BlendError>> {
        use linear_srgb::default::unpremultiply_linear_to_srgb_u8_rgba_slice;
        match self {
            Self::Linear => {
                output.copy_from_slice(bytemuck::cast_slice(input));
                Ok(())
            }
            Self::Rgba => {
                unpremultiply_linear_to_srgb_u8_rgba_slice(input, output);
                Ok(())
            }
            Self::Bgra => {
                let scratch = &mut bytemuck::cast_slice_mut(scratch)[..input.len()];
                unpremultiply_linear_to_srgb_u8_rgba_slice(input, scratch);
                garb::bytes::rgba_to_bgra(scratch, output)
                    .map_err(|error| at!(BlendError::Format).at_data(|| error))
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
            Self::Rgb => Err(at!(BlendError::Format)),
        }
    }
}
