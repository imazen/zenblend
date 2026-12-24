use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use core::sync::atomic::{AtomicUsize, Ordering};
use how_far::{Stop, StopOnly, StopReason};
use zenblend::{BlendError, BlendMode, BlendPlan};
use zenpixels::{AlphaMode, PixelFormat, PixelView, PixelViewMut};

#[test]
fn strided_views_preserve_padding_and_blend_srgb_in_linear_light() {
    let width = 67;
    let height = 2;
    let fg_stride = 4 * width + 5;
    let bg_stride = 3 * width + 7;
    let mut fg = vec![0xb5; fg_stride * height];
    let mut bg = vec![0xa9; bg_stride * height];
    for y in 0..height {
        fg[y * fg_stride..y * fg_stride + 4 * width]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|v| *v = [255, 0, 0, 128]);
        bg[y * bg_stride..y * bg_stride + 3 * width]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .for_each(|v| *v = [0, 0, 255]);
    }
    let fg_format = PixelFormat::RGBA8_SRGB;
    let bg_format = PixelFormat::RGB8_SRGB;
    let plan = BlendPlan::new(&fg_format, &bg_format, 134).unwrap();
    plan.blend_into(
        PixelViewMut::new(&mut fg, width as u32, height as u32, fg_stride, &fg_format).unwrap(),
        PixelView::new(&bg, width as u32, height as u32, bg_stride, &bg_format).unwrap(),
        BlendMode::SrcOver,
        None,
    )
    .unwrap();
    for row in fg.chunks_exact(fg_stride) {
        for pixel in row[..4 * width].as_chunks::<4>().0 {
            assert_eq!(*pixel, [188, 0, 187, 255]);
        }
        assert_eq!(row[4 * width..], [0xb5; 5]);
    }
}

#[test]
fn alpha_blend_matches_between_available_tiers() {
    let modes = [
        BlendMode::Clear,
        BlendMode::Src,
        BlendMode::Dst,
        BlendMode::SrcOver,
        BlendMode::DstOver,
        BlendMode::SrcIn,
        BlendMode::DstIn,
        BlendMode::SrcOut,
        BlendMode::DstOut,
        BlendMode::SrcAtop,
        BlendMode::DstAtop,
        BlendMode::Xor,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::HardLight,
        BlendMode::SoftLight,
        BlendMode::ColorDodge,
        BlendMode::ColorBurn,
        BlendMode::Difference,
        BlendMode::Exclusion,
        BlendMode::LinearBurn,
        BlendMode::LinearDodge,
        BlendMode::VividLight,
        BlendMode::LinearLight,
        BlendMode::PinLight,
        BlendMode::HardMix,
        BlendMode::Divide,
        BlendMode::Subtract,
        BlendMode::Plus,
    ];
    for format in [
        PixelFormat::RGBA8_SRGB,
        PixelFormat::BGRA8_SRGB,
        PixelFormat::RGBA16_SRGB,
    ] {
        check_tiers(format, &modes);
    }
}

fn check_tiers(format: PixelFormat, modes: &[BlendMode]) {
    let width = 4099;
    let plan = BlendPlan::new(&format, &format, u64::from(width)).unwrap();
    let mut state = 0x5b39_7924u32;
    let mut make_pixels = || {
        (0..format.layout().bytes_per_pixel() * width as usize)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect::<Vec<_>>()
    };
    let foreground = make_pixels();
    let background = make_pixels();
    let background = PixelView::from_bytes(&background, width, 1, &format).unwrap();
    let mut reference = Vec::new();
    let mut first = true;
    let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
        for (i, &mode) in modes.iter().enumerate() {
            let mut fg = foreground.clone();
            plan.blend_into(
                PixelViewMut::from_bytes(&mut fg, width, 1, &format).unwrap(),
                background.clone(),
                mode,
                None,
            )
            .unwrap();
            if first {
                reference.push(fg);
            } else {
                if let Some(byte) = fg.iter().zip(&reference[i]).position(|(a, b)| a != b) {
                    panic!(
                        "{format:?}: {mode:?}, byte {byte}: expected {}, got {}",
                        reference[i][byte], fg[byte]
                    );
                }
            }
        }
        first = false;
    });
    let witness = reference
        .iter()
        .flatten()
        .fold(0xcbf2_9ce4_8422_2325u64, |state, &byte| {
            (state ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        });
    eprintln!("{report}; {:?} witness {witness:016x}", format.layout());
}

struct StopAfterOneTile(AtomicUsize);

impl Stop for StopAfterOneTile {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.fetch_add(1, Ordering::Relaxed) == 0 {
            Ok(())
        } else {
            Err(StopReason::Cancelled)
        }
    }
}

#[test]
fn resource_limit_and_cancellation_leave_unprocessed_pixels_intact() {
    let format = PixelFormat::RGBAF32_LINEAR
        .with_alpha(AlphaMode::Premultiplied)
        .unwrap();
    let width = 4097;
    let mut fg = [[0.25f32, 0.0, 0.0, 0.5]; 4097];
    let bg = [[0.0f32, 0.0, 1.0, 1.0]; 4097];
    let background = PixelView::from_typed(&bg, width, 1, &format).unwrap();
    let limited = BlendPlan::new(&format, &format, 4096).unwrap();
    let output = PixelViewMut::from_typed(&mut fg, width, 1, &format).unwrap();
    let error = limited
        .blend_into(output, background.clone(), BlendMode::SrcOver, None)
        .unwrap_err();
    assert!(matches!(error.error(), BlendError::PixelLimit));
    assert!(fg.iter().all(|p| *p == [0.25, 0.0, 0.0, 0.5]));

    let plan = BlendPlan::new(&format, &format, 4097).unwrap();
    let output = PixelViewMut::from_typed(&mut fg, width, 1, &format).unwrap();
    let error = plan
        .blend_into(
            output,
            background,
            BlendMode::SrcOver,
            Some(&StopOnly::new(StopAfterOneTile(AtomicUsize::new(0)))),
        )
        .unwrap_err();
    assert!(matches!(
        error.error(),
        BlendError::Stopped(StopReason::Cancelled)
    ));
    assert!(fg[..4096].iter().all(|p| *p == [0.25, 0.0, 0.5, 1.0]));
    assert_eq!(fg[4096], [0.25, 0.0, 0.0, 0.5]);
}

#[test]
fn fused_finish_scales_premultiplied_color_and_keeps_inputs() {
    let linear = PixelFormat::RGBAF32_LINEAR
        .with_alpha(AlphaMode::Premultiplied)
        .unwrap();
    let srgb = PixelFormat::RGBA8_SRGB;
    let fg = [[1.0f32, 0.0, 0.0, 1.0]; 65];
    let bg = [[0, 0, 255, 255u8]; 65];
    let mut dst = [[0u8; 4]; 65];
    BlendPlan::new(&linear, &srgb, 65)
        .unwrap()
        .with_opacity(0.5)
        .unwrap()
        .blend_to(
            PixelView::from_typed(&fg, 65, 1, &linear).unwrap(),
            PixelView::from_typed(&bg, 65, 1, &srgb).unwrap(),
            PixelViewMut::from_typed(&mut dst, 65, 1, &srgb).unwrap(),
            BlendMode::SrcOver,
            None,
        )
        .unwrap();
    assert_eq!(dst, [[188u8, 0, 188, 255]; 65]);
}

#[test]
fn rejects_mismatches_before_writes_and_copies_transparent_rgb() {
    let format = PixelFormat::RGBA8_SRGB;
    let plan = || BlendPlan::new(&format, &format, 2).unwrap();
    assert!(matches!(
        plan().with_opacity(f32::NAN).err().unwrap().error(),
        BlendError::Opacity
    ));
    assert!(BlendPlan::new(&PixelFormat::RGBAF32_LINEAR, &format, 2).is_err());
    let src = [5, 7, 11, 0, 1, 2, 3, 4];
    let mut dst = [19; 8];
    let view = || PixelView::from_bytes(&src, 2, 1, &format).unwrap();
    for (width, fmt) in [(1, &format), (2, &PixelFormat::BGRA8_SRGB)] {
        let bg = PixelView::from_bytes(&src, width, 1, fmt).unwrap();
        let out = PixelViewMut::from_bytes(&mut dst, 2, 1, &format).unwrap();
        let err = plan()
            .blend_to(view(), bg, out, BlendMode::Src, None)
            .unwrap_err();
        assert!(matches!(
            err.error(),
            BlendError::Geometry | BlendError::Format
        ));
        assert_eq!(dst, [19; 8]);
    }
    let out = PixelViewMut::from_bytes(&mut dst, 2, 1, &format).unwrap();
    plan()
        .blend_to(view(), view(), out, BlendMode::Src, None)
        .unwrap();
    assert_eq!(dst, src);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn progress_counts_pixels_and_bounds_stop_gaps() {
    use how_far::{Outcome, Total, Unstoppable};
    use how_far_along::{Phase, PulseTree};
    use how_far_really::{
        diagnostics::{DiagnosticPulse, Kind, Options},
        profile::{Profiler, StdClock},
    };
    use std::time::Duration;
    use zenblend::PixelBuf;
    for format in [
        PixelFormat::RGBA8_SRGB,
        PixelFormat::RGBAF32_LINEAR
            .with_alpha(AlphaMode::Premultiplied)
            .unwrap(),
    ] {
        let plan = BlendPlan::new(&format, &format, 1_000_000).unwrap();
        let mut dst = PixelBuf::new(8193, 32, format.clone()).unwrap();
        let bg = PixelBuf::new(8193, 32, format).unwrap();
        let profiler = Profiler::new(StdClock::new(), 64);
        let pulse = DiagnosticPulse::new(
            PulseTree::new(Phase::new("blend", Total::Unknown), Unstoppable),
            &profiler,
        );
        let observer = pulse.observer();
        let result = plan.blend_into(
            dst.as_view_mut(),
            bg.as_view(),
            BlendMode::SoftLight,
            Some(&pulse),
        );
        pulse
            .finish(Outcome::from_result(&result, |_| false))
            .unwrap();
        result.unwrap();
        profiler.operation_returned();
        let trace = profiler.snapshot().with_progress(observer.snapshot());
        let mut opts = Options::default();
        opts.stop_gap_target = Duration::from_millis(20);
        for finding in trace.diagnose(&opts) {
            assert!(
                !matches!(
                    finding.kind,
                    Kind::CountMismatch
                        | Kind::ProtocolMisuse
                        | Kind::InvalidReport
                        | Kind::AbandonedPhase
                        | Kind::ReportFrequency
                ),
                "{finding}"
            );
        }
        assert!(!trace.spans.is_empty());
        for span in &trace.spans {
            eprintln!("max check gap {:?}", span.stats.max_check_gap);
            if !cfg!(debug_assertions) {
                assert!(span.stats.max_check_gap <= Duration::from_millis(20));
            }
        }
    }
}
