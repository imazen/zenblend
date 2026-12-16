use how_far::Unstoppable;
use linear_srgb::default::{
    srgb_u8_to_linear_premultiply_rgba_slice, unpremultiply_linear_to_srgb_u8_rgba_slice,
};
use zenbench::prelude::*;
use zenblend::{BlendMode, BlendPlan, blend_row};
use zenpixels::{AlphaMode, PixelFormat, PixelView, PixelViewMut};

fn select_tier() {
    use archmage::SimdToken;
    let Ok(tier) = std::env::var("ZENBLEND_BENCH_TIER") else {
        return;
    };
    match tier.as_str() {
        #[cfg(target_arch = "x86_64")]
        "v3" => {
            archmage::X64V4Token::dangerously_disable_token_process_wide(true).unwrap();
            assert!(archmage::X64V3Token::summon().is_some());
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        "v4" => assert!(archmage::X64V4Token::summon().is_some()),
        #[cfg(target_arch = "aarch64")]
        "neon" => assert!(archmage::NeonToken::summon().is_some()),
        #[cfg(target_arch = "wasm32")]
        "wasm128" => assert!(archmage::Wasm128Token::summon().is_some()),
        _ => panic!("unsupported blend benchmark tier {tier}"),
    }
}

fn pixels(suite: &mut Suite) {
    select_tier();
    for width in [64u32, 1921, 3840] {
        let mode = BlendMode::SrcOver;
        let n = width as usize * 4;
        let make_bytes = |offset: usize| {
            (0..n)
                .map(|i| ((i * 127 + i / 19 + offset) % 256) as u8)
                .collect::<Vec<_>>()
        };
        let fg8 = make_bytes(19);
        let bg8 = make_bytes(127);
        let mut fg32 = vec![0.0; n];
        let mut bg32 = vec![0.0; n];
        srgb_u8_to_linear_premultiply_rgba_slice(&fg8, &mut fg32);
        srgb_u8_to_linear_premultiply_rgba_slice(&bg8, &mut bg32);

        suite.group(format!("rgba8_width_{width}"), |group| {
            let input = fg8.clone();
            let bg = bg8.clone();
            let mut foreground = vec![0.0; n];
            let mut background = vec![0.0; n];
            group.bench("caller_converts", move |bench| {
                let input = input.clone();
                bench.with_input(move || input.clone()).run(|mut image| {
                    srgb_u8_to_linear_premultiply_rgba_slice(&image, &mut foreground);
                    srgb_u8_to_linear_premultiply_rgba_slice(&bg, &mut background);
                    blend_row(&mut foreground, &background, mode);
                    unpremultiply_linear_to_srgb_u8_rgba_slice(&foreground, &mut image);
                    image
                });
            });
            let format = PixelFormat::RGBA8_SRGB;
            let plan = BlendPlan::new(&format, &format, u64::from(width)).unwrap();
            group.bench("plan_converts", move |bench| {
                let fg8 = fg8.clone();
                bench.with_input(move || fg8.clone()).run(|mut image| {
                    let fg = PixelViewMut::from_bytes(&mut image, width, 1, &format).unwrap();
                    let bg = PixelView::from_bytes(&bg8, width, 1, &format).unwrap();
                    plan.blend_into(fg, bg, mode, &Unstoppable).unwrap();
                    image
                });
            });
        });
        suite.group(format!("linear_rgba_f32_width_{width}"), |group| {
            let input = fg32.clone();
            let bg = bg32.clone();
            group.bench("row_core", move |bench| {
                let input = input.clone();
                bench.with_input(move || input.clone()).run(|mut row| {
                    blend_row(&mut row, &bg, mode);
                    row
                });
            });
            let format = PixelFormat::RGBAF32_LINEAR
                .with_alpha(AlphaMode::Premultiplied)
                .unwrap();
            let plan = BlendPlan::new(&format, &format, u64::from(width)).unwrap();
            group.bench("plan_borrows", move |bench| {
                let fg32 = fg32.clone();
                bench.with_input(move || fg32.clone()).run(|mut row| {
                    let fg = PixelViewMut::from_samples(&mut row, width, 1, &format).unwrap();
                    let bg = PixelView::from_samples(&bg32, width, 1, &format).unwrap();
                    plan.blend_into(fg, bg, mode, &Unstoppable).unwrap();
                    row
                });
            });
        });
    }
}

zenbench::main!(pixels);
