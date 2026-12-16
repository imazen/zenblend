//! Row SIMD dispatch. AVX2 handles two RGBA pixels at a time for source-over,
//! masking and interpolation. The portable kernels operate on one RGBA pixel
//! at a time on V3, NEON, WASM128 and scalar, as selected below.

mod portable;
#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
use x86::*;

use archmage::prelude::*;

// Keep the dispatched name and the portable implementation together. Some
// operations have a wider x86 kernel. Artistic modes keep their scalar x86 path.
macro_rules! row_kernels {
    ($options:tt $tiers:tt $($name:ident => $implementation:ident),+ $(,)?) => {
        $(row_kernels!(@one $options $tiers $name => $implementation);)+
    };
    (@one [$($options:tt)*] $tiers:tt $name:ident => $implementation:ident) => {
        #[attune(_*_t, $($options)*)]
        fn $name(token: Token, fg: &mut [f32], bg: &[f32]) {
            portable::$implementation(token, fg, bg);
        }
        pub(crate) fn $name(fg: &mut [f32], bg: &[f32]) {
            attuned!($name(fg, bg), $tiers);
        }
    };
}

row_kernels!([] [_v3, _neon, _wasm128, _scalar]
    blend_dst_over_row => blend_dst_over_row,
    blend_src_in_row => blend_src_in_row,
    blend_dst_in_row => blend_dst_in_row,
    blend_src_out_row => blend_src_out_row,
    blend_dst_out_row => blend_dst_out_row,
    blend_src_atop_row => blend_src_atop_row,
    blend_dst_atop_row => blend_dst_atop_row,
    blend_xor_row => blend_xor_row,
);

row_kernels!([-_v3] [_neon, _wasm128, _scalar]
    blend_multiply => blend_multiply_simd,
    blend_overlay => blend_overlay_simd,
    blend_hard_light => blend_hard_light_simd,
    blend_linear_light => blend_linear_light_simd,
    blend_pin_light => blend_pin_light_simd,
    blend_color_dodge => blend_color_dodge_simd,
    blend_divide => blend_divide_simd,
    blend_color_burn => blend_color_burn_simd,
    blend_vivid_light => blend_vivid_light_simd,
    blend_hard_mix => blend_hard_mix_simd,
    blend_soft_light => blend_soft_light_simd,
    blend_screen => blend_screen_simd,
    blend_darken => blend_darken_simd,
    blend_lighten => blend_lighten_simd,
    blend_difference => blend_difference_simd,
    blend_linear_dodge => blend_linear_dodge_simd,
    blend_linear_burn => blend_linear_burn_simd,
    blend_subtract => blend_subtract_simd,
    blend_exclusion => blend_exclusion_simd,
);

macro_rules! wide_on_x86 {
    ($($name:ident($($arg:ident: $ty:ty),+)),+ $(,)?) => {
        $(
            #[attune(_*_t, -_v3)]
            fn $name(token: Token, $($arg: $ty),+) {
                portable::$name(token, $($arg),+);
            }
            pub(crate) fn $name($($arg: $ty),+) {
                attuned!($name($($arg),+));
            }
        )+
    };
}

wide_on_x86!(
    blend_src_over_row(fg: &mut [f32], bg: &[f32]),
    blend_src_over_solid(fg: &mut [f32], pixel: &[f32; 4]),
    blend_src_over_solid_opaque(fg: &mut [f32], pixel: &[f32; 4]),
    mask_row_apply(fg: &mut [f32], mask: &[f32]),
    mask_row_rgb_apply(fg: &mut [f32], mask: &[f32]),
    lerp_row_apply(a: &[f32], b: &[f32], t: &[f32], out: &mut [f32]),
);

#[cfg(feature = "pixels")]
#[attune(_*_t, -_v3)]
fn blend_src_over_exact(token: Token, fg: &mut [f32], bg: &[f32]) {
    portable::blend_src_over_row(token, fg, bg);
}

#[cfg(feature = "pixels")]
pub(crate) fn blend_src_over_exact(fg: &mut [f32], bg: &[f32]) {
    attuned!(
        blend_src_over_exact(fg, bg),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}
