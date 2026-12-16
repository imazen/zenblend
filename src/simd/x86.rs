//! x86-64 AVX2+FMA blend kernels using magetypes f32x8.

use core::arch::x86_64::*;

use archmage::X64V3Token;
use magetypes::simd::f32x8;

use super::portable;

/// SrcOver row blend, AVX2+FMA.
///
/// Processes 2 RGBA pixels per 256-bit iteration (8 floats).
/// Uses FMA: `out = fg + bg * (1 - alpha)`.
#[archmage::attune(wrap)]
pub(crate) fn blend_src_over_row_v3_t(token: X64V3Token, fg: &mut [f32], bg: &[f32]) {
    src_over_v3::<true>(token, fg, bg);
}

#[cfg(feature = "pixels")]
#[archmage::attune(wrap)]
pub(crate) fn blend_src_over_exact_v3_t(token: X64V3Token, fg: &mut [f32], bg: &[f32]) {
    src_over_v3::<false>(token, fg, bg);
}

#[cfg(all(feature = "pixels", feature = "avx512"))]
#[archmage::attune(_v4_t)]
pub(crate) fn blend_src_over_exact(token: Token, fg: &mut [f32], bg: &[f32]) {
    use magetypes::simd::generic::f32x16;

    let ones = f32x16::splat_t(token, 1.0);
    let (foreground, tail) = fg.as_chunks_mut::<16>();
    let (background, bg_tail) = bg.as_chunks::<16>();
    for (fg, bg) in foreground.iter_mut().zip(background) {
        let fg_pixels = f32x16::load_t(token, fg);
        let lanes = fg_pixels.to_array();
        let [a0, a1, a2, a3] = [lanes[3], lanes[7], lanes[11], lanes[15]];
        let alpha = f32x16::from_array_t(
            token,
            [
                a0, a0, a0, a0, a1, a1, a1, a1, a2, a2, a2, a2, a3, a3, a3, a3,
            ],
        );
        let bg_pixels = f32x16::load_t(token, bg);
        (fg_pixels + bg_pixels * (ones - alpha)).store(fg);
    }
    if !tail.is_empty() {
        blend_src_over_exact_v3_t(token.v3(), tail, bg_tail);
    }
}

#[archmage::attune(v3)]
fn src_over_v3<const FUSED: bool>(token: X64V3Token, fg: &mut [f32], bg: &[f32]) {
    let ones = f32x8::splat_t(token, 1.0);

    let (fg_chunks, _) = fg.as_chunks_mut::<8>();
    let (bg_chunks, _) = bg.as_chunks::<8>();

    for (fg_chunk, bg_chunk) in fg_chunks.iter_mut().zip(bg_chunks.iter()) {
        let fg_vec = f32x8::load_t(token, fg_chunk);
        let bg_vec = f32x8::load_t(token, bg_chunk);

        // Broadcast alpha within each pixel's 4 lanes using vshufps.
        // _MM_SHUFFLE(3,3,3,3) = 0xFF broadcasts lane 3 within each 128-bit half.
        let alpha = f32x8::from_raw_t(token, _mm256_shuffle_ps::<0xFF>(fg_vec.raw(), fg_vec.raw()));
        let inv_alpha = ones - alpha;

        let result = if FUSED {
            // Keep the legacy float entry point's rounding.
            bg_vec.mul_add_relaxed(inv_alpha, fg_vec)
        } else {
            // The view API may quantize the result to an integer.
            fg_vec + bg_vec * inv_alpha
        };
        result.store(fg_chunk);
    }

    // One caller-owned pixel fits a complete 128-bit vector. Retain its
    // original separate multiply and add, including on odd-length rows.
    let done = fg_chunks.len() * 8;
    if done < fg.len() {
        portable::blend_src_over_row(token, &mut fg[done..], &bg[done..]);
    }
}

/// SrcOver solid pixel blend, AVX2+FMA.
///
/// Broadcasts the solid pixel into both halves of a 256-bit register.
#[archmage::attune(wrap)]
pub(crate) fn blend_src_over_solid_v3_t(token: X64V3Token, fg: &mut [f32], pixel: &[f32; 4]) {
    let ones = f32x8::splat_t(token, 1.0);
    // Broadcast pixel into both 128-bit halves: [R,G,B,A,R,G,B,A]
    let px = f32x8::from_array_t(
        token,
        [
            pixel[0], pixel[1], pixel[2], pixel[3], pixel[0], pixel[1], pixel[2], pixel[3],
        ],
    );

    let (fg_chunks, _) = fg.as_chunks_mut::<8>();

    for fg_chunk in fg_chunks.iter_mut() {
        let fg_vec = f32x8::load_t(token, fg_chunk);
        let alpha = f32x8::from_raw_t(token, _mm256_shuffle_ps::<0xFF>(fg_vec.raw(), fg_vec.raw()));
        let inv_alpha = ones - alpha;
        let result = px.mul_add_relaxed(inv_alpha, fg_vec);
        result.store(fg_chunk);
    }

    let done = fg_chunks.len() * 8;
    if done < fg.len() {
        portable::blend_src_over_solid(token, &mut fg[done..], pixel);
    }
}

/// SrcOver solid opaque pixel blend, AVX2+FMA.
///
/// Same as solid but forces output alpha to 1.0.
#[archmage::attune(wrap)]
pub(crate) fn blend_src_over_solid_opaque_v3_t(
    token: X64V3Token,
    fg: &mut [f32],
    pixel: &[f32; 4],
) {
    let ones = f32x8::splat_t(token, 1.0);
    let px = f32x8::from_array_t(
        token,
        [
            pixel[0], pixel[1], pixel[2], pixel[3], pixel[0], pixel[1], pixel[2], pixel[3],
        ],
    );
    // Mask to force alpha lanes to 1.0: [0,0,0,1, 0,0,0,1]
    let alpha_mask = f32x8::from_array_t(token, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let alpha_blend = f32x8::from_array_t(token, [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);

    let (fg_chunks, _) = fg.as_chunks_mut::<8>();

    for fg_chunk in fg_chunks.iter_mut() {
        let fg_vec = f32x8::load_t(token, fg_chunk);
        let alpha = f32x8::from_raw_t(token, _mm256_shuffle_ps::<0xFF>(fg_vec.raw(), fg_vec.raw()));
        let inv_alpha = ones - alpha;
        let blended = px.mul_add_relaxed(inv_alpha, fg_vec);
        // Force alpha to 1.0: result = blended * alpha_blend + alpha_mask
        let result = blended.mul_add_relaxed(alpha_blend, alpha_mask);
        result.store(fg_chunk);
    }

    let done = fg_chunks.len() * 8;
    if done < fg.len() {
        portable::blend_src_over_solid_opaque(token, &mut fg[done..], pixel);
    }
}

/// Per-pixel mask multiply, AVX2.
///
/// Each mask value is broadcast to 4 RGBA channels: `fg[px*4+c] *= mask[px]`.
/// Processes 2 pixels per 256-bit iteration.
#[archmage::attune(wrap)]
pub(crate) fn mask_row_apply_v3_t(token: X64V3Token, fg: &mut [f32], mask: &[f32]) {
    let (fg_chunks, _) = fg.as_chunks_mut::<8>();
    let (mask_chunks, _) = mask.as_chunks::<2>();

    for (fg_chunk, mask_pair) in fg_chunks.iter_mut().zip(mask_chunks.iter()) {
        let fg_vec = f32x8::load_t(token, fg_chunk);
        // Broadcast mask[0] to lanes 0-3, mask[1] to lanes 4-7
        let mask_vec = f32x8::from_array_t(
            token,
            [
                mask_pair[0],
                mask_pair[0],
                mask_pair[0],
                mask_pair[0],
                mask_pair[1],
                mask_pair[1],
                mask_pair[1],
                mask_pair[1],
            ],
        );
        let result = fg_vec * mask_vec;
        result.store(fg_chunk);
    }

    let done = fg_chunks.len() * 8;
    if done < fg.len() {
        portable::mask_row_apply(token, &mut fg[done..], &mask[done / 4..]);
    }
}

/// Per-pixel mask multiply on RGB only (alpha untouched), AVX2.
///
/// Broadcasts mask to R, G, B lanes; uses blend mask to preserve alpha.
/// Processes 2 pixels per 256-bit iteration.
#[archmage::attune(wrap)]
pub(crate) fn mask_row_rgb_apply_v3_t(token: X64V3Token, fg: &mut [f32], mask: &[f32]) {
    // Blend mask: [1,1,1,0, 1,1,1,0] — select from result for RGB, from original for A
    let blend_select = f32x8::from_array_t(token, [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    let alpha_select = f32x8::from_array_t(token, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    let (fg_chunks, _) = fg.as_chunks_mut::<8>();
    let (mask_chunks, _) = mask.as_chunks::<2>();

    for (fg_chunk, mask_pair) in fg_chunks.iter_mut().zip(mask_chunks.iter()) {
        let fg_vec = f32x8::load_t(token, fg_chunk);
        let mask_vec = f32x8::from_array_t(
            token,
            [
                mask_pair[0],
                mask_pair[0],
                mask_pair[0],
                mask_pair[0],
                mask_pair[1],
                mask_pair[1],
                mask_pair[1],
                mask_pair[1],
            ],
        );
        let masked = fg_vec * mask_vec;
        // result = masked * blend_select + fg * alpha_select
        let result = fg_vec.mul_add_relaxed(alpha_select, masked * blend_select);
        result.store(fg_chunk);
    }

    let done = fg_chunks.len() * 8;
    if done < fg.len() {
        let alpha = fg[done + 3];
        portable::mask_row_rgb_apply(token, &mut fg[done..], &mask[done / 4..]);
        fg[done + 3] = alpha;
    }
}

/// Linearly interpolate between two RGBA rows, AVX2+FMA.
///
/// out = a + (b - a) * t, with t broadcast from 1 value to 4 RGBA channels.
/// Processes 2 pixels per 256-bit iteration.
#[archmage::attune(wrap)]
pub(crate) fn lerp_row_apply_v3_t(
    token: X64V3Token,
    a: &[f32],
    b: &[f32],
    t: &[f32],
    out: &mut [f32],
) {
    let (a_chunks, _) = a.as_chunks::<8>();
    let (b_chunks, _) = b.as_chunks::<8>();
    let (out_chunks, _) = out.as_chunks_mut::<8>();
    let (t_chunks, _) = t.as_chunks::<2>();

    for (((a_chunk, b_chunk), t_pair), out_chunk) in a_chunks
        .iter()
        .zip(b_chunks.iter())
        .zip(t_chunks.iter())
        .zip(out_chunks.iter_mut())
    {
        let a_vec = f32x8::load_t(token, a_chunk);
        let b_vec = f32x8::load_t(token, b_chunk);
        let t_vec = f32x8::from_array_t(
            token,
            [
                t_pair[0], t_pair[0], t_pair[0], t_pair[0], t_pair[1], t_pair[1], t_pair[1],
                t_pair[1],
            ],
        );
        let diff = b_vec - a_vec;
        // out = a + diff * t = fmadd(diff, t, a)
        let result = diff.mul_add_relaxed(t_vec, a_vec);
        result.store(out_chunk);
    }

    let done = a_chunks.len() * 8;
    if done < a.len() {
        portable::lerp_row_apply(
            token,
            &a[done..],
            &b[done..],
            &t[done / 4..],
            &mut out[done..],
        );
    }
}
