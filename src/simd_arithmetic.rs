//! Shared lane-wise wrapping arithmetic for runtime-gated SIMD kernels.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{uint64x2_t, vaddq_u64, vmovn_u64, vmull_u32, vshlq_n_u64, vshrn_n_u64};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm256_add_epi64, _mm256_mul_epu32, _mm256_slli_epi64, _mm256_srli_epi64,
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn mullo_u64(left: __m256i, right: __m256i) -> __m256i {
    let low = _mm256_mul_epu32(left, right);
    let cross_left = _mm256_mul_epu32(_mm256_srli_epi64::<32>(left), right);
    let cross_right = _mm256_mul_epu32(left, _mm256_srli_epi64::<32>(right));
    _mm256_add_epi64(
        low,
        _mm256_slli_epi64::<32>(_mm256_add_epi64(cross_left, cross_right)),
    )
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(crate) fn mullo_u64(left: uint64x2_t, right: uint64x2_t) -> uint64x2_t {
    let left_low = vmovn_u64(left);
    let right_low = vmovn_u64(right);
    let low = vmull_u32(left_low, right_low);
    let cross_left = vmull_u32(vshrn_n_u64::<32>(left), right_low);
    let cross_right = vmull_u32(left_low, vshrn_n_u64::<32>(right));
    vaddq_u64(low, vshlq_n_u64::<32>(vaddq_u64(cross_left, cross_right)))
}
