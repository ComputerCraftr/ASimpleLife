use crate::hashlife::kernels::H1Signature;
use crate::symmetry::D4Symmetry as Symmetry;

pub(super) type Words = [u64; 5];

pub(super) fn words(signature: H1Signature) -> Words {
    let H1Signature {
        outer,
        counts: [lo, mid, hi],
        interior,
    } = signature;
    [outer, lo, mid, hi, interior]
}

fn transpose(mut bits: u64) -> u64 {
    let mut swap = (bits ^ (bits >> 7)) & 0x00aa_00aa_00aa_00aa;
    bits ^= swap ^ (swap << 7);
    swap = (bits ^ (bits >> 14)) & 0x0000_cccc_0000_cccc;
    bits ^= swap ^ (swap << 14);
    swap = (bits ^ (bits >> 28)) & 0x0000_0000_f0f0_f0f0;
    bits ^ swap ^ (swap << 28)
}

fn mirror_x(bits: u64) -> u64 {
    bits.reverse_bits().swap_bytes()
}

pub(super) fn transform(bits: u64, symmetry: Symmetry) -> u64 {
    use Symmetry::{
        Identity, MirrorX, MirrorXRotate90, MirrorXRotate180, MirrorXRotate270, Rotate90,
        Rotate180, Rotate270,
    };
    match symmetry {
        Identity => bits,
        Rotate90 => transpose(bits).swap_bytes(),
        Rotate180 => bits.reverse_bits(),
        Rotate270 => mirror_x(transpose(bits)),
        MirrorX => mirror_x(bits),
        MirrorXRotate90 => transpose(bits).reverse_bits(),
        MirrorXRotate180 => bits.swap_bytes(),
        MirrorXRotate270 => transpose(bits),
    }
}

pub(super) fn orient(input: Words, symmetry: Symmetry) -> Words {
    input.map(|bits| transform(bits, symmetry))
}

#[cfg(test)]
mod tests {
    use super::{Symmetry, transform};
    use crate::hashlife::future::orientation::transform_square;

    #[test]
    fn packed_permutations_match_every_coordinate_and_group_composition() {
        for bit in 0..64 {
            let initial = 1 << bit;
            for symmetry in Symmetry::ALL {
                let once = transform(initial, symmetry);
                assert_eq!(once, transform_square(initial, 8, symmetry));
                for next in Symmetry::ALL {
                    assert_eq!(
                        transform(once, next),
                        transform(initial, symmetry.then(next))
                    );
                }
            }
        }
    }
}
