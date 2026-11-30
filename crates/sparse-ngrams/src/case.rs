//! Case information for sparse n-grams.
//!
//! Case-aware indexes extract grams from ASCII-folded text (`A-Z` mapped to `a-z`, every other byte
//! unchanged) and keep track of which spellings of a gram occur. This module only describes the
//! spelling of a single gram; how callers group or store that information is up to them.

/// How a byte of a query may be spelled.
///
/// Only ASCII letters are affected: a [`Lower`](Self::Lower) or [`Upper`](Self::Upper) letter must
/// appear in exactly that case, a [`Free`](Self::Free) letter matches both spellings (as in `(?i)`
/// or `[Ll]`). The requirement of a byte that is not an ASCII letter is irrelevant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QueryCase {
    /// The letter must be lowercase.
    Lower,
    /// The letter must be uppercase.
    Upper,
    /// The letter may be lowercase or uppercase.
    #[default]
    Free,
}

/// The spelling of one gram, as one bit per byte of the gram: bit `i` describes byte `i` in
/// reading order (bit 0 is the first byte of the gram).
///
/// This is the *query side* description (see [`QueryGrams`](crate::QueryGrams)). A *letter* is a
/// byte whose ASCII-folded value is in `a..=z`; every letter is fixed to uppercase, fixed to
/// lowercase or free (either spelling matches). That is three states per letter, so the masks
/// can't be reduced further: `upper` and `lower` are disjoint subsets of `letters` and the rest
/// ([`free`](Self::free)) is free. The spelling of an indexed occurrence has no free letters and
/// is the smaller [`GramSpelling`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GramCase {
    /// Bytes that are letters.
    pub letters: u8,
    /// Letters that must be uppercase.
    pub upper: u8,
    /// Letters that must be lowercase.
    pub lower: u8,
}

/// The spelling of one *occurrence* of a gram in indexed text, as one bit per byte of the gram
/// (bit 0 is the first byte).
///
/// An occurrence has exactly one spelling, so `upper` (the *case pattern*: bit `i` set when byte `i`
/// is an uppercase ASCII letter) and `letters` (bit `i` set when byte `i` folded is a lowercase
/// letter) determine everything; the lowercase letters are `letters & !upper`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GramSpelling {
    /// Bytes that are letters.
    pub letters: u8,
    /// Letters that are uppercase.
    pub upper: u8,
}

impl GramCase {
    /// Letters that may be spelled either way.
    #[inline]
    pub fn free(&self) -> u8 {
        self.letters & !self.upper & !self.lower
    }
}

/// `1` if `byte` is an ASCII uppercase letter.
#[inline]
pub(crate) fn is_upper(byte: u8) -> u8 {
    u8::from(byte.wrapping_sub(b'A') < 26)
}

/// `1` if the (already folded) `byte` is an ASCII lowercase letter.
#[inline]
pub(crate) fn is_letter(folded: u8) -> u8 {
    u8::from(folded.wrapping_sub(b'a') < 26)
}

/// Lowercases ASCII `A-Z`; every other byte is unchanged.
#[inline]
pub(crate) fn fold_ascii(byte: u8) -> u8 {
    byte | is_upper(byte) << 5
}

/// Rolling bit windows for the bytes of the last (up to) 8 positions.
///
/// Each window holds one bit per byte with the *newest* byte in bit 7 and older bytes in lower
/// bits. A gram of `len` bytes that ends `after` bytes before the newest byte is then the `len`
/// bits `8 - after - len..8 - after`, which land in bits `0..len` (first byte of the gram in
/// bit 0) after a single shift and mask, without reversing any bits.
#[inline]
pub(crate) fn window_bits(window: u8, len: usize, after: usize) -> u8 {
    debug_assert!(len + after <= 8);
    ((u16::from(window) >> (8 - after - len)) & ((1 << len) - 1)) as u8
}

/// The letters among the bytes of `aligned`, one bit per byte with the first byte (the most
/// significant one, as in the big-endian layout of a gram window) in bit 0. Unused low bytes must be
/// zero; they are not letters.
#[inline]
pub(crate) fn letters_of_aligned(aligned: u64) -> u8 {
    const LANES: u64 = 0x0101_0101_0101_0101;
    let x = aligned.swap_bytes();
    // Per byte, with the carries of the additions staying inside their lane because the operands
    // are at most 0x7f: bit 7 of `at_least_a` is set for bytes >= 0x61 and of `above_z` for bytes
    // >= 0x7b. Bytes with their top bit set (not ASCII) are not letters.
    let ascii = x & (LANES * 0x7f);
    let at_least_a = ascii + LANES * 0x1f;
    let above_z = ascii + LANES * 0x05;
    let letters = at_least_a & !above_z & !x & (LANES * 0x80);
    // Gathers bit 7 of every lane into one byte: lane `i` ends up in bit `i`.
    ((letters >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

/// Pushes one bit onto a window (see [`window_bits`]).
#[inline]
pub(crate) fn push_bit(window: u8, bit: u8) -> u8 {
    window >> 1 | bit << 7
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folding_only_touches_ascii_capitals() {
        for byte in 0..=u8::MAX {
            assert_eq!(fold_ascii(byte), byte.to_ascii_lowercase(), "{byte:#x}");
            assert_eq!(is_upper(byte) == 1, byte.is_ascii_uppercase());
            assert_eq!(
                is_letter(fold_ascii(byte)) == 1,
                byte.is_ascii_alphabetic(),
                "{byte:#x}"
            );
        }
    }

    #[test]
    fn letters_of_aligned_matches_a_per_byte_check() {
        let mut rng = crate::test_util::Rng64::new(7);
        let interesting = [
            0, b'`', b'a', b'm', b'z', b'{', b'@', b'A', b'Z', b'[', 0x7f, 0x80, 0xe1, 0xff,
        ];
        for round in 0..20_000 {
            let bytes: [u8; 8] = std::array::from_fn(|_| {
                if round % 2 == 0 {
                    interesting[rng.gen_range(interesting.len())]
                } else {
                    rng.next_u64() as u8
                }
            });
            let expected = (0..8)
                .map(|i| u8::from(bytes[i].is_ascii_lowercase()) << i)
                .sum::<u8>();
            assert_eq!(
                letters_of_aligned(u64::from_be_bytes(bytes)),
                expected,
                "{bytes:?}"
            );
        }
    }

    #[test]
    fn window_bits_selects_the_span_with_the_first_byte_in_bit_zero() {
        // Bytes 0..8 pushed in order, with bit `i` set for byte `i` when `i` is even.
        let mut window = 0u8;
        for i in 0..8 {
            window = push_bit(window, u8::from(i % 2 == 0));
        }
        for len in 1..=8 {
            for after in 0..=8 - len {
                let expected = (0..len)
                    .map(|i| u8::from((8 - after - len + i) % 2 == 0) << i)
                    .sum::<u8>();
                assert_eq!(window_bits(window, len, after), expected, "{len} {after}");
            }
        }
    }
}
