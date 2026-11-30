//! Case information for sparse n-grams.
//!
//! Case-aware indexes extract grams from *canonicalized* text (see [`canonical_char`]): ASCII
//! `A-Z` is mapped to `a-z` and every other character with case partners is replaced by the
//! shortest, then lowercase member of its case-equivalence class; all other bytes are unchanged.
//! The index keeps track of which spellings of a gram occur. This module only describes the
//! spelling of a single gram; how callers group or store that information is up to them.
//!
//! The rules for which bytes of a gram carry case information are documented on [`GramSpelling`].

use crate::unicode;

/// How a letter of a query may be spelled.
///
/// A [`Lower`](Self::Lower) letter must appear as the lowercase form of its case-equivalence class,
/// an [`Upper`](Self::Upper) letter in any other spelling of its class (`Σ`, `ς` for `σ`; `A`;
/// `\u{212A}` for `k`; see [`GramSpelling`]), a
/// [`Free`](Self::Free) letter matches every spelling (as in `(?i)` or `[Ll]`). The requirement of
/// a byte that is not a letter is irrelevant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QueryCase {
    /// The letter must be the lowercase form.
    Lower,
    /// The letter must be spelled in a form other than the lowercase one.
    Upper,
    /// The letter may be spelled in any form.
    #[default]
    Free,
}

impl QueryCase {
    /// The requirement that pins a query character to its own spelling: [`Lower`](Self::Lower) if
    /// `c` is the lowercase form of its class (or has no case), [`Upper`](Self::Upper) otherwise.
    ///
    /// ```
    /// use sparse_ngrams::QueryCase;
    ///
    /// assert_eq!(QueryCase::of_char('é'), QueryCase::Lower);
    /// assert_eq!(QueryCase::of_char('É'), QueryCase::Upper);
    /// assert_eq!(QueryCase::of_char('7'), QueryCase::Lower);
    /// ```
    pub fn of_char(c: char) -> Self {
        if unicode::char_case(c).not_lower {
            Self::Upper
        } else {
            Self::Lower
        }
    }
}

/// The spelling of one gram, as one bit per byte of the gram: bit `i` describes byte `i` in
/// reading order (bit 0 is the first byte of the gram).
///
/// This is the *query side* description (see [`QueryGrams`](crate::QueryGrams)). A *letter* is a
/// byte as defined for [`GramSpelling`] (an ASCII letter
/// or the lead byte of a complete cased character); every letter is fixed to "upper" (not the
/// lowercase form), fixed to lowercase or free (any spelling matches). That is three states per
/// letter, so the masks
/// can't be reduced further: `upper` and `lower` are disjoint subsets of `letters` and the rest
/// ([`free`](Self::free)) is free. The spelling of an indexed occurrence has no free letters and
/// is the smaller [`GramSpelling`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GramCase {
    /// Bytes that are letters.
    pub letters: u8,
    /// Letters that must be spelled in a non-lowercase form.
    pub upper: u8,
    /// Letters that must be the lowercase form.
    pub lower: u8,
}

/// The spelling of one *occurrence* of a gram in indexed text, as one bit per byte of the gram
/// (bit 0 is the first byte).
///
/// An occurrence has exactly one spelling, so `upper` and `letters` determine everything; the
/// lowercase letters are `letters & !upper`.
///
/// # Which bytes carry case information
///
/// A gram is a sequence of bytes of the canonical text (see
/// [`canonical_char`](crate::canonical_char)). A *letter* is
///
/// * an ASCII letter (`a..=z` in the canonical text), or
/// * the **lead byte** of a *cased* character (one with case partners) that lies
///   **completely** inside the gram.
///
/// The continuation bytes of a multibyte letter never carry a bit. A character that is cut by the
/// gram boundary (the gram starts on a continuation byte or ends before the last byte of the
/// character) cannot be classified from the gram's bytes, so it is uncased: the gram has no letter
/// bit for it. Both the index and the query side derive the letters from the byte values of the
/// gram alone, so they always agree. Bytes that do not belong to a valid UTF-8 sequence are never
/// letters.
///
/// Which spelling occurred is the *case pattern* `upper`: bit `i` is set for a letter that is not
/// the *lowercase form* of its class (so `É`, `K` KELVIN SIGN, `ſ`, `ς`, `Ⱥ` and the titlecase
/// `ǅ` are "upper"; `é`, `k`, `σ`, `ⱥ` are not). Both spellings of a letter have the same
/// canonical bytes; the case pattern is what tells them apart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GramSpelling {
    /// Bytes that are letters.
    pub letters: u8,
    /// Letters that are not spelled as the lowercase form.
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

/// The [`GramCase`] of the gram whose `len` bytes are the most significant bytes of `aligned`,
/// given the requirement bits `upper` and `lower` of its bytes (see [`GramSpelling`] for the
/// letters). Requirements only count on letters. ASCII-only grams take the branch-free SWAR path:
/// the requirement windows only ever have bits on ASCII letters there.
#[inline(always)]
pub(crate) fn gram_case(aligned: u64, len: usize, upper: u8, lower: u8) -> GramCase {
    let (letters, keep) = if aligned & 0x8080_8080_8080_8080 == 0 {
        (letters_of_aligned(aligned), u8::MAX)
    } else {
        let letters = letters_of_unicode(aligned, len);
        (letters, letters)
    };
    GramCase {
        letters,
        upper: upper & keep,
        lower: lower & keep,
    }
}

#[cold]
#[inline(never)]
fn letters_of_unicode(aligned: u64, len: usize) -> u8 {
    unicode::letters_of_bytes(&aligned.to_be_bytes(), len)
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
