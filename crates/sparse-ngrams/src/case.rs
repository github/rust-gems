//! Case information for sparse n-grams; see the crate-level docs ("Case information").

use std::sync::OnceLock;

use casefold::{index_fold_char, simple_fold_char};

/// How a character of a query may be spelled.
///
/// Only letters are affected: a [`Lower`](Self::Lower) or [`Upper`](Self::Upper) letter must
/// appear in exactly that case, a [`Free`](Self::Free) letter matches both spellings (as in `(?i)`
/// or `[Ll]`). The requirement of a character that is not a letter is irrelevant.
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

impl QueryCase {
    /// The requirement that makes a query match exactly the spelling `c`: [`Upper`](Self::Upper)
    /// when `c` is an uppercase form (see the [crate docs](crate#case-information)), [`Lower`](Self::Lower)
    /// otherwise. It is the case the index records for an occurrence of `c`.
    pub fn of_char(c: char) -> Self {
        if simple_fold_char(c) != c {
            Self::Upper
        } else {
            Self::Lower
        }
    }
}

/// The spelling a *query* requires of one gram, as one bit per character of the gram (bit 0 is the
/// first character).
///
/// This is the query side description (see [`QueryGrams`](crate::QueryGrams)). `upper` and `lower`
/// are disjoint subsets of `letters`: every letter is fixed to uppercase, fixed to lowercase or
/// free (either spelling matches). That is three states per letter, so the masks can't be reduced
/// further: the rest of the letters ([`free`](Self::free)) is free. The spelling of an indexed
/// occurrence has no free letters and is the smaller [`GramSpelling`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GramCase {
    /// Characters that are letters.
    pub letters: u8,
    /// Letters that must be uppercase.
    pub upper: u8,
    /// Letters that must be lowercase.
    pub lower: u8,
}

impl GramCase {
    /// Letters that may be spelled either way.
    #[inline]
    pub fn free(&self) -> u8 {
        self.letters & !self.upper & !self.lower
    }
}

/// The spelling of one *occurrence* of a gram in indexed text, as one bit per character of the gram
/// (bit 0 is the first character).
///
/// An occurrence has exactly one spelling, so `upper` (the *case pattern*: bit `i` set when
/// character `i` is an uppercase letter) and `letters` determine everything; the lowercase letters
/// are `letters & !upper`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GramSpelling {
    /// Characters that are letters.
    pub letters: u8,
    /// Letters that are uppercase.
    pub upper: u8,
}

/// Whether `c` is a letter in the sense of the [crate docs](crate#case-information): it has distinct lowercase and
/// uppercase forms under Unicode simple case folding.
pub fn is_cased(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    simple_fold_char(c) != c || is_fold_target(c)
}

/// `(folded byte, letter, upper)` of a non-ASCII character; the folded byte is
/// [`index_fold_char`] of it.
#[inline]
pub(crate) fn char_info(c: char) -> (u8, bool, bool) {
    let folded = simple_fold_char(c);
    let upper = folded != c;
    (
        0x80 | (folded as u32 & 0x7F) as u8,
        upper || is_fold_target(c),
        upper,
    )
}

/// Whether some other character simple-folds to `c`.
fn is_fold_target(c: char) -> bool {
    static TARGETS: OnceLock<Vec<u64>> = OnceLock::new();
    let targets = TARGETS.get_or_init(|| {
        let mut targets = Vec::new();
        for cp in 0x80..=char::MAX as u32 {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            let folded = simple_fold_char(c);
            if folded != c {
                let at = folded as usize;
                if targets.len() <= at / 64 {
                    targets.resize(at / 64 + 1, 0);
                }
                targets[at / 64] |= 1 << (at % 64);
            }
        }
        targets
    });
    let at = c as usize;
    targets
        .get(at / 64)
        .is_some_and(|word| word >> (at % 64) & 1 != 0)
}

/// Decodes the character that starts at `content[pos]`, which must be a non-ASCII byte. Returns
/// the character and its length, or `None` when the byte does not start a complete valid UTF-8
/// sequence (a stray continuation byte, a truncated, overlong or surrogate sequence, ...).
#[inline]
pub(crate) fn decode_char(content: &[u8], pos: usize) -> Option<(char, usize)> {
    let lead = u32::from(content[pos]);
    let cont = |at: usize| match content.get(pos + at) {
        Some(&byte) if byte & 0xC0 == 0x80 => Some(u32::from(byte & 0x3F)),
        _ => None,
    };
    let (cp, len) = match lead {
        0xC2..=0xDF => ((lead & 0x1F) << 6 | cont(1)?, 2),
        0xE0..=0xEF => {
            let cp = (lead & 0x0F) << 12 | cont(1)? << 6 | cont(2)?;
            // Overlong encodings and surrogates are invalid.
            if cp < 0x800 || (0xD800..0xE000).contains(&cp) {
                return None;
            }
            (cp, 3)
        }
        0xF0..=0xF4 => {
            let cp = (lead & 0x07) << 18 | cont(1)? << 12 | cont(2)? << 6 | cont(3)?;
            if !(0x10000..=0x10FFFF).contains(&cp) {
                return None;
            }
            (cp, 4)
        }
        _ => return None,
    };
    Some((char::from_u32(cp)?, len))
}

/// The index-folded stream of `content`: one byte per character, as the grams of
/// [`collect_sparse_grams_folded`](crate::collect_sparse_grams_folded) are taken over it.
///
/// `content` is split into characters from left to right. A valid UTF-8 character becomes
/// [`index_fold_char`] of it. Every byte that does not start a complete valid UTF-8 sequence (a
/// stray continuation byte, a truncated or overlong sequence, `0xC0`, `0xFF`, ...) is one character
/// of its own that has no case and whose folded byte is `0x80 | byte`, i.e. the byte itself.
/// Valid UTF-8 (a `&str`) never hits the invalid case.
///
/// ```
/// use sparse_ngrams::index_fold_bytes;
///
/// assert_eq!(index_fold_bytes("aÉ中".as_bytes()), [b'a', 0xE9, 0x80 | 0x2D]);
/// assert_eq!(index_fold_bytes(b"A\xFF\xE2\x82"), [b'a', 0xFF, 0xE2, 0x82]);
/// ```
pub fn index_fold_bytes(content: &[u8]) -> Vec<u8> {
    let mut folded = Vec::with_capacity(content.len());
    let mut pos = 0;
    while pos < content.len() {
        let byte = content[pos];
        if byte < 0x80 {
            folded.push(fold_ascii(byte));
            pos += 1;
        } else if let Some((c, len)) = decode_char(content, pos) {
            folded.push(index_fold_char(c));
            pos += len;
        } else {
            folded.push(0x80 | byte);
            pos += 1;
        }
    }
    folded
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

/// Pushes one bit onto a window (see [`window_bits`]).
#[inline]
pub(crate) fn push_bit(window: u8, bit: u8) -> u8 {
    window >> 1 | bit << 7
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_helpers_match_std() {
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

    #[test]
    fn decode_char_matches_std_on_random_sequences() {
        let mut rng = crate::test_util::Rng64::new(0xDEC0);
        let interesting = [
            0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC2, 0xDF, 0xE0, 0xED, 0xEF,
        ];
        for round in 0..200_000 {
            let mut bytes = [0u8; 4];
            for (at, byte) in bytes.iter_mut().enumerate() {
                *byte = if round % 2 == 0 {
                    interesting[rng.gen_range(interesting.len())]
                } else {
                    rng.next_u64() as u8
                };
                if at == 0 && *byte < 0x80 {
                    *byte |= 0x80;
                }
            }
            let len = 1 + rng.gen_range(4);
            let window = &bytes[..len];
            let expected = match std::str::from_utf8(window) {
                Ok(valid) => valid.chars().next().map(|c| (c, c.len_utf8())),
                Err(error) => std::str::from_utf8(&window[..error.valid_up_to()])
                    .ok()
                    .and_then(|valid| valid.chars().next())
                    .map(|c| (c, c.len_utf8())),
            };
            assert_eq!(decode_char(window, 0), expected, "{window:x?}");
        }
    }

    #[test]
    fn char_info_agrees_with_the_public_functions_for_every_character() {
        for cp in 0x80..=char::MAX as u32 {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            let (folded, letter, upper) = char_info(c);
            assert_eq!(folded, index_fold_char(c), "{cp:#x}");
            assert_eq!(letter, is_cased(c), "{cp:#x}");
            assert_eq!(upper, QueryCase::of_char(c) == QueryCase::Upper, "{cp:#x}");
            // Every uppercase form is a letter, and so is the lowercase it folds to.
            if upper {
                assert!(letter && is_cased(simple_fold_char(c)), "{cp:#x}");
            }
        }
    }

    #[test]
    fn letters_and_case_of_characters() {
        // (character, is a letter, is uppercase)
        let expected = [
            ('a', true, false),
            ('Z', true, true),
            ('1', false, false),
            ('é', true, false),
            ('É', true, true),
            ('σ', true, false),
            ('Σ', true, true),
            ('ς', true, true),
            ('д', true, false),
            ('Д', true, true),
            ('ǅ', true, true),
            ('ß', true, false),
            ('ẞ', true, true),
            ('\u{212A}', true, true),
            ('İ', false, false),
            ('ı', false, false),
            ('中', false, false),
            ('😀', false, false),
            ('\u{10400}', true, true),
            ('\u{10428}', true, false),
        ];
        for (c, letter, upper) in expected {
            assert_eq!(is_cased(c), letter, "{c:?}");
            assert_eq!(QueryCase::of_char(c) == QueryCase::Upper, upper, "{c:?}");
            if c.is_ascii() {
                continue;
            }
            assert_eq!(char_info(c), (index_fold_char(c), letter, upper), "{c:?}");
        }
    }

    #[test]
    fn index_fold_special_characters() {
        // The spellings of a letter share a folded byte; `ß`/`ẞ` too, `İ` and the Kelvin sign
        // don't merge with their ASCII lookalikes.
        for (a, b) in [('é', 'É'), ('σ', 'Σ'), ('σ', 'ς'), ('д', 'Д'), ('ß', 'ẞ')] {
            assert_eq!(index_fold_char(a), index_fold_char(b), "{a} {b}");
        }
        assert_eq!(index_fold_char('ß'), 0xDF);
        assert_eq!(index_fold_char('İ'), 0xB0);
        assert_ne!(index_fold_char('\u{212A}'), index_fold_char('k'));
        assert_eq!(index_fold_char('\u{212A}'), 0x80 | b'k');
    }

    #[test]
    fn index_fold_bytes_follows_the_documented_policy() {
        let text = "Hello Wörld ΣσςДд中😀ẞ";
        let expected: Vec<u8> = text.chars().map(index_fold_char).collect();
        assert_eq!(index_fold_bytes(text.as_bytes()), expected);
        // Invalid bytes are characters of their own.
        assert_eq!(
            index_fold_bytes(b"\x80A\xC0\xAFb"),
            [0x80, b'a', 0xC0, 0xAF, b'b']
        );
        // Truncated sequences: every byte stands alone, a following valid character is intact.
        assert_eq!(
            index_fold_bytes(b"\xE2\x82\xC3\x89"),
            [0xE2, 0x82, index_fold_char('É')]
        );
        // Surrogates and out-of-range sequences are invalid.
        assert_eq!(index_fold_bytes(b"\xED\xA0\x80"), [0xED, 0xA0, 0x80]);
        assert_eq!(index_fold_bytes(b"\xF5\x80"), [0xF5, 0x80]);
    }
}
