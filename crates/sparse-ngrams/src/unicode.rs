//! Unicode canonicalization for case-aware extraction on UTF-8 bytes.
//!
//! The *byte approach* keeps the text as UTF-8 bytes and extracts grams over them. To make grams
//! independent of the spelling of a letter, every character is replaced by the canonical member of
//! its case-equivalence class before gram extraction:
//!
//! * A class is the set of characters with the same Unicode *simple* case fold (`casefold`'s
//!   `simple_fold_char`; the multi-character and Turkic folds are not used, so `İ`, `ı` and `ǰ`
//!   have no case partner and are left alone, and `ß` is only equivalent to `ẞ`).
//! * The *lowercase form* of a class is its lowercase member that is the fold target (for
//!   Cherokee, which folds to uppercase, the lowercase member).
//! * The *canonical member* is the member with the **shortest UTF-8 encoding**; among equally
//!   short members the lowercase form wins, then the smaller code point. So ASCII stays lowercase
//!   (`K` KELVIN SIGN `K`, `S` and `ſ` map to the one byte `k`/`s`), `ẞ` becomes `ß`, the 3 byte
//!   `Ω` OHM SIGN becomes the 2 byte `ω`, and `Ⱥ` (2 bytes) is canonical although its lowercase
//!   form `ⱥ` takes 3.
//!
//! The canonical member is never longer than any other member, hence canonicalizing never makes
//! the text longer.
//!
//! Case information per character: a character is *cased* when its class has more than one
//! member, and it is *not lower* when it is not the lowercase form of its class. These two flags
//! are what the `letters` and `upper` masks of a gram report (on the lead byte of the character,
//! see [`crate::GramSpelling`]).
//!
//! Text that is not valid UTF-8 is handled byte-wise: at every position the longest valid UTF-8
//! sequence is decoded; a byte that does not start one (a stray continuation byte, a truncated
//! or overlong sequence, a surrogate, ...) is left as it is and is uncased. A canonical
//! replacement never starts with a continuation byte and a decoded sequence stays one after
//! canonicalization, so the canonical text decodes into the same sequence of characters and
//! stray bytes.

mod table {
    include!(concat!(env!("OUT_DIR"), "/unicode_table.rs"));
}

use table::{PALETTE, STAGE1, STAGE2};

const PAGE_BITS: u32 = 6;

/// Flag of a table entry: the character is cased (its class has more than one member).
pub(crate) const CASED: u32 = 1 << 16;
/// Flag of a table entry: the character is not the lowercase form of its class.
pub(crate) const NOT_LOWER: u32 = 1 << 17;

/// The table entry of a code point: the low 16 bits are the wrapping delta to its canonical
/// member, the high bits are the [`CASED`] and [`NOT_LOWER`] flags. Characters without case
/// partners (almost all scripts) have the entry `0` and cost two loads.
#[inline]
pub(crate) fn entry(cp: u32) -> u32 {
    match STAGE1.get((cp >> PAGE_BITS) as usize) {
        Some(&page) => {
            let cell = (usize::from(page) << PAGE_BITS) | (cp as usize & ((1 << PAGE_BITS) - 1));
            PALETTE[usize::from(STAGE2[cell])]
        }
        None => 0,
    }
}

/// The canonical member of the class of `cp`, given its table `entry`.
#[inline]
pub(crate) fn canonical_cp(cp: u32, entry: u32) -> u32 {
    // Classes never span two 64Ki planes, so the delta only applies to the low 16 bits.
    (cp & !0xFFFF) | u32::from((cp as u16).wrapping_add(entry as u16))
}

/// The canonical member of the case-equivalence class of `c`.
///
/// * A class is the set of characters with the same Unicode *simple* case fold. The
///   multi-character and Turkic folds are not used, so `İ`, `ı` and `ǰ` have no case partner and
///   `ß` is only equivalent to `ẞ`.
/// * The *lowercase form* of a class is its lowercase member that is the fold target (for
///   Cherokee, which folds to uppercase, the lowercase member).
/// * The canonical member is the member with the **shortest UTF-8 encoding**; among equally short
///   members the lowercase form wins, then the smaller code point.
///
/// So ASCII stays lowercase (the KELVIN SIGN, `ſ` and `S` map to `k`/`s`), `ẞ` becomes `ß`, the
/// 3 byte OHM SIGN becomes the 2 byte `ω`, and `Ⱥ` (2 bytes) is canonical although its lowercase
/// form `ⱥ` takes 3. The canonical member is never longer than any other member, hence
/// canonicalizing never makes text longer. Characters without case partners are returned
/// unchanged.
///
/// ```
/// use sparse_ngrams::canonical_char;
///
/// assert_eq!(canonical_char('É'), 'é');
/// assert_eq!(canonical_char('\u{212A}'), 'k'); // KELVIN SIGN, 3 bytes -> 1 byte
/// assert_eq!(canonical_char('ẞ'), 'ß');
/// assert_eq!(canonical_char('Ⱥ'), 'Ⱥ'); // the 2 byte member beats its 3 byte lowercase form
/// assert_eq!(canonical_char('中'), '中');
/// ```
pub fn canonical_char(c: char) -> char {
    let cp = c as u32;
    // The canonical member of a class is a member of that class, i.e. a valid scalar value.
    char::from_u32(canonical_cp(cp, entry(cp))).unwrap_or(c)
}

/// Case information of a character, as reported by the masks of a gram.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CharCase {
    /// The canonical member of the class of the character.
    pub canonical: char,
    /// The character has case partners.
    pub cased: bool,
    /// The character is not the lowercase form of its class.
    pub not_lower: bool,
}

pub(crate) fn char_case(c: char) -> CharCase {
    let cp = c as u32;
    let entry = entry(cp);
    CharCase {
        canonical: char::from_u32(canonical_cp(cp, entry)).unwrap_or(c),
        cased: entry & CASED != 0,
        not_lower: entry & NOT_LOWER != 0,
    }
}

/// Decodes the character that starts at the beginning of `bytes`, returning its code point and
/// its length in bytes, or `None` if `bytes` do not start with a complete, valid UTF-8 sequence.
#[inline]
pub(crate) fn decode(bytes: &[u8]) -> Option<(u32, usize)> {
    let b0 = u32::from(*bytes.first()?);
    let cont = |at: usize| match bytes.get(at) {
        Some(&b) if b & 0xC0 == 0x80 => Some(u32::from(b & 0x3F)),
        _ => None,
    };
    match b0 {
        0..=0x7F => Some((b0, 1)),
        0xC2..=0xDF => Some(((b0 & 0x1F) << 6 | cont(1)?, 2)),
        0xE0..=0xEF => {
            let cp = (b0 & 0x0F) << 12 | cont(1)? << 6 | cont(2)?;
            // Reject overlong encodings and surrogates.
            (cp >= 0x800 && !(0xD800..0xE000).contains(&cp)).then_some((cp, 3))
        }
        0xF0..=0xF4 => {
            let cp = (b0 & 0x07) << 18 | cont(1)? << 12 | cont(2)? << 6 | cont(3)?;
            (0x1_0000..=0x10_FFFF).contains(&cp).then_some((cp, 4))
        }
        _ => None,
    }
}

/// UTF-8 encodes `cp`, which must be a valid scalar value: the bytes and their count.
#[inline]
pub(crate) fn encode(cp: u32) -> ([u8; 4], usize) {
    let b = |shift: u32| (cp >> shift) as u8 & 0x3F | 0x80;
    if cp < 0x80 {
        ([cp as u8, 0, 0, 0], 1)
    } else if cp < 0x800 {
        ([0xC0 | (cp >> 6) as u8, b(0), 0, 0], 2)
    } else if cp < 0x1_0000 {
        ([0xE0 | (cp >> 12) as u8, b(6), b(0), 0], 3)
    } else {
        ([0xF0 | (cp >> 18) as u8, b(12), b(6), b(0)], 4)
    }
}

/// Which bytes of a gram are the lead bytes of a *cased* character that lies completely inside
/// the gram (bit `i` for byte `i`), as described by [`crate::GramSpelling`], plus the ASCII
/// letters `a..=z`. The gram's bytes are `bytes[..len]`, in reading order.
#[inline]
pub(crate) fn letters_of_bytes(bytes: &[u8; 8], len: usize) -> u8 {
    let mut letters = 0;
    for at in 0..len {
        let byte = bytes[at];
        let letter = if byte < 0x80 {
            byte.wrapping_sub(b'a') < 26
        } else if let Some((cp, _)) = decode(&bytes[at..len]) {
            entry(cp) & CASED != 0
        } else {
            false
        };
        letters |= u8::from(letter) << at;
    }
    letters
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{Rng64, classes};

    #[test]
    fn the_table_matches_the_canonical_member_rule_for_every_class() {
        let classes = classes();
        assert_eq!(classes.len(), 1454);
        let mut cased = 0;
        for class in &classes {
            let fold = casefold::simple_fold_char(class[0]);
            let lower = *class
                .iter()
                .filter(|c| c.is_lowercase())
                .min_by_key(|&&c| (c != fold, c))
                .expect("every class has a lowercase member");
            let shortest = class.iter().map(|c| c.len_utf8()).min().unwrap();
            let canonical = *class
                .iter()
                .filter(|c| c.len_utf8() == shortest)
                .min_by_key(|&&c| (c != lower, c))
                .unwrap();
            for &c in class {
                let info = char_case(c);
                assert_eq!(info.canonical, canonical, "{c:?} {class:?}");
                assert!(info.cased);
                assert_eq!(info.not_lower, c != lower, "{c:?} {class:?}");
                assert!(canonical.len_utf8() <= c.len_utf8());
                cased += 1;
            }
        }
        // Everything outside the classes is uncased and unchanged.
        let mut seen = 0;
        for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
            let info = char_case(c);
            if !info.cased {
                assert_eq!((info.canonical, info.not_lower), (c, false), "{c:?}");
                seen += 1;
            }
        }
        assert_eq!(cased + seen, 0x11_0000 - 2048);
    }

    #[test]
    fn well_known_classes() {
        let canonical = |c: char| (canonical_char(c), char_case(c).not_lower);
        assert_eq!(canonical('A'), ('a', true));
        assert_eq!(canonical('a'), ('a', false));
        assert_eq!(canonical('é'), ('é', false));
        assert_eq!(canonical('É'), ('é', true));
        assert_eq!(canonical('Д'), ('д', true));
        assert_eq!(canonical('Σ'), ('σ', true));
        assert_eq!(canonical('σ'), ('σ', false));
        // Final sigma is lowercase but not the lowercase form of the class.
        assert_eq!(canonical('ς'), ('σ', true));
        // Shorter members win over the lowercase form: 3 byte K, 2 byte Å and Ω fold to shorter.
        assert_eq!(canonical('\u{212A}'), ('k', true));
        assert_eq!(canonical('ſ'), ('s', true));
        assert_eq!(canonical('\u{212B}'), ('å', true));
        assert_eq!(canonical('\u{2126}'), ('ω', true));
        assert_eq!(canonical('ẞ'), ('ß', true));
        assert_eq!(canonical('ß'), ('ß', false));
        assert_eq!(canonical('\u{1FBE}'), ('ι', true));
        assert_eq!(canonical('\u{0345}'), ('ι', true));
        // The uppercase member is shorter than the lowercase form: canonical but not lowercase.
        assert_eq!(canonical('Ⱥ'), ('Ⱥ', true));
        assert_eq!(canonical('ⱥ'), ('Ⱥ', false));
        // Equal lengths: the lowercase form wins, also where the fold target is uppercase.
        assert_eq!(canonical('Ꭰ'), ('ꭰ', true));
        assert_eq!(canonical('ꭰ'), ('ꭰ', false));
        assert_eq!(canonical('ǅ'), ('ǆ', true));
        // Supplementary planes.
        assert_eq!(canonical('𐐀'), ('𐐨', true));
        // No case partner under simple folding.
        for c in ['İ', 'ı', 'ǰ', '中', '1', '_'] {
            assert_eq!(canonical(c), (c, false));
            assert!(!char_case(c).cased, "{c:?}");
        }
    }

    #[test]
    fn decode_and_encode_agree_with_std() {
        for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
            let mut buf = [0; 4];
            let encoded = c.encode_utf8(&mut buf).as_bytes();
            assert_eq!(decode(encoded), Some((c as u32, encoded.len())));
            let (bytes, len) = encode(c as u32);
            assert_eq!(&bytes[..len], encoded);
        }
        let mut rng = Rng64::new(0xDEC0DE);
        for _ in 0..300_000 {
            let bytes: [u8; 4] = std::array::from_fn(|_| match rng.gen_range(3) {
                0 => rng.next_u64() as u8,
                1 => 0x80 | rng.next_u64() as u8 & 0x3F,
                _ => {
                    [0xC0, 0xC2, 0xDF, 0xE0, 0xED, 0xEF, 0xF0, 0xF4, 0xF5, 0xFF][rng.gen_range(10)]
                }
            });
            let expected = (1..=4).find_map(|len| {
                let prefix = std::str::from_utf8(&bytes[..len]).ok()?;
                Some((prefix.chars().next()? as u32, len))
            });
            assert_eq!(decode(&bytes), expected, "{bytes:x?}");
        }
    }

    #[test]
    fn letters_of_bytes_marks_complete_cased_characters_only() {
        let letters = |text: &[u8]| {
            let mut bytes = [0; 8];
            bytes[..text.len()].copy_from_slice(text);
            letters_of_bytes(&bytes, text.len())
        };
        assert_eq!(letters(b"ab_1"), 0b0011);
        assert_eq!(letters("aé_".as_bytes()), 0b0011);
        assert_eq!(letters("éa".as_bytes()), 0b101);
        // Cut after the lead byte, or starting on the continuation byte: not classified.
        assert_eq!(letters(&"aé".as_bytes()[..2]), 0b01);
        assert_eq!(letters(&"éa".as_bytes()[1..]), 0b10);
        // Uncased characters, stray bytes.
        assert_eq!(letters("中a".as_bytes()), 0b1000);
        assert_eq!(letters(&[0xC3, b'a', 0xA9, 0xFF]), 0b0010);
        // Characters of 2, 3 and 4 bytes.
        assert_eq!(letters("Ⱥa".as_bytes()), 0b101);
        assert_eq!(letters("აa".as_bytes()), 0b1001);
        assert_eq!(letters("𐐨a".as_bytes()), 0b10001);
    }
}
