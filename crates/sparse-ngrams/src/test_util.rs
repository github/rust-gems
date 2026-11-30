//! Shared helpers for unit tests.

#[derive(Clone, Copy, Debug)]
pub(crate) struct Rng64(u64);

impl Rng64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        // xorshift64*: tiny deterministic RNG for tests.
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(crate) fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() % upper as u64) as usize
    }
}

use std::collections::BTreeMap;

use crate::case::GramSpelling;
use crate::unicode::char_case;

/// The case-equivalence classes with more than one member (members sorted), computed
/// independently of the build script by grouping every character by its simple fold.
pub(crate) fn classes() -> Vec<Vec<char>> {
    let mut by_fold: BTreeMap<char, Vec<char>> = BTreeMap::new();
    for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
        by_fold
            .entry(casefold::simple_fold_char(c))
            .or_default()
            .push(c);
    }
    by_fold
        .into_values()
        .filter(|class| class.len() > 1)
        .collect()
}

/// Reference canonicalization of arbitrary bytes, using `std` to decode: the canonical bytes and,
/// per canonical byte, the facts the spelling of a gram is derived from.
pub(crate) struct Canonical {
    pub bytes: Vec<u8>,
    /// For the lead byte of a cased character: its canonical length and whether it is not the
    /// lowercase form.
    lead: Vec<Option<(usize, bool)>>,
    /// End offset in the original bytes of the character each canonical byte belongs to.
    pub end: Vec<u32>,
}

pub(crate) fn canonicalize(original: &[u8]) -> Canonical {
    let mut out = Canonical {
        bytes: Vec::new(),
        lead: Vec::new(),
        end: Vec::new(),
    };
    let mut at = 0;
    while at < original.len() {
        let rest = &original[at..original.len().min(at + 4)];
        let valid = match std::str::from_utf8(rest) {
            Ok(valid) => valid,
            Err(error) => std::str::from_utf8(&rest[..error.valid_up_to()]).unwrap(),
        };
        if let Some(c) = valid.chars().next() {
            let info = char_case(c);
            let mut buf = [0; 4];
            let canonical = info.canonical.encode_utf8(&mut buf).as_bytes();
            for (k, &byte) in canonical.iter().enumerate() {
                out.bytes.push(byte);
                out.lead
                    .push((k == 0 && info.cased).then_some((canonical.len(), info.not_lower)));
                out.end.push((at + c.len_utf8()) as u32);
            }
            at += c.len_utf8();
        } else {
            out.bytes.push(original[at]);
            out.lead.push(None);
            out.end.push(at as u32 + 1);
            at += 1;
        }
    }
    out
}

impl Canonical {
    /// The spelling of the gram `start..start + len` of the canonical bytes: the lead bytes of
    /// the cased characters that lie completely inside it.
    pub(crate) fn spelling(&self, start: usize, len: usize) -> GramSpelling {
        let mut spelling = GramSpelling::default();
        for at in 0..len {
            if let Some((char_len, not_lower)) = self.lead[start + at]
                && at + char_len <= len
            {
                spelling.letters |= 1 << at;
                spelling.upper |= u8::from(not_lower) << at;
            }
        }
        spelling
    }
}

/// Random text from a pool of ASCII and non-ASCII characters (every length of UTF-8, characters
/// with length changing canonicalization, caseless characters) with a few arbitrary bytes mixed in
/// that are mostly invalid UTF-8.
pub(crate) fn random_unicode_text(rng: &mut Rng64, chars: usize, invalid_one_in: usize) -> Vec<u8> {
    const POOL: &[char] = &[
        'a', 'A', 'b', 'B', 'k', 'K', 's', 'S', 'z', 'Z', '_', ' ', '1', '(', 'é', 'É', 'è', 'ü',
        'Ü', 'ß', 'ẞ', 'σ', 'Σ', 'ς', 'ω', 'Ω', 'д', 'Д', 'ж', 'Ж', 'ı', 'İ', 'ſ', '\u{212A}',
        '\u{212B}', 'å', 'Ⱥ', 'ⱥ', 'ǅ', 'ǆ', 'Ǆ', '中', '文', '😀', 'Ꭰ', 'ꭰ', 'ა', '𐐀', '𐐨', 'ι',
        '\u{1FBE}', '\u{0345}',
    ];
    let mut text = Vec::new();
    for _ in 0..chars {
        if invalid_one_in > 0 && rng.gen_range(invalid_one_in) == 0 {
            text.push(0x80 | rng.next_u64() as u8);
        } else {
            let mut buf = [0; 4];
            text.extend_from_slice(
                POOL[rng.gen_range(POOL.len())]
                    .encode_utf8(&mut buf)
                    .as_bytes(),
            );
        }
    }
    text
}
