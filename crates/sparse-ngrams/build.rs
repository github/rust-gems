//! Generates the Unicode canonicalization table used for case-aware extraction (see
//! `src/unicode.rs` for the rules).
//!
//! The case-equivalence classes are enumerated from the `casefold` crate: two characters are
//! equivalent when they have the same simple case fold. Per class the build picks
//!
//! * `lower` (the class's *lowercase form*): the lowercase member that is the simple fold target,
//!   or, if the target is not lowercase (Cherokee), the lowercase member;
//! * `canonical`: the member with the shortest UTF-8 encoding, preferring `lower` and then the
//!   smaller code point among equally short members.
//!
//! and stores for every character of a class how to reach its canonical member and whether it is
//! the lowercase form. The result is a two-stage table over 64-code-point pages whose second stage
//! indexes a small palette of `(delta, flags)` entries.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

const PAGE_BITS: u32 = 6;
const PAGE_SIZE: usize = 1 << PAGE_BITS;

/// Palette entry layout: bits 0..16 are the wrapping 16-bit delta from the character to its
/// canonical member, bit 16 flags a cased character and bit 17 a character that is not the
/// lowercase form of its class.
const CASED: u32 = 1 << 16;
const NOT_LOWER: u32 = 1 << 17;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let mut classes: BTreeMap<char, Vec<char>> = BTreeMap::new();
    for cp in 0..=char::MAX as u32 {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let target = casefold::simple_fold_char(c);
        if target != c {
            classes.entry(target).or_default().push(c);
        }
    }

    let mut entries: BTreeMap<u32, u32> = BTreeMap::new();
    for (target, members) in &mut classes {
        members.push(*target);
        members.sort();
        let lower = *members
            .iter()
            .min_by_key(|&&c| (!c.is_lowercase(), c != *target, c))
            .expect("classes are not empty");
        assert!(
            lower.is_lowercase(),
            "class of {target:?} has no lowercase member"
        );
        let canonical = *members
            .iter()
            .min_by_key(|&&c| (c.len_utf8(), c != lower, c))
            .expect("classes are not empty");
        for &c in members.iter() {
            // The 16-bit wrapping delta is applied to the low half of the code point, so a class
            // must not span two 64Ki planes.
            assert_eq!(c as u32 >> 16, canonical as u32 >> 16);
            let delta = (canonical as u32).wrapping_sub(c as u32) & 0xFFFF;
            let flags = CASED | if c != lower { NOT_LOWER } else { 0 };
            entries.insert(c as u32, delta | flags);
        }
    }

    let mut palette = vec![0u32];
    let mut palette_ids = HashMap::from([(0u32, 0usize)]);
    let last = *entries.keys().next_back().expect("there are case folds") as usize;
    let page_count = last / PAGE_SIZE + 1;
    let mut stage1 = Vec::new();
    let mut stage2: Vec<u8> = Vec::new();
    let mut page_ids: HashMap<Vec<u8>, usize> = HashMap::new();
    for page in 0..page_count {
        let cells: Vec<u8> = (0..PAGE_SIZE)
            .map(|i| {
                let value = entries
                    .get(&((page * PAGE_SIZE + i) as u32))
                    .copied()
                    .unwrap_or(0);
                let next = palette.len();
                let id = *palette_ids.entry(value).or_insert(next);
                if id == next {
                    palette.push(value);
                }
                u8::try_from(id).expect("palette has at most 256 entries")
            })
            .collect();
        let next = page_ids.len();
        let id = *page_ids.entry(cells.clone()).or_insert(next);
        if id == next {
            stage2.extend_from_slice(&cells);
        }
        stage1.push(u8::try_from(id).expect("at most 256 distinct pages"));
    }

    let mut out = String::new();
    writeln!(
        out,
        "/// Page index of every 64-code-point page up to the last cased character.\n\
         pub(crate) static STAGE1: [u8; {}] = {stage1:?};\n\
         /// Palette index of every character of every distinct page.\n\
         pub(crate) static STAGE2: [u8; {}] = {stage2:?};\n\
         /// `(delta, flags)` entries; index 0 is the entry of an uncased character.\n\
         pub(crate) static PALETTE: [u32; {}] = {palette:?};",
        stage1.len(),
        stage2.len(),
        palette.len()
    )
    .expect("write to string");

    let out_dir: PathBuf = env::var_os("OUT_DIR").expect("OUT_DIR is set").into();
    fs::write(out_dir.join("unicode_table.rs"), out).expect("write unicode_table.rs");
}
