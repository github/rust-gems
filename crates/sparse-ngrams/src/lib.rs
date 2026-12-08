//! Sparse n-gram extraction from byte slices.
//!
//! Sparse grams are a way of selecting variable-length n-grams (longer than 2 bytes) without
//! extracting all possible n-grams. The algorithm is deterministic: the same extraction logic
//! works for every substring, so that substring searches are supported.
//!
//! # How it works
//!
//! Each consecutive byte pair (bigram) is assigned a priority based on how frequently it occurs
//! in a large code corpus (see [`bigram_priority`]). A monotone deque tracks potential n-gram
//! boundaries: an n-gram boundary occurs wherever a bigram has lower priority than the bigrams
//! between it and the previous boundary.
//!
//! A substring of length 3..=[`MAX_SPARSE_GRAM_SIZE`] is emitted as a sparse n-gram when both its
//! left and right boundary bigrams have a priority strictly below every interior bigram. All
//! bigrams are always emitted.
//!
//! For a document of N bytes, this produces at most 3(N-1) n-grams: all bigrams plus algorithmically
//! selected longer n-grams (up to [`MAX_SPARSE_GRAM_SIZE`] bytes).
//!
//! # Normalization
//!
//! The bigram priority model only scores ASCII byte pairs; any byte with the high bit set resolves
//! to priority `0`. Callers building a case-insensitive index should normalize input first (fold
//! uppercase to lowercase, map multi-byte UTF-8 to high-bit-set bytes, e.g. with
//! [`index_fold_char`]) before extraction. [`collect_sparse_grams_folded`] does that on the fly and
//! additionally reports the case of every gram, see [`GramSpelling`] and [`GramCase`].
//!
//! # Case information
//!
//! A case-aware index extracts its grams from the *index-folded* text: every character is mapped to
//! one byte by [`index_fold_char`] (ASCII `A-Z` is lowercased, every other character becomes
//! `0x80 | (cp & 0x7F)` of its simple-case-folded code point) and the grams are taken over those
//! bytes. A gram therefore has at most [`MAX_SPARSE_GRAM_SIZE`] *characters* and never cuts one. The
//! folding is lossy by design: it merges the spellings of a letter (`é`/`É`, `Σ`/`σ`/`ς`, `Д`/`д`)
//! but also unrelated characters that share the low 7 bits.
//!
//! [`collect_sparse_grams_folded`] (index side) and [`QueryGrams`] (query side) describe the
//! *spelling* of every gram as masks with one bit per character of the gram (bit `i` is character
//! `i` in reading order, i.e. folded byte `i`). The masks come from the actual occurrence (or
//! query), never from the key, so characters whose folded bytes collide may differ in case
//! information. How callers group or store the masks is up to them.
//!
//! * A character is a *letter* ([`is_cased`]) when it has distinct lowercase and uppercase forms
//!   under Unicode simple case folding: it is the target of a simple fold from another character or
//!   it folds to another character itself.
//! * It is *uppercase* when simple case folding changes it (`É`, `Σ`, the final sigma `ς`, the
//!   titlecase `ǅ`, the Kelvin sign `K`, `ẞ`); every other letter is *lowercase* (`é`, `σ`, `ß`).
//! * Characters without case (digits, CJK, ... but also `İ`, which only has a Turkic fold) are not
//!   letters. They only contribute to the key.
//! * Bytes that are not valid UTF-8 are characters of their own without case, see
//!   [`index_fold_bytes`].
//!
//! The index fold treats some special characters in a way that is easy to miss: `ß` and `ẞ` share
//! the folded byte `0xDF`, `İ` is not folded (byte `0xB0`), and the Kelvin sign becomes
//! `0x80 | b'k'`, which differs from the ASCII byte of `k`.
//!
//! # Example
//!
//! ```
//! use sparse_ngrams::{NGram, collect_sparse_grams, MAX_SPARSE_GRAM_SIZE};
//!
//! let input = b"hello world";
//! let grams = collect_sparse_grams(input);
//! assert!(grams.len() > input.len() - 1);
//! for gram in &grams {
//!     assert!(gram.len() >= 2);
//!     assert!(gram.len() <= MAX_SPARSE_GRAM_SIZE);
//! }
//! ```

mod case;
mod extract;
mod ngram;
mod query;
mod table;
#[cfg(test)]
mod test_util;

pub use case::{GramCase, GramSpelling, QueryCase, index_fold_bytes, is_cased};
pub use ngram::NGram;
pub use query::QueryGrams;
pub use table::bigram_priority;

/// Re-export of the index-folding used internally by [`QueryGrams::append_char`], so callers that
/// buffer already-folded bytes (and feed them via [`QueryGrams::append_byte`]) fold identically.
pub use casefold::index_fold_char;

/// Maximum length (in bytes) of a sparse n-gram.
pub const MAX_SPARSE_GRAM_SIZE: usize = 8;

pub use extract::{
    collect_sparse_grams, collect_sparse_grams_deque, collect_sparse_grams_folded,
    collect_sparse_grams_folded_premix, collect_sparse_grams_scan, max_sparse_grams,
};
