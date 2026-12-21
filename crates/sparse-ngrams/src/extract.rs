//! Core sparse n-gram extraction algorithm.

use crate::MAX_SPARSE_GRAM_SIZE;
use crate::case::{
    GramSpelling, char_info, decode_char, fold_ascii, is_letter, is_upper, push_bit, window_bits,
};
use crate::ngram::NGram;
use crate::table::{bigram_h, bigram_priority_rolling};

/// Returns the maximum number of sparse n-grams that can be produced from
/// `content_len` bytes of input. Use this to reserve capacity for the output (e.g. a `Vec` the
/// emit closure pushes into, or a pre-sized slice it writes).
#[inline]
pub const fn max_sparse_grams(content_len: usize) -> usize {
    if content_len < 2 {
        0
    } else {
        (content_len - 1) * 3
    }
}

/// Builds the `len`-byte gram ending at the current position from the rolling `window` (newest byte
/// in the low byte). The gram is the `len` low bytes of `window`; shifting them into the
/// most-significant bytes gives the big-endian layout [`NGram::from_window`] consumes.
#[inline]
fn window_to_gram(window: u64, len: usize) -> NGram {
    debug_assert!(len <= MAX_SPARSE_GRAM_SIZE);
    NGram::from_window(window << ((MAX_SPARSE_GRAM_SIZE - len) * 8), len)
}

/// Collect all sparse n-grams from the input byte slice into a new [`Vec`].
///
/// Convenience wrapper over [`collect_sparse_grams_deque`]. For custom output — streaming into a
/// search index, deduplicating, or filtering without building an intermediate `Vec` — call
/// [`collect_sparse_grams_deque`] or [`collect_sparse_grams_scan`] directly with your own closure.
pub fn collect_sparse_grams(content: &[u8]) -> Vec<NGram> {
    // Reserve the exact worst case up front and have the emit closure write straight into the
    // uninitialized spare capacity, then fix up the length once at the end. This avoids both the
    // per-gram `push` bookkeeping (capacity check + length bump) and the `truncate`/default-fill of
    // a pre-sized `vec![_; max]`.
    let mut out = Vec::with_capacity(max_sparse_grams(content.len()));
    let spare = out.spare_capacity_mut();
    let mut w = 0;
    collect_sparse_grams_deque(content, |gram, _idx| {
        spare[w].write(gram);
        w += 1;
    });
    // SAFETY: `collect_sparse_grams_deque` emits at most `max_sparse_grams(content.len())` grams —
    // exactly the capacity reserved above — so every write above landed within `spare`, and the
    // first `w` elements of the allocation are now initialized.
    unsafe { out.set_len(w) };
    out
}

/// Monotone-deque extraction, with the deque held in fixed ring buffers. Calls `emit` once for
/// every sparse n-gram, in emission order (all bigrams, plus algorithmically selected longer
/// grams), as `(gram, idx)` where `idx` is the position of the character just after `gram` in
/// `content`.
/// `emit` decides what to do with each gram — push it into a `Vec`, write it into a pre-sized
/// slice, feed it straight into an index, etc. — so no output buffer needs to be sized or
/// allocated up front.
///
/// The boundary candidates form a monotone run, kept in fixed `[_; MAX_SPARSE_GRAM_SIZE]` ring
/// buffers addressed by a single running depth `tail` — there is no head. Rather than dropping the
/// oldest candidate up front, the walk-back simply stops at the first candidate too far back to
/// form a gram of at most `MAX_SPARSE_GRAM_SIZE` bytes; out-of-window candidates are never read and
/// get overwritten by later pushes (the live window spans fewer than `MAX_SPARSE_GRAM_SIZE`
/// candidates, so the ring never loses one it still needs).
///
/// A rolling `u64` holds the last 8 bytes of `content` (newest byte in the low byte). A gram is at
/// most [`MAX_SPARSE_GRAM_SIZE`] bytes and always ends at the current index, so it is exactly the
/// `len` low bytes of the window; `window_to_gram` shifts those up to build it straight from
/// registers, without re-slicing `content`.
///
/// ```
/// use sparse_ngrams::{collect_sparse_grams_deque, NGram};
///
/// let mut count = 0;
/// collect_sparse_grams_deque(b"hello world", |_gram: NGram, _idx| count += 1);
/// assert!(count > 0);
/// ```
pub fn collect_sparse_grams_deque(content: &[u8], mut emit: impl FnMut(NGram, u32)) {
    let n = content.len();
    if n < 2 {
        return;
    }
    const MASK: usize = MAX_SPARSE_GRAM_SIZE - 1;
    // Sentinel index for empty ring slots. It is chosen so the "too-large gram" test in the
    // walk-back (`idx - begin + 1 >= MAX_SPARSE_GRAM_SIZE`) fires for it at every `idx >= 1` — the
    // subtraction wraps to `idx + MAX_SPARSE_GRAM_SIZE + 1` — so the walk terminates at the bottom
    // of the stack purely from the stored values, with no separate emptiness check.
    const EMPTY: u32 = 0u32.wrapping_sub(MAX_SPARSE_GRAM_SIZE as u32);
    // Monotone deque of boundary candidates (position index + priority), strictly increasing in
    // both, held in fixed ring buffers. Only `tail` (the running stack depth) is tracked; a
    // candidate at depth `d` lives in slot `d & MASK`. The live window never spans
    // `MAX_SPARSE_GRAM_SIZE` candidates, so overwriting slot `tail & MASK` only clobbers an
    // out-of-window entry that the walk-back below never reaches.
    let mut idx_buf = [EMPTY; MAX_SPARSE_GRAM_SIZE];
    let mut val_buf = [0u32; MAX_SPARSE_GRAM_SIZE];
    let mut tail = 0usize;

    // The rolling window starts with the first byte; each loop iteration shifts in `content[idx]`.
    let mut window = content[0] as u64;
    // `BIGRAM_H` of the most recent byte, carried between positions so consecutive bigrams (which
    // overlap by one byte) only load one new H value each. Seeded with the first byte's H.
    let mut h = bigram_h(content[0]);

    for idx in 1..n as u32 {
        window = (window << 8) | content[idx as usize] as u64;
        // The bigram for this position is the low two bytes of the rolling window. `h` is the H
        // value of its first byte, carried over from the previous position; `h_b` feeds the next.
        let (value, h_b) = bigram_priority_rolling((window >> 8) as u8, window as u8, h);
        h = h_b;

        // The bigram (length 2) is always emitted.
        emit(window_to_gram(window, 2), idx + 1);

        // Walk back over the candidates from the tail, emitting one gram each. Stop at the first
        // candidate too far back to form a gram of at most `MAX_SPARSE_GRAM_SIZE` bytes (this
        // replaces the front-drop and, via the `EMPTY` sentinel, also terminates at the stack
        // bottom), or one whose priority is < the current bigram's (it stays as the new left
        // boundary). Equal-or-larger priorities are dropped, and the current position overwrites
        // the first dropped slot.
        let mut t = tail;
        loop {
            let slot = t.wrapping_sub(1) & MASK;
            let begin = idx_buf[slot];
            if idx.wrapping_sub(begin) + 1 >= MAX_SPARSE_GRAM_SIZE as u32 {
                break;
            }
            emit(
                window_to_gram(window, (idx.wrapping_sub(begin) + 2) as usize),
                idx + 1,
            );
            let bval = val_buf[slot];
            if bval < value {
                break;
            }
            t -= 1;
            if bval == value {
                break;
            }
        }

        // Push the current position by overwriting the first dropped (or next free) slot.
        idx_buf[t & MASK] = idx;
        val_buf[t & MASK] = value;
        tail = t + 1;
    }
}

/// Like [`collect_sparse_grams_deque`] applied to the index-folded `content`, but reads the original
/// text and reports the spelling of every gram.
///
/// `content` is folded to one byte per character as described by [`index_fold_bytes`](crate::index_fold_bytes) (ASCII
/// lowercased, other characters by [`index_fold_char`](crate::index_fold_char), bytes that are not
/// valid UTF-8 are caseless characters of their own) and the grams are taken over that folded
/// stream: `emit(gram, end, end_byte, spelling)` is called for exactly the grams, in exactly the
/// order and with exactly the `gram` and `end` that
/// `collect_sparse_grams_deque(&index_fold_bytes(content), ..)` produces. A gram has at most
/// [`MAX_SPARSE_GRAM_SIZE`] characters and never cuts one. For a `&str` pass `s.as_bytes()`.
///
/// * `end` is the position just after the gram in the *folded stream*, i.e. counted in characters.
/// * `end_byte` is the offset in `content` just after the last character of the gram.
/// * `spelling` describes this occurrence (see [`GramSpelling`]): one bit per character of the gram,
///   `upper` is the case pattern.
///
/// For ASCII text this is the plain ASCII-lowercased extraction (`end == end_byte`). It is a
/// single pass: the text is folded on the fly and the case masks of every gram come from rolling
/// bit windows, so no folded copy of `content` is needed and the grams don't have to be re-scanned
/// for their case.
///
/// ```
/// use sparse_ngrams::{collect_sparse_grams_folded, GramSpelling, NGram};
///
/// let mut grams = Vec::new();
/// collect_sparse_grams_folded("aBé".as_bytes(), |gram: NGram, end, end_byte, case: GramSpelling| {
///     grams.push((gram, end, end_byte, case.upper));
/// });
/// assert_eq!(grams[0], (NGram::from_bytes(b"ab"), 2, 2, 0b10));
/// assert_eq!(grams[1], (NGram::from_bytes(&[b'b', 0xE9]), 3, 4, 0b01));
/// ```
pub fn collect_sparse_grams_folded(
    content: &[u8],
    mut emit: impl FnMut(NGram, u32, u32, GramSpelling),
) {
    folded_core(content, |key, end, end_byte, case| {
        emit(NGram::from_premix_key(key), end, end_byte, case)
    });
}

/// [`collect_sparse_grams_folded`] that reports every gram as its *premix key* instead of an
/// [`NGram`]: `emit(key, end, end_byte, spelling)` with `key` such that
/// [`NGram::from_premix_key(key)`](NGram::from_premix_key) is the gram.
///
/// Two grams have the same premix key exactly when they are equal, so a caller that
/// deduplicates grams (for example with a hash set before sorting, since typical text repeats most
/// of its grams) can do so on the keys and only turn the distinct ones into [`NGram`]s, skipping
/// the final mix for all repeated occurrences. Everything else is as in
/// [`collect_sparse_grams_folded`].
pub fn collect_sparse_grams_folded_premix(
    content: &[u8],
    emit: impl FnMut(u32, u32, u32, GramSpelling),
) {
    folded_core(content, emit);
}

/// The next character of `content` at `pos`: `(folded byte, letter, upper, byte length)`.
#[inline(always)]
fn next_char(content: &[u8], pos: usize) -> (u8, u8, u8, usize) {
    let byte = content[pos];
    if byte < 0x80 {
        let folded = fold_ascii(byte);
        (folded, is_letter(folded), is_upper(byte), 1)
    } else {
        next_non_ascii_char(content, pos)
    }
}

#[inline(never)]
fn next_non_ascii_char(content: &[u8], pos: usize) -> (u8, u8, u8, usize) {
    match decode_char(content, pos) {
        Some((c, len)) => {
            let (folded, letter, upper) = char_info(c);
            (folded, u8::from(letter), u8::from(upper), len)
        }
        // Not a valid character: one caseless character of its own.
        None => (0x80 | content[pos], 0, 0, 1),
    }
}

/// The extraction behind [`collect_sparse_grams_folded`]; `emit` receives the premix key of the
/// gram (see `NGram::premix_key_from_window`).
#[inline(always)]
fn folded_core(content: &[u8], mut emit: impl FnMut(u32, u32, u32, GramSpelling)) {
    if content.is_empty() {
        return;
    }
    const MASK: usize = MAX_SPARSE_GRAM_SIZE - 1;
    const EMPTY: u32 = 0u32.wrapping_sub(MAX_SPARSE_GRAM_SIZE as u32);
    let mut idx_buf = [EMPTY; MAX_SPARSE_GRAM_SIZE];
    let mut val_buf = [0u32; MAX_SPARSE_GRAM_SIZE];
    let mut tail = 0usize;

    let (first, letter, upper_bit, mut pos) = next_char(content, 0);
    let mut window = first as u64;
    let mut upper = push_bit(0, upper_bit);
    let mut letters = push_bit(0, letter);
    let mut h = bigram_h(first);

    // Spelling of the `len` newest characters: the bit windows hold the newest character in bit 7,
    // so the gram's first character lands in bit 0.
    let case_of = |upper: u8, letters: u8, len: usize| {
        let upper = window_bits(upper, len, 0);
        let letters = window_bits(letters, len, 0);
        GramSpelling { letters, upper }
    };

    // `idx` is the index of the current character in the folded stream.
    let mut idx = 0u32;
    while pos < content.len() {
        idx += 1;
        let (folded, letter, upper_bit, len) = next_char(content, pos);
        pos += len;
        let end_byte = pos as u32;
        window = (window << 8) | folded as u64;
        upper = push_bit(upper, upper_bit);
        letters = push_bit(letters, letter);
        let (value, h_b) = bigram_priority_rolling((window >> 8) as u8, folded, h);
        h = h_b;

        emit(
            NGram::premix_key_from_window(window << ((MAX_SPARSE_GRAM_SIZE - 2) * 8), 2),
            idx + 1,
            end_byte,
            case_of(upper, letters, 2),
        );

        let mut t = tail;
        loop {
            let slot = t.wrapping_sub(1) & MASK;
            let begin = idx_buf[slot];
            if idx.wrapping_sub(begin) + 1 >= MAX_SPARSE_GRAM_SIZE as u32 {
                break;
            }
            let len = (idx.wrapping_sub(begin) + 2) as usize;
            emit(
                NGram::premix_key_from_window(window << ((MAX_SPARSE_GRAM_SIZE - len) * 8), len),
                idx + 1,
                end_byte,
                case_of(upper, letters, len),
            );
            let bval = val_buf[slot];
            if bval < value {
                break;
            }
            t -= 1;
            if bval == value {
                break;
            }
        }

        idx_buf[t & MASK] = idx;
        val_buf[t & MASK] = value;
        tail = t + 1;
    }
}

/// Queue-free scan-based extraction. Calls `emit` once for every sparse n-gram, in the same order
/// as [`collect_sparse_grams_deque`], as `(gram, idx)` where `idx` is the position of the character
/// just after `gram` in `content`.
///
/// Produces identical output (same order) as [`collect_sparse_grams_deque`]: the boundary
/// candidates are exactly the positions where a backward scan hits a new suffix minimum, so a
/// fixed-size ring of recent priorities replaces the monotone deque.
pub fn collect_sparse_grams_scan(content: &[u8], mut emit: impl FnMut(NGram, u32)) {
    let n = content.len();
    if n < 2 {
        return;
    }

    const MASK: usize = MAX_SPARSE_GRAM_SIZE - 1;
    let mut window = content[0] as u64;
    let mut h = bigram_h(content[0]);
    // Ring buffer of the most recent bigram priorities, indexed by `idx & MASK`.
    let mut priorities = [0u32; MAX_SPARSE_GRAM_SIZE];
    for idx in 1..n as u32 {
        window = (window << 8) | content[idx as usize] as u64;
        let (v1, h_b) = bigram_priority_rolling((window >> 8) as u8, window as u8, h);
        h = h_b;
        priorities[idx as usize & MASK] = v1;

        // The bigram (length 2) is always emitted.
        emit(window_to_gram(window, 2), idx + 1);

        // Scan backwards, tracking the minimum interior priority seen so far. Each new strict
        // minimum is a boundary candidate; emit its gram while the right boundary `v1` is strictly
        // below the interior minimum, then stop.
        let mut running_min = u32::MAX;
        for d in 1..=(MAX_SPARSE_GRAM_SIZE as u32 - 2) {
            if d >= idx {
                break;
            }
            let v_p = priorities[(idx - d) as usize & MASK];
            if v_p < running_min {
                if running_min <= v1 {
                    break;
                }
                let len = d as usize + 2;
                emit(window_to_gram(window, len), idx + 1);
                running_min = v_p;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::bigram_priority;
    use crate::test_util::Rng64;
    use std::collections::HashSet;

    fn collect_to_vec(run: impl FnOnce(&mut dyn FnMut(NGram, u32))) -> Vec<NGram> {
        let mut out = Vec::new();
        run(&mut |gram, _idx| out.push(gram));
        out
    }

    /// Brute-force reference implementation.
    ///
    /// Enumerates all substrings of length 2..=MAX_SPARSE_GRAM_SIZE and emits those where both the
    /// left and right boundary bigram priorities are strictly less than every interior priority.
    /// All bigrams (len=2) are always emitted.
    fn brute_force_sparse_grams(content: &[u8]) -> HashSet<NGram> {
        let n = content.len();
        let mut result = HashSet::new();
        if n < 2 {
            return result;
        }
        // All bigrams.
        for i in 0..n - 1 {
            result.insert(NGram::from_bytes(&content[i..i + 2]));
        }
        // Longer grams: length 3..=MAX_SPARSE_GRAM_SIZE.
        for len in 3..=MAX_SPARSE_GRAM_SIZE {
            for start in 0..=n.saturating_sub(len) {
                if start + len > n {
                    break;
                }
                let left = bigram_priority(content[start], content[start + 1]);
                let right = bigram_priority(content[start + len - 2], content[start + len - 1]);
                // Interior bigrams: (start+1,start+2), ..., (start+len-3,start+len-2).
                let mut min_interior = u32::MAX;
                for k in 1..len - 2 {
                    let p = bigram_priority(content[start + k], content[start + k + 1]);
                    min_interior = min_interior.min(p);
                }
                if left < min_interior && right < min_interior {
                    result.insert(NGram::from_bytes(&content[start..start + len]));
                }
            }
        }
        result
    }

    #[test]
    fn test_empty_input() {
        assert!(collect_sparse_grams(b"").is_empty());
    }

    #[test]
    fn test_single_byte() {
        assert!(collect_sparse_grams(b"a").is_empty());
    }

    #[test]
    fn test_two_bytes() {
        let grams = collect_sparse_grams(b"ab");
        assert_eq!(grams.len(), 1);
        assert_eq!(grams[0], NGram::from_bytes(b"ab"));
    }

    #[test]
    fn test_three_bytes() {
        let grams = collect_sparse_grams(b"abc");
        assert!(grams.len() >= 2);
        assert_eq!(grams[0], NGram::from_bytes(b"ab"));
        assert_eq!(grams[1], NGram::from_bytes(b"bc"));
    }

    #[test]
    fn test_gram_lengths_bounded() {
        let input = b"self.reset_states(the_quick_brown_fox_jumps";
        let grams = collect_sparse_grams(input);
        for gram in &grams {
            assert!(gram.len() >= 2, "gram too short: {gram:?}");
            assert!(
                gram.len() <= MAX_SPARSE_GRAM_SIZE,
                "gram too long: {gram:?}"
            );
        }
    }

    #[test]
    fn test_produces_longer_grams() {
        let grams = collect_sparse_grams(b"self.reset_states(");
        assert!(grams.iter().any(|g| g.len() > 2));
    }

    #[test]
    fn test_max_gram_size_boundary() {
        let grams = collect_sparse_grams(b"abcdefgh");
        for gram in &grams {
            assert!(gram.len() <= MAX_SPARSE_GRAM_SIZE);
        }
    }

    #[test]
    fn test_repeated_bytes() {
        let grams = collect_sparse_grams(b"aaaaaaaaaa");
        assert!(grams.iter().filter(|g| g.len() == 2).count() >= 9);
    }

    #[test]
    fn test_gram_count_scales_linearly() {
        let input: Vec<u8> = (0..1000).map(|i| (i % 256) as u8).collect();
        let grams = collect_sparse_grams(&input);
        assert!(grams.len() >= input.len() - 1);
        assert!(grams.len() <= input.len() * 3);
    }

    // -- Equivalence: scan vs deque --

    #[test]
    fn test_scan_equivalence_small() {
        for input in [b"" as &[u8], b"x", b"ab", b"abc", b"abcdefgh", b"abcdefghi"] {
            assert_eq!(
                collect_to_vec(|emit| collect_sparse_grams_deque(input, emit)),
                collect_to_vec(|emit| collect_sparse_grams_scan(input, emit)),
                "mismatch on {:?}",
                std::str::from_utf8(input).unwrap_or("?")
            );
        }
    }

    #[test]
    fn test_scan_equivalence_hello_world() {
        let input = b"hello world";
        assert_eq!(
            collect_to_vec(|emit| collect_sparse_grams_deque(input, emit)),
            collect_to_vec(|emit| collect_sparse_grams_scan(input, emit)),
        );
    }

    #[test]
    fn test_scan_equivalence_large() {
        let input: Vec<u8> = (0..1000).map(|i| (i % 256) as u8).collect();
        assert_eq!(
            collect_to_vec(|emit| collect_sparse_grams_deque(&input, emit)),
            collect_to_vec(|emit| collect_sparse_grams_scan(&input, emit)),
        );
    }

    #[test]
    fn test_scan_equivalence_source_code() {
        let input = include_bytes!("extract.rs");
        assert_eq!(
            collect_to_vec(|emit| collect_sparse_grams_deque(input, emit)),
            collect_to_vec(|emit| collect_sparse_grams_scan(input, emit)),
        );
    }

    // -- Folded extraction --

    /// One character of the original text: `(folded byte, letter, upper, end offset in bytes)`,
    /// decoded the naive way (the longest valid UTF-8 prefix, else a lone invalid byte).
    fn naive_chars(original: &[u8]) -> Vec<(u8, bool, bool, usize)> {
        let mut chars = Vec::new();
        let mut pos = 0;
        while pos < original.len() {
            let window = &original[pos..(pos + 4).min(original.len())];
            let valid = match std::str::from_utf8(window) {
                Ok(valid) => valid,
                Err(error) => std::str::from_utf8(&window[..error.valid_up_to()]).unwrap(),
            };
            if let Some(c) = valid.chars().next() {
                pos += c.len_utf8();
                let upper = casefold::simple_fold_char(c) != c;
                chars.push((casefold::index_fold_char(c), crate::is_cased(c), upper, pos));
            } else {
                chars.push((0x80 | original[pos], false, false, pos + 1));
                pos += 1;
            }
        }
        chars
    }

    type Folded = Vec<(NGram, u32, u32, GramSpelling)>;

    /// Fold a copy, extract with the plain algorithm and recompute the case of every gram's span.
    fn folded_reference(original: &[u8]) -> Folded {
        let chars = naive_chars(original);
        let folded: Vec<u8> = chars.iter().map(|c| c.0).collect();
        assert_eq!(folded, crate::index_fold_bytes(original));
        let mut grams = Vec::new();
        collect_sparse_grams_deque(&folded, |gram, end| {
            let span = &chars[end as usize - gram.len()..end as usize];
            let mut case = GramSpelling::default();
            for (at, &(_, letter, upper, _)) in span.iter().enumerate() {
                case.letters |= u8::from(letter) << at;
                case.upper |= u8::from(upper) << at;
            }
            grams.push((gram, end, span[span.len() - 1].3 as u32, case));
        });
        grams
    }

    fn folded_grams(original: &[u8]) -> Folded {
        let mut grams = Vec::new();
        collect_sparse_grams_folded(original, |gram, end, end_byte, case| {
            grams.push((gram, end, end_byte, case))
        });
        grams
    }

    /// Pieces of random text: ASCII of both cases and the bytes next to the letter ranges, letters
    /// with case of several scripts (also outside the BMP), characters whose fold is special,
    /// caseless characters and invalid or truncated UTF-8.
    const PIECES: &[&[u8]] = &[
        b"a",
        b"A",
        b"b",
        b"B",
        b"k",
        b"K",
        b"z",
        b"Z",
        b"@",
        b"[",
        b"`",
        b"{",
        b"_",
        b" ",
        b"1",
        "é".as_bytes(),
        "É".as_bytes(),
        "Σ".as_bytes(),
        "σ".as_bytes(),
        "ς".as_bytes(),
        "Д".as_bytes(),
        "д".as_bytes(),
        "\u{400}".as_bytes(),
        "\u{450}".as_bytes(),
        "Ա".as_bytes(),
        "ա".as_bytes(),
        "ǅ".as_bytes(),
        "ß".as_bytes(),
        "ẞ".as_bytes(),
        "İ".as_bytes(),
        "ı".as_bytes(),
        "\u{212A}".as_bytes(),
        "中".as_bytes(),
        "😀".as_bytes(),
        "\u{10400}".as_bytes(),
        "\u{10428}".as_bytes(),
        b"\x80",
        b"\xFF",
        b"\xC0\xAF",
        b"\xE2\x82",
        b"\xC3",
        b"\xF0\x9F",
        b"\xED\xA0\x80",
    ];

    fn random_text(rng: &mut Rng64, pieces: usize, valid_only: bool) -> Vec<u8> {
        let mut text = Vec::new();
        while text.len() < pieces {
            let piece = PIECES[rng.gen_range(PIECES.len())];
            if !valid_only || std::str::from_utf8(piece).is_ok() {
                text.extend_from_slice(piece);
            }
        }
        text
    }

    #[test]
    fn test_folded_equals_deque_on_folded_input_with_recomputed_case() {
        let mut rng = Rng64::new(0x1234_5678);
        for len in (0..40).chain([100, 257, 1000, 4096]) {
            for round in 0..16 {
                let text = random_text(&mut rng, len, round % 2 == 0);
                assert_eq!(folded_grams(&text), folded_reference(&text), "{text:?}");
            }
        }
    }

    #[test]
    fn test_folded_on_ascii_is_the_lowercased_extraction() {
        let mut rng = Rng64::new(0xA5C1);
        for len in (0..40).chain([100, 257, 1000, 4096]) {
            const ALPHABET: &[u8] = b"aAbBzZkKmM09_ -{}();\n\t=*\"'#<>@[`{";
            let text: Vec<u8> = (0..len)
                .map(|_| ALPHABET[rng.gen_range(ALPHABET.len())])
                .collect();
            let mut expected = Vec::new();
            collect_sparse_grams_deque(&text.to_ascii_lowercase(), |gram, end| {
                expected.push((gram, end, end))
            });
            let actual: Vec<_> = folded_grams(&text)
                .into_iter()
                .map(|(gram, end, end_byte, _)| (gram, end, end_byte))
                .collect();
            assert_eq!(actual, expected, "{text:?}");
            assert_eq!(folded_grams(&text), folded_reference(&text), "{text:?}");
        }
    }

    #[test]
    fn test_folded_on_arbitrary_bytes() {
        let mut rng = Rng64::new(0xBEEF);
        for len in [2, 3, 7, 8, 9, 64, 500] {
            let text: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
            assert_eq!(folded_grams(&text), folded_reference(&text), "{text:?}");
        }
    }

    #[test]
    fn test_folded_on_source_code() {
        // The source contains non-ASCII characters (`É`, `é`, ...) in comments and strings.
        let input = include_bytes!("extract.rs");
        assert_eq!(folded_grams(input), folded_reference(input));
        let upper: Vec<u8> = String::from_utf8_lossy(input).to_uppercase().into_bytes();
        assert_eq!(folded_grams(&upper), folded_reference(&upper));
    }

    #[test]
    fn test_folded_reports_the_case_pattern_and_letters() {
        let grams = folded_grams(b"aBc_D");
        let (gram, end, end_byte, case) = grams[0];
        assert_eq!((gram, end, end_byte), (NGram::from_bytes(b"ab"), 2, 2));
        assert_eq!(
            case,
            GramSpelling {
                letters: 0b11,
                upper: 0b10
            }
        );
        // `_` is not a letter, `D` is an uppercase letter in position 1.
        let (gram, _, _, case) = grams.iter().rev().find(|g| g.0.len() == 2).unwrap();
        assert_eq!(*gram, NGram::from_bytes(b"_d"));
        assert_eq!((case.letters, case.upper), (0b10, 0b10));
    }

    #[test]
    fn test_folded_merges_spellings_and_reports_their_case() {
        // Same keys and ends for every spelling, the masks tell them apart.
        for (lower, upper) in [
            ("xéx", "xÉx"),
            ("xσx", "xΣx"),
            ("xдx", "xДx"),
            ("xßx", "xẞx"),
        ] {
            let (lower, upper) = (
                folded_grams(lower.as_bytes()),
                folded_grams(upper.as_bytes()),
            );
            let keys = |grams: &Folded| grams.iter().map(|g| (g.0, g.1)).collect::<Vec<_>>();
            assert_eq!(keys(&lower), keys(&upper), "{lower:?}");
            // `x?` is the first bigram: the middle character is bit 1.
            assert_eq!(
                lower[0].3,
                GramSpelling {
                    letters: 0b11,
                    upper: 0b00
                }
            );
            assert_eq!(
                upper[0].3,
                GramSpelling {
                    letters: 0b11,
                    upper: 0b10
                }
            );
            // Every gram that contains the letter reports it, with the same position of the bit.
            assert!(lower.iter().all(|g| g.3.upper == 0));
            assert!(upper.iter().all(|g| g.3.upper != 0 || g.3.letters == 0b01));
        }
        // The final sigma is an uppercase form of sigma, the Kelvin sign is an uppercase letter
        // with a key that differs from `k`, `İ` has no case.
        assert_eq!(
            folded_grams("xς".as_bytes())[0].3,
            GramSpelling {
                letters: 0b11,
                upper: 0b10
            }
        );
        let kelvin = folded_grams("x\u{212A}".as_bytes());
        assert_eq!(
            kelvin[0].3,
            GramSpelling {
                letters: 0b11,
                upper: 0b10
            }
        );
        assert_ne!(kelvin[0].0, folded_grams(b"xk")[0].0);
        assert_eq!(
            folded_grams("xİ".as_bytes())[0].3,
            GramSpelling {
                letters: 0b01,
                upper: 0
            }
        );
    }

    #[test]
    fn test_folded_reports_character_and_byte_ends() {
        // a(1) é(2) 中(3) 😀(4) b(1): characters end at 1..=5, bytes at 1, 3, 6, 10, 11.
        let grams = folded_grams("aé中😀b".as_bytes());
        let ends: Vec<_> = grams
            .iter()
            .filter(|g| g.0.len() == 2)
            .map(|g| (g.1, g.2))
            .collect();
        assert_eq!(ends, [(2, 3), (3, 6), (4, 10), (5, 11)]);
    }

    #[test]
    fn test_folded_treats_invalid_bytes_as_caseless_characters() {
        // `A`, a stray continuation byte, a truncated sequence and `é`: five characters.
        let text = b"A\x80\xE2\x82\xC3\xA9";
        let grams = folded_grams(text);
        assert_eq!(folded_grams(text), folded_reference(text));
        assert_eq!(grams[0].0, NGram::from_bytes(&[b'a', 0x80]));
        assert_eq!(
            grams[0].3,
            GramSpelling {
                letters: 0b01,
                upper: 0b01
            }
        );
        let last = grams.iter().rev().find(|g| g.0.len() == 2).unwrap();
        assert_eq!((last.1, last.2), (5, 6));
        assert_eq!(
            last.3,
            GramSpelling {
                letters: 0b10,
                upper: 0
            }
        );
        // Invalid bytes are never letters, whatever they look like.
        assert!(
            folded_grams(b"\xFF\xFE\xC0\xC1")
                .iter()
                .all(|g| g.3.letters == 0)
        );
    }

    #[test]
    fn test_folded_premix_keys_are_the_grams_before_the_final_mix() {
        let mut rng = Rng64::new(0x9E37);
        let text = random_text(&mut rng, 3000, false);
        let mut premix = Vec::new();
        collect_sparse_grams_folded_premix(&text, |key, end, end_byte, case| {
            premix.push((key, end, end_byte, case))
        });
        let expected = folded_grams(&text);
        assert_eq!(premix.len(), expected.len());
        let mut keys = std::collections::HashMap::new();
        for ((key, end, end_byte, case), (gram, e_end, e_end_byte, e_case)) in
            premix.into_iter().zip(expected)
        {
            assert_eq!(NGram::from_premix_key(key), gram);
            assert_eq!((end, end_byte, case), (e_end, e_end_byte, e_case));
            // Equal premix keys are equal grams and vice versa.
            assert_eq!(*keys.entry(key).or_insert(gram), gram);
        }
        let distinct_grams: HashSet<_> = keys.values().collect();
        assert_eq!(distinct_grams.len(), keys.len());
    }

    #[test]
    fn test_folded_short_inputs_are_empty() {
        assert!(folded_grams(b"").is_empty());
        assert!(folded_grams(b"A").is_empty());
        assert!(folded_grams("É".as_bytes()).is_empty());
        assert_eq!(folded_grams("éa".as_bytes()).len(), 1);
    }

    // -- Brute-force equivalence --

    fn assert_matches_brute_force(input: &[u8]) {
        let grams = collect_sparse_grams(input);
        let actual: HashSet<NGram> = grams.into_iter().collect();
        let expected = brute_force_sparse_grams(input);
        let only_actual: Vec<_> = actual.difference(&expected).collect();
        let only_expected: Vec<_> = expected.difference(&actual).collect();
        if !only_actual.is_empty() || !only_expected.is_empty() {
            panic!(
                "mismatch on input len={}\n  only in algorithm: {:?}\n  only in brute force: {:?}",
                input.len(),
                only_actual,
                only_expected
            );
        }
    }

    #[test]
    fn test_brute_force_small() {
        for input in [
            b"" as &[u8],
            b"x",
            b"ab",
            b"abc",
            b"abcd",
            b"abcdefgh",
            b"abcdefghi",
        ] {
            assert_matches_brute_force(input);
        }
    }

    #[test]
    fn test_brute_force_hello_world() {
        assert_matches_brute_force(b"hello world");
    }

    #[test]
    fn test_brute_force_repeated() {
        assert_matches_brute_force(b"aaaaaaaaaa");
    }

    #[test]
    fn test_brute_force_code_snippet() {
        assert_matches_brute_force(b"self.reset_states(the_quick_brown_fox_jumps");
    }

    #[test]
    fn test_brute_force_tie_break() {
        // Repeated bigrams create exact ties between an interior priority and a boundary; this
        // exercises the both-strict `max(L, R) < interior` rule where deque, scan and brute force
        // must agree (a gram whose right boundary only ties the smallest interior priority is
        // dropped as redundant).
        assert_matches_brute_force(b"ababababab");
        assert_matches_brute_force(b"the the the the");
        assert_matches_brute_force(b"a.b.a.b.a.b.");
    }

    #[test]
    fn test_brute_force_diverse() {
        let input: Vec<u8> = (0..200).map(|i| (i % 256) as u8).collect();
        assert_matches_brute_force(&input);
    }

    #[test]
    fn test_brute_force_long_ascending() {
        // Long ascending ASCII runs create monotone priority stretches that grow the deque's
        // `tail` counter far beyond the ring size, exercising the `EMPTY` sentinel that lets the
        // walk-back terminate at the stack bottom without a `t > 0` check. Also runs a scan/deque
        // cross-check on the same input.
        let input: Vec<u8> = (0..3000u32).map(|i| 33 + (i % 90) as u8).collect();
        assert_matches_brute_force(&input);
        assert_eq!(
            collect_to_vec(|emit| collect_sparse_grams_deque(&input, emit)),
            collect_to_vec(|emit| collect_sparse_grams_scan(&input, emit)),
        );
    }

    #[test]
    fn test_brute_force_source_code() {
        let input = include_bytes!("extract.rs");
        assert_matches_brute_force(input);
    }
}
