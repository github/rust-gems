//! Core sparse n-gram extraction algorithm.

use crate::MAX_SPARSE_GRAM_SIZE;
use crate::case::{GramSpelling, fold_ascii, is_letter, is_upper, window_bits};
use crate::ngram::NGram;
use crate::table::{bigram_h, bigram_priority_rolling};
use crate::unicode::{NOT_LOWER, canonical_cp, decode, encode, entry as unicode_entry};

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

/// Like [`collect_sparse_grams_deque`] applied to the *canonicalized* `content`, but reads the
/// original bytes and reports the spelling of every gram.
///
/// # Canonical text
///
/// `content` is read as UTF-8 and every character that has case partners (same Unicode simple
/// case fold) is replaced by the canonical member of its class: the member with the shortest UTF-8
/// encoding, preferring the lowercase form (see [`canonical_char`](crate::canonical_char)). ASCII
/// `A-Z` becomes `a-z`, `É` becomes `é`, the KELVIN SIGN becomes `k`, ... Bytes that are not part
/// of a valid UTF-8 sequence are kept as they are. The canonical text is never longer than
/// `content`.
///
/// # Output
///
/// Calls `emit(gram, end, case)` for exactly the grams, in exactly the order and with exactly the
/// `gram` that `collect_sparse_grams_deque(&canonical_content, ..)` produces. Grams are made of
/// bytes: a gram can start or end in the middle of a multibyte character.
///
/// * `end` is an offset into the **original** `content`: one past the last byte of the original
///   character that contributes the gram's last byte. A gram that ends in the middle of a
///   character reports the end of that whole character, so the grams of one character share an
///   `end`. For text whose characters keep their length when canonicalized (everything but the few
///   characters like the KELVIN SIGN or `ẞ`) it is also the offset into the canonical text.
/// * `case` is the [`GramSpelling`] of this occurrence: bit `i` describes byte `i` of the gram.
///   `letters` marks ASCII letters and the lead bytes of complete cased characters, `upper` the
///   letters that are not the lowercase form of their class; see the [`GramSpelling`] docs for the
///   precise rule, including grams that cut a character.
///
/// This is a single pass: the characters are canonicalized on the fly and the case masks of every
/// gram come from two rolling bit windows, so no canonical copy of `content` is needed and the
/// grams don't have to be re-scanned for their case. ASCII bytes take a short fast path.
///
/// ```
/// use sparse_ngrams::{collect_sparse_grams_folded, GramSpelling, NGram};
///
/// let mut grams = Vec::new();
/// collect_sparse_grams_folded(b"aBc", |gram: NGram, _end, case: GramSpelling| {
///     grams.push((gram, case.upper));
/// });
/// assert_eq!(grams[0], (NGram::from_bytes(b"ab"), 0b10));
/// assert_eq!(grams[1], (NGram::from_bytes(b"bc"), 0b01));
///
/// // `É` and `é` have the same canonical bytes `C3 A9`; the case pattern, on the lead byte, tells
/// // them apart.
/// let mut spellings = Vec::new();
/// for text in ["É", "é"] {
///     collect_sparse_grams_folded(text.as_bytes(), |gram, end, case| {
///         spellings.push((gram, end, case));
///     });
/// }
/// assert_eq!(spellings[0].0, spellings[1].0);
/// assert_eq!(spellings[0].2, GramSpelling { letters: 0b01, upper: 0b01 });
/// assert_eq!(spellings[1].2, GramSpelling { letters: 0b01, upper: 0b00 });
/// ```
pub fn collect_sparse_grams_folded(content: &[u8], mut emit: impl FnMut(NGram, u32, GramSpelling)) {
    folded_core(content, |key, idx, case| {
        emit(NGram::from_premix_key(key), idx, case)
    });
}

/// [`collect_sparse_grams_folded`] that reports every gram as its *premix key* instead of an
/// [`NGram`]: `emit(key, idx, case)` with `key` such that
/// [`NGram::from_premix_key(key)`](NGram::from_premix_key) is the gram.
///
/// Two grams have the same premix key exactly when they are equal, so a caller that
/// deduplicates grams (for example with a hash set before sorting, since typical text repeats most
/// of its grams) can do so on the keys and only turn the distinct ones into [`NGram`]s, skipping
/// the final mix for all repeated occurrences. Everything else is as in
/// [`collect_sparse_grams_folded`].
pub fn collect_sparse_grams_folded_premix(
    content: &[u8],
    emit: impl FnMut(u32, u32, GramSpelling),
) {
    folded_core(content, emit);
}

/// The extraction behind [`collect_sparse_grams_folded`]; `emit` receives the premix key of the
/// gram (see `NGram::premix_key_from_window`) and the end offset in `content`.
///
/// ASCII bytes are pushed inline. Everything else is classified out of line into the canonical
/// bytes of one character (or one stray byte) and pushed from a second site; keeping the number of
/// inlined `push` sites at two keeps the loop small for the ASCII case.
#[inline(always)]
fn folded_core(content: &[u8], emit: impl FnMut(u32, u32, GramSpelling)) {
    let mut folder = Folder::new(emit);
    let n = content.len();
    let mut at = 0;
    while at < n {
        let byte = content[at];
        if byte < 0x80 {
            let folded = fold_ascii(byte);
            folder.push(
                folded,
                is_letter(folded) << 7,
                is_upper(byte) << 7,
                at as u32 + 1,
            );
            at += 1;
        } else {
            let unit = Unit::classify(&content[at..]);
            at += unit.consumed;
            let end = at as u32;
            for (k, &byte) in unit.bytes[..unit.len].iter().enumerate() {
                // The case bits sit on the lead byte of the character, but only appear once its
                // last byte has been pushed: a gram that ends earlier cuts the character and must
                // not report it.
                let last = k + 1 == unit.len;
                folder.push(
                    byte,
                    if last { unit.letter } else { 0 },
                    if last { unit.upper } else { 0 },
                    end,
                );
            }
        }
    }
}

/// The canonical bytes of one non-ASCII character of the original, or of one byte that is not part
/// of a valid UTF-8 sequence (which is kept as it is and uncased).
struct Unit {
    bytes: [u8; 4],
    len: usize,
    /// Number of original bytes.
    consumed: usize,
    /// Bits to set in the letter and upper windows once the last byte is pushed (the lead byte of
    /// a cased character; `0` for uncased units).
    letter: u8,
    upper: u8,
}

impl Unit {
    /// Classifies the unit at the start of `rest`, which starts with a byte `>= 0x80`.
    #[inline(never)]
    fn classify(rest: &[u8]) -> Self {
        let Some((cp, consumed)) = decode(rest) else {
            return Self {
                bytes: [rest[0], 0, 0, 0],
                len: 1,
                consumed: 1,
                letter: 0,
                upper: 0,
            };
        };
        let entry = unicode_entry(cp);
        if entry == 0 {
            // No case partners: the character is its own canonical member.
            let mut bytes = [0; 4];
            bytes[..consumed].copy_from_slice(&rest[..consumed]);
            return Self {
                bytes,
                len: consumed,
                consumed,
                letter: 0,
                upper: 0,
            };
        }
        let (bytes, len) = encode(canonical_cp(cp, entry));
        let lead = 0x80 >> (len - 1);
        Self {
            bytes,
            len,
            consumed,
            letter: lead,
            upper: if entry & NOT_LOWER != 0 { lead } else { 0 },
        }
    }
}

/// The monotone-deque extraction of [`collect_sparse_grams_deque`] over the canonical bytes pushed
/// one at a time, plus the rolling case windows of the last 8 canonical bytes.
struct Folder<F> {
    emit: F,
    /// The last 8 canonical bytes, the newest in the low byte.
    window: u64,
    /// Bit windows (newest byte in bit 7, see `window_bits`): the letters among the last 8
    /// canonical bytes, and which of them are not the lowercase form.
    upper: u8,
    letters: u8,
    /// `BIGRAM_H` of the newest byte.
    h: u32,
    /// Number of canonical bytes pushed so far.
    pos: u32,
    tail: usize,
    idx_buf: [u32; MAX_SPARSE_GRAM_SIZE],
    val_buf: [u32; MAX_SPARSE_GRAM_SIZE],
}

impl<F: FnMut(u32, u32, GramSpelling)> Folder<F> {
    /// Sentinel index for empty ring slots, see [`collect_sparse_grams_deque`].
    const EMPTY: u32 = 0u32.wrapping_sub(MAX_SPARSE_GRAM_SIZE as u32);
    const MASK: usize = MAX_SPARSE_GRAM_SIZE - 1;

    fn new(emit: F) -> Self {
        Self {
            emit,
            window: 0,
            upper: 0,
            letters: 0,
            h: 0,
            pos: 0,
            tail: 0,
            idx_buf: [Self::EMPTY; MAX_SPARSE_GRAM_SIZE],
            val_buf: [0; MAX_SPARSE_GRAM_SIZE],
        }
    }

    /// Appends one canonical byte and emits the grams that end with it, each with `end`.
    ///
    /// `letter` and `upper` are the bits to set in the case windows for this byte and the ones
    /// before it, already positioned (the newest byte is bit 7, so the lead byte of a character
    /// whose last byte this is sits at bit `8 - len`).
    #[inline(always)]
    fn push(&mut self, byte: u8, letter: u8, upper: u8, end: u32) {
        let idx = self.pos;
        self.pos += 1;
        self.window = (self.window << 8) | byte as u64;
        self.upper = (self.upper >> 1) | upper;
        self.letters = (self.letters >> 1) | letter;
        if idx == 0 {
            self.h = bigram_h(byte);
            return;
        }
        let (value, h_b) = bigram_priority_rolling((self.window >> 8) as u8, byte, self.h);
        self.h = h_b;

        // Spelling of the `len` newest bytes: the gram's first byte lands in bit 0.
        let case_of = |upper: u8, letters: u8, len: usize| GramSpelling {
            letters: window_bits(letters, len, 0),
            upper: window_bits(upper, len, 0),
        };

        (self.emit)(
            NGram::premix_key_from_window(self.window << ((MAX_SPARSE_GRAM_SIZE - 2) * 8), 2),
            end,
            case_of(self.upper, self.letters, 2),
        );

        let mut t = self.tail;
        loop {
            let slot = t.wrapping_sub(1) & Self::MASK;
            let begin = self.idx_buf[slot];
            if idx.wrapping_sub(begin) + 1 >= MAX_SPARSE_GRAM_SIZE as u32 {
                break;
            }
            let len = (idx.wrapping_sub(begin) + 2) as usize;
            (self.emit)(
                NGram::premix_key_from_window(
                    self.window << ((MAX_SPARSE_GRAM_SIZE - len) * 8),
                    len,
                ),
                end,
                case_of(self.upper, self.letters, len),
            );
            let bval = self.val_buf[slot];
            if bval < value {
                break;
            }
            t -= 1;
            if bval == value {
                break;
            }
        }

        self.idx_buf[t & Self::MASK] = idx;
        self.val_buf[t & Self::MASK] = value;
        self.tail = t + 1;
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
    use crate::test_util::{Rng64, canonicalize, random_unicode_text};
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

    /// The extraction of the canonical text with the plain algorithm; the case of every gram and
    /// the offset it ends at in the original are looked up from the reference canonicalization.
    fn folded_reference(original: &[u8]) -> Vec<(NGram, u32, GramSpelling)> {
        let canonical = canonicalize(original);
        let mut grams = Vec::new();
        collect_sparse_grams_deque(&canonical.bytes, |gram, end| {
            let start = end as usize - gram.len();
            grams.push((
                gram,
                canonical.end[end as usize - 1],
                canonical.spelling(start, gram.len()),
            ));
        });
        grams
    }

    fn folded_grams(original: &[u8]) -> Vec<(NGram, u32, GramSpelling)> {
        let mut grams = Vec::new();
        collect_sparse_grams_folded(original, |gram, end, case| grams.push((gram, end, case)));
        grams
    }

    /// The case-aware extraction as it was for ASCII only: fold `A-Z` and recompute the case.
    fn ascii_reference(original: &[u8]) -> Vec<(NGram, u32, GramSpelling)> {
        let mut grams = Vec::new();
        collect_sparse_grams_deque(&original.to_ascii_lowercase(), |gram, end| {
            let start = end as usize - gram.len();
            let mut case = GramSpelling::default();
            for (at, &byte) in original[start..end as usize].iter().enumerate() {
                case.letters |= u8::from(byte.is_ascii_alphabetic()) << at;
                case.upper |= u8::from(byte.is_ascii_uppercase()) << at;
            }
            grams.push((gram, end, case));
        });
        grams
    }

    fn random_text(rng: &mut Rng64, len: usize, alphabet: &[u8]) -> Vec<u8> {
        (0..len)
            .map(|_| alphabet[rng.gen_range(alphabet.len())])
            .collect()
    }

    #[test]
    fn test_folded_ascii_output_is_unchanged() {
        let mut rng = Rng64::new(0x1234_5678);
        // Letters of both cases, the bytes right next to the letter ranges, and a few others.
        let alphabets: [&[u8]; 2] = [b"aAbBzZkKmM09_ -{}();\n\t=*\"'#<>", b"@AZ[`az{ "];
        for alphabet in alphabets {
            for len in (0..40).chain([100, 257, 1000, 4096]) {
                for _ in 0..8 {
                    let text = random_text(&mut rng, len, alphabet);
                    assert_eq!(folded_grams(&text), ascii_reference(&text), "{text:?}");
                    assert_eq!(folded_grams(&text), folded_reference(&text), "{text:?}");
                }
            }
        }
        let input: Vec<u8> = include_bytes!("../benchmarks/fixtures/sample_code.txt")
            .iter()
            .copied()
            .filter(u8::is_ascii)
            .collect();
        assert_eq!(folded_grams(&input), ascii_reference(&input));
        let upper: Vec<u8> = input.to_ascii_uppercase();
        assert_eq!(folded_grams(&upper), ascii_reference(&upper));
    }

    #[test]
    fn test_folded_equals_the_plain_grams_of_the_canonical_text() {
        let mut rng = Rng64::new(0xFACADE);
        for chars in (0..40).chain([100, 257, 1000]) {
            for invalid_one_in in [0, 7, 40] {
                for _ in 0..10 {
                    let text = random_unicode_text(&mut rng, chars, invalid_one_in);
                    let expected = folded_reference(&text);
                    assert_eq!(folded_grams(&text), expected, "{text:x?}");

                    // The same grams as the plain extraction of the canonical text, in order.
                    let canonical = canonicalize(&text).bytes;
                    let plain = collect_sparse_grams(&canonical);
                    assert_eq!(
                        folded_grams(&text).iter().map(|g| g.0).collect::<Vec<_>>(),
                        plain
                    );
                    // The letters are a function of the canonical bytes of the gram alone.
                    let mut canonical_grams = Vec::new();
                    collect_sparse_grams_deque(&canonical, |gram, end| {
                        canonical_grams.push(&canonical[end as usize - gram.len()..end as usize])
                    });
                    for (bytes, (_, _, case)) in canonical_grams.iter().zip(expected) {
                        let mut padded = [0; 8];
                        padded[..bytes.len()].copy_from_slice(bytes);
                        assert_eq!(
                            crate::unicode::letters_of_bytes(&padded, bytes.len()),
                            case.letters,
                            "{bytes:x?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_folded_on_arbitrary_bytes() {
        let mut rng = Rng64::new(0xBEEF);
        for len in [2, 3, 7, 8, 9, 64, 500] {
            for _ in 0..50 {
                let text: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
                assert_eq!(folded_grams(&text), folded_reference(&text), "{text:x?}");
            }
        }
    }

    #[test]
    fn test_folded_on_source_code() {
        // Contains non-ASCII characters (in the docs above).
        let input = include_bytes!("extract.rs");
        assert!(!input.is_ascii());
        assert_eq!(folded_grams(input), folded_reference(input));
    }

    #[test]
    fn test_folded_reports_the_case_pattern_and_letters() {
        let grams = folded_grams(b"aBc_D");
        let (gram, end, case) = grams[0];
        assert_eq!((gram, end), (NGram::from_bytes(b"ab"), 2));
        assert_eq!(
            case,
            GramSpelling {
                letters: 0b11,
                upper: 0b10
            }
        );
        // `_` is not a letter, `D` is an uppercase letter in byte position 1.
        let (gram, _, case) = grams.iter().rev().find(|(g, _, _)| g.len() == 2).unwrap();
        assert_eq!(*gram, NGram::from_bytes(b"_d"));
        assert_eq!((case.letters, case.upper), (0b10, 0b10));
    }

    /// The bigrams of `text`: `(canonical bytes, end offset, spelling)`, in order.
    fn bigrams(text: &str) -> Vec<(Vec<u8>, u32, GramSpelling)> {
        let canonical = canonicalize(text.as_bytes()).bytes;
        let mut bytes = Vec::new();
        collect_sparse_grams_deque(&canonical, |gram, end| {
            bytes.push(canonical[end as usize - gram.len()..end as usize].to_vec())
        });
        let grams = folded_grams(text.as_bytes());
        assert_eq!(grams.len(), bytes.len());
        bytes
            .into_iter()
            .zip(grams)
            .filter(|(bytes, _)| bytes.len() == 2)
            .map(|(bytes, (gram, end, case))| {
                assert_eq!(gram, NGram::from_bytes(&bytes));
                (bytes, end, case)
            })
            .collect()
    }

    #[test]
    fn test_folded_multibyte_letters_report_their_lead_byte() {
        let spelling = |letters, upper| GramSpelling { letters, upper };
        // `é` = C3 A9 and `É` = C3 89 have the same canonical bytes. Only the bigram that
        // contains both bytes has a letter bit for it (on the lead byte); the bigram that cuts
        // the character after its lead byte has none. `end` is the end of the whole character.
        for (text, upper) in [("aé", 0b00), ("aÉ", 0b01)] {
            assert_eq!(
                bigrams(text),
                [
                    (vec![b'a', 0xC3], 3, spelling(0b01, 0)),
                    (vec![0xC3, 0xA9], 3, spelling(0b01, upper)),
                ]
            );
        }
        // The letter after a multibyte character is at its own byte position; the bigram that
        // starts on the continuation byte has no bit for `Σ` = CE A3 -> canonical `σ` = CF 83.
        assert_eq!(
            bigrams("Σb"),
            [
                (vec![0xCF, 0x83], 2, spelling(0b01, 0b01)),
                (vec![0x83, b'b'], 3, spelling(0b10, 0)),
            ]
        );
        // Three and four byte characters carry the bit on their lead byte once complete.
        assert_eq!(
            bigrams("აa"),
            [
                (vec![0xE1, 0x83], 3, spelling(0, 0)),
                (vec![0x83, 0x90], 3, spelling(0, 0)),
                (vec![0x90, b'a'], 4, spelling(0b10, 0)),
            ]
        );
        assert_eq!(
            bigrams("𐐀"),
            [
                (vec![0xF0, 0x90], 4, spelling(0, 0)),
                (vec![0x90, 0x90], 4, spelling(0, 0)),
                (vec![0x90, 0xA8], 4, spelling(0, 0)),
            ]
        );
    }

    #[test]
    fn test_folded_length_changing_canonicalization() {
        // KELVIN SIGN (3 bytes) is the 1 byte `k`.
        let grams = folded_grams("a\u{212A}b".as_bytes());
        assert_eq!(
            grams.iter().map(|g| g.0).collect::<Vec<_>>(),
            collect_sparse_grams(b"akb")
        );
        // `end` counts the original bytes: `a` ends at 1, the KELVIN SIGN at 4, `b` at 5.
        assert_eq!(grams.iter().map(|g| g.1).collect::<Vec<_>>()[..2], [4, 5]);
        assert_eq!(
            grams[0].2,
            GramSpelling {
                letters: 0b11,
                upper: 0b10
            }
        );
        // `ẞ` (3 bytes) is the 2 byte `ß`: one bigram, ending at the end of the original.
        let grams = folded_grams("ẞ".as_bytes());
        let spelling = GramSpelling {
            letters: 0b01,
            upper: 0b01,
        };
        assert_eq!(grams, [(NGram::from_bytes("ß".as_bytes()), 3, spelling)]);
    }

    #[test]
    fn test_folded_invalid_utf8_is_left_alone_and_uncased() {
        // A lead byte without its continuation bytes, stray continuation bytes, overlong and
        // surrogate sequences, and a valid `É` in between.
        let text = [
            b'A', 0xC3, b'b', 0x89, 0xE2, 0x82, b'c', 0xC0, 0x80, 0xED, 0xA0, 0x80, 0xF8, 0xC3,
            0x89, 0xC3,
        ];
        let canonical = canonicalize(&text);
        assert_eq!(
            canonical.bytes,
            [
                b'a', 0xC3, b'b', 0x89, 0xE2, 0x82, b'c', 0xC0, 0x80, 0xED, 0xA0, 0x80, 0xF8, 0xC3,
                0xA9, 0xC3
            ]
        );
        assert_eq!(folded_grams(&text), folded_reference(&text));
        // The lone letters are `a`, `b`, `c` and the complete `É` (C3 89 -> C3 A9).
        let grams = folded_grams(&text);
        let bigrams: Vec<_> = grams.iter().filter(|g| g.0.len() == 2).collect();
        assert_eq!(bigrams.len(), text.len() - 1);
        let letters: Vec<u8> = bigrams.iter().map(|g| g.2.letters).collect();
        assert_eq!(
            letters,
            [
                0b01, 0b10, 0b01, 0, 0, 0b10, 0b01, 0, 0, 0, 0, 0, 0, 0b01, 0
            ]
        );
    }

    #[test]
    fn test_folded_premix_keys_are_the_grams_before_the_final_mix() {
        let mut rng = Rng64::new(0x9E37);
        let text = random_unicode_text(&mut rng, 2000, 50);
        let mut premix = Vec::new();
        collect_sparse_grams_folded_premix(&text, |key, end, case| premix.push((key, end, case)));
        let expected = folded_grams(&text);
        assert_eq!(premix.len(), expected.len());
        let mut keys = std::collections::HashMap::new();
        for ((key, end, case), (gram, expected_end, expected_case)) in
            premix.into_iter().zip(expected)
        {
            assert_eq!(NGram::from_premix_key(key), gram);
            assert_eq!((end, case), (expected_end, expected_case));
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
