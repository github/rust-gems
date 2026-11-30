//! Streaming sparse n-gram extraction state for query-time traversal.
//!
//! Unlike indexing, which emits every candidate gram, query extraction emits the minimum number of
//! grams that cover the input stream and supports incremental character feeding, cloning, and
//! partial/full draining.

use std::hash::{Hash, Hasher};

use crate::MAX_SPARSE_GRAM_SIZE;
use crate::case::{GramCase, QueryCase, gram_case, is_letter, push_bit, window_bits};
use crate::ngram::NGram;
use crate::table::{bigram_h, bigram_priority_rolling};
use crate::unicode::{char_case, encode};

/// Bit mask that wraps ring-buffer indices into `[0, MAX_SPARSE_GRAM_SIZE)`.
const RING_MASK: u32 = MAX_SPARSE_GRAM_SIZE as u32 - 1;

#[derive(Clone, Copy, Debug)]
struct PosState {
    index: u32,
    value: u32,
}

#[derive(Clone, Debug, Default)]
struct Queue {
    idx_buf: [u32; MAX_SPARSE_GRAM_SIZE],
    val_buf: [u32; MAX_SPARSE_GRAM_SIZE],
    head: u32,
    len: u32,
}

impl Queue {
    fn new() -> Self {
        Self {
            idx_buf: [0; MAX_SPARSE_GRAM_SIZE],
            val_buf: [0; MAX_SPARSE_GRAM_SIZE],
            head: 0,
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn front_idx(&self) -> u32 {
        // Callers only read the front boundary when the queue is non-empty; the empty case is
        // handled earlier (e.g. via `state`'s early return) and must never reach here.
        debug_assert!(!self.is_empty());
        self.idx_buf[self.head as usize]
    }

    fn front_value(&self) -> u32 {
        // Callers only read the front priority when the queue is non-empty; the empty case is
        // handled earlier and must never reach here.
        debug_assert!(!self.is_empty());
        self.val_buf[self.head as usize]
    }

    fn pop_front_idx(&mut self) -> u32 {
        debug_assert!(!self.is_empty());
        let first = self.idx_buf[self.head as usize];
        self.head = (self.head + 1) & RING_MASK;
        self.len -= 1;
        first
    }

    fn push(&mut self, state: PosState) {
        // Drop tail candidates whose priority exceeds the new one, keeping the deque monotone
        // (nondecreasing priorities front-to-back).
        while !self.is_empty() {
            let slot = ((self.head + self.len - 1) & RING_MASK) as usize;
            if self.val_buf[slot] <= state.value {
                break;
            }
            self.len -= 1;
        }
        debug_assert!(self.len < MAX_SPARSE_GRAM_SIZE as u32);
        let slot = ((self.head + self.len) & RING_MASK) as usize;
        self.idx_buf[slot] = state.index;
        self.val_buf[slot] = state.value;
        self.len += 1;
    }
}

/// Streaming query n-gram state.
///
/// This state accepts one character at a time, can be cloned while traversing an automaton, and
/// can emit grams incrementally. It uses the same compact bigram-priority model as indexing, but
/// emits the minimum number of grams that cover the input stream. Its state space is fully
/// represented by the content buffer and can be shrunk on demand when only part of the stream
/// needs to be retained.
///
/// # Consumer callback
///
/// Every emitting method ([`append_char`](Self::append_char), [`append_byte`](Self::append_byte),
/// [`flush`](Self::flush), [`consume_first`](Self::consume_first)) takes a consumer of shape
/// `FnMut(NGram, u32, Option<u8>, &[u8])`, called once per emitted gram with:
///
/// * `gram` — the compact [`NGram`] identifier to look up in an index.
/// * `end` — the position just after the gram in the fed stream, counted in *canonical bytes*
///   (the bytes this state was fed, after [`append_char`](Self::append_char) replaced every
///   character by its canonical UTF-8 bytes). It is the offset the plain extraction of the
///   canonical text reports, not an offset into any original text.
/// * `follow` — the canonical byte at that position, when it has already been fed; `None` at the
///   current stream end.
/// * `bytes` — the gram's canonical bytes, in reading order. They are borrowed from a stack
///   buffer that is only valid for the duration of the call, so a consumer that needs to keep them
///   must copy them. Nothing is allocated per gram, and a consumer that ignores the argument
///   optimizes back to code identical to not reporting the bytes at all.
#[derive(Clone)]
pub struct QueryGrams {
    /// Queue of candidate boundaries (strictly increasing indices and nondecreasing priorities).
    queue: Queue,
    /// Active content packed into a `u64` (newest byte in the low byte).
    content: u64,
    /// Absolute index one past the last active byte in `content`.
    content_end_idx: u32,
    /// Rolling `H` value of the first byte of the next bigram to score.
    h: u32,
    /// Bit windows over the bytes of `content` (newest byte in bit 7, see `window_bits`): which
    /// letters the query fixes to uppercase or lowercase. They shift in lockstep with `content`, so
    /// a gram's case masks need no position bookkeeping. Bytes added without a case requirement are
    /// free, i.e. they set neither `upper` nor `lower`.
    upper: u8,
    lower: u8,
}

impl Eq for QueryGrams {}

impl PartialEq for QueryGrams {
    fn eq(&self, other: &Self) -> bool {
        self.state_with_case() == other.state_with_case()
    }
}

impl Hash for QueryGrams {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.state_with_case().hash(state);
    }
}

impl Default for QueryGrams {
    fn default() -> Self {
        Self {
            content: 0,
            queue: Queue::new(),
            content_end_idx: 0,
            h: 0,
            upper: 0,
            lower: 0,
        }
    }
}

impl QueryGrams {
    /// Returns the canonical, position-independent fingerprint of the active window as
    /// `(content_len, content)`.
    ///
    /// `content_len` is the number of active bytes and `content` is exactly those bytes packed into
    /// a `u64` (newest in the low byte), with all higher bytes masked off. The active window starts
    /// two bytes before the front boundary (the oldest candidate still able to start a gram) and
    /// runs to the newest fed byte: the front boundary is a bigram, so both of its source bytes —
    /// which determine its priority and the left half of the next bigram — must be retained for the
    /// state to fully predict future grams. Everything before that has already been covered by an
    /// emitted gram and can no longer influence future grams, so it is excluded; this makes the
    /// fingerprint independent of the absolute stream position and of already-drained history.
    /// [`PartialEq`], [`Eq`] and [`Hash`] are all defined in terms of it, so two states with
    /// identical active windows compare and hash equal.
    ///
    /// When the queue is empty there is no front boundary, so the whole packed buffer is active:
    /// `(0, 0)` for a fresh state and `(1, last_byte)` once a single trailing byte has been
    /// retained (e.g. after `consume_first` collapses). The retained byte is part of the state
    /// because it becomes the left half of the next bigram.
    #[inline]
    pub fn state(&self) -> (u32, u64) {
        let begin = if self.queue.is_empty() {
            0
        } else {
            // The front boundary is a bigram at index `front_idx`, spanning byte positions
            // `front_idx - 2` and `front_idx - 1`; include both so its priority (and the next
            // bigram's left byte) are captured.
            self.queue.front_idx() - 2
        };
        let content_len = self.content_end_idx - begin;
        debug_assert!(content_len < MAX_SPARSE_GRAM_SIZE as u32);
        let mask = (1u64 << (content_len * 8)) - 1;
        (content_len, self.content & mask)
    }

    /// [`state`](Self::state) extended by the case requirements of the retained bytes.
    ///
    /// The [`GramCase`] describes the whole active window: bit `i` is the `i`-th retained byte in
    /// reading order (the oldest retained byte is bit 0). Its `letters` follow from the content; its
    /// `upper` and `lower` masks are the letters whose [`QueryCase`] is `Upper` or `Lower`. Free
    /// letters and bytes that are not letters leave no trace, so two states are equal exactly when
    /// they retain the same bytes with the same effective requirements.
    ///
    /// [`PartialEq`], [`Eq`] and [`Hash`] are defined in terms of this value. For a state that was
    /// only fed through the methods without a case argument no byte has a requirement, so they
    /// compare exactly like [`state`](Self::state).
    #[inline]
    pub fn state_with_case(&self) -> (u32, u64, GramCase) {
        let (len, content) = self.state();
        let window = |bits: u8| window_bits(bits, len as usize, 0);
        let aligned = content
            .checked_shl((MAX_SPARSE_GRAM_SIZE as u32 - len) * 8)
            .unwrap_or(0);
        let case = gram_case(
            aligned,
            len as usize,
            window(self.upper),
            window(self.lower),
        );
        (len, content, case)
    }

    /// Returns the smallest active boundary priority, or `u32::MAX` when there is no active
    /// boundary left to consume.
    ///
    /// Callers use this to repeatedly drain the lowest-priority boundary across a *set* of states
    /// (e.g. the regex state-set reducer). A state with an empty queue has nothing left to consume,
    /// so it must report the *maximum* priority: otherwise it would be selected ahead of states that
    /// can still make progress, `consume_first` on it would be a no-op, and the reducer would loop
    /// forever.
    pub fn min_priority(&self) -> u32 {
        if self.queue.is_empty() {
            u32::MAX
        } else {
            self.queue.front_value()
        }
    }

    /// The character following a gram whose reported position is `end` — i.e. the byte at content
    /// position `end` — if that character has already been fed into the active window.
    ///
    /// Returns `None` when `end` is at (or past) the newest fed byte — the following character has
    /// not been fed yet, e.g. for the gram ending at the most recently appended byte, or for the
    /// single trailing bigram of the whole input. Panics if the position lies outside the packed
    /// window. A one-byte-lookahead wrapper can use its buffered byte for the `None` case.
    #[inline]
    fn follow_byte(&self, end: u32) -> Option<u8> {
        if end >= self.content_end_idx {
            None
        } else {
            let shift = self.content_end_idx - 1 - end;
            debug_assert!(shift < MAX_SPARSE_GRAM_SIZE as u32);
            Some((self.content >> (shift * 8)) as u8)
        }
    }

    #[inline]
    fn extract_gram<const CASED: bool, F>(
        &mut self,
        begin_index: u32,
        end_index: u32,
        consumer: &mut F,
    ) where
        F: FnMut(NGram, u32, Option<u8>, &[u8], GramCase),
    {
        debug_assert!(end_index >= begin_index);
        debug_assert!(end_index <= self.content_end_idx);

        let len = (end_index - begin_index + 2) as usize;
        let dist = self.content_end_idx - end_index;
        let shifted = self.content >> (dist * 8);
        // The gram is the low `len` bytes of `shifted`; shifting them up into the most-significant
        // bytes gives both the big-endian layout `NGram::from_window` consumes and, via
        // `to_be_bytes`, the gram's bytes in reading order in the first `len` slots.
        let aligned = shifted << ((MAX_SPARSE_GRAM_SIZE - len) * 8);
        let bytes = aligned.to_be_bytes();
        // Report the position of the character just after the emitted ngram, along with that
        // character itself when it has already been fed (see `follow_byte`).
        let follow = self.follow_byte(end_index);
        // `len` is always in `2..=MAX_SPARSE_GRAM_SIZE` (`from_window` debug-asserts it), so the
        // clamp never changes the slice. It is what makes the bound *statically* provable: without
        // it the slicing keeps a bounds-check panic path alive, and that observable side effect
        // stops the optimizer from eliminating the byte buffer for consumers that ignore it.
        let case = if CASED {
            // The gram ends `dist` bytes before the newest one, which is where the bit windows need
            // to be read.
            let window = |bits: u8| window_bits(bits, len, dist as usize);
            // A requirement only counts on a letter of this gram: the requirement of a multibyte
            // character sits on its lead byte, which is no letter if the gram cuts the character.
            gram_case(aligned, len, window(self.upper), window(self.lower))
        } else {
            GramCase::default()
        };
        consumer(
            NGram::from_window(aligned, len),
            end_index,
            follow,
            &bytes[..len.min(MAX_SPARSE_GRAM_SIZE)],
            case,
        );
    }

    /// Appends a single character to the n-gram state.
    ///
    /// The character is replaced by the canonical member of its case-equivalence class (see
    /// [`canonical_char`](crate::canonical_char)) and the UTF-8 bytes of that member are appended
    /// one by one, so a character that takes `k` bytes triggers the grams of `k` byte steps (each
    /// possibly none, one or several grams). The canonical bytes are exactly what the index
    /// extraction ([`collect_sparse_grams_folded`](crate::collect_sparse_grams_folded)) produces
    /// for any spelling of the character. See the [type-level docs](Self#consumer-callback) for
    /// the consumer arguments.
    pub fn append_char<F>(&mut self, c: char, mut consumer: F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8]),
    {
        self.append_char_impl::<false, _>(
            c,
            QueryCase::Free,
            &mut |gram, end, follow, bytes, _| consumer(gram, end, follow, bytes),
        );
    }

    /// [`append_char`](Self::append_char) together with the case requirement of the query at this
    /// character, which is how a regex planner feeds a literal (`case` is
    /// [`QueryCase::of_char`](QueryCase::of_char) for case-sensitive text) or a `(?i)` class
    /// ([`QueryCase::Free`]).
    ///
    /// Additionally passes the consumer the [`GramCase`] of every emitted gram. The requirement
    /// is placed on the lead byte of the character, which is where the index side reports the
    /// character's `letters` and `upper` bit (see [`GramSpelling`](crate::GramSpelling)), and only
    /// takes effect in grams that contain the whole character; a gram that cuts it has no letter
    /// bit for it, exactly as on the index side. Requirements on characters without case are
    /// ignored.
    ///
    /// The consumer is [`FnMut(NGram, u32, Option<u8>, &[u8], GramCase)`](Self#consumer-callback).
    pub fn append_char_with_case<F>(&mut self, c: char, case: QueryCase, mut consumer: F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8], GramCase),
    {
        self.append_char_impl::<true, _>(c, case, &mut consumer);
    }

    #[inline]
    fn append_char_impl<const CASED: bool, F>(&mut self, c: char, case: QueryCase, consumer: &mut F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8], GramCase),
    {
        let info = char_case(c);
        let (bytes, len) = encode(info.canonical as u32);
        // The requirement sits on the lead byte only; it is a letter if the character is cased.
        self.append_byte_impl::<CASED, _>(
            bytes[0],
            if info.cased { case } else { QueryCase::Free },
            info.cased,
            consumer,
        );
        for &byte in &bytes[1..len] {
            self.append_byte_impl::<CASED, _>(byte, QueryCase::Free, false, consumer);
        }
    }

    /// Appends a single byte of canonical text to the n-gram state.
    ///
    /// This is the byte-level counterpart of [`append_char`](Self::append_char): the caller has
    /// already canonicalized the text (e.g. with [`canonical_char`](crate::canonical_char)), so
    /// no further folding is applied: `A` stays `A`, which has no gram counterpart in an index.
    /// Bytes of a valid multibyte character that are appended one after the other still form that
    /// character for the letter rules of [`GramCase`], but carry no requirement. May trigger one
    /// or more grams.
    pub fn append_byte<F>(&mut self, right: u8, mut consumer: F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8]),
    {
        self.append_byte_impl::<false, _>(
            right,
            QueryCase::Free,
            false,
            &mut |gram, end, follow, bytes, _| consumer(gram, end, follow, bytes),
        );
    }

    /// Appends a single canonical byte together with the case requirement of the query at this
    /// byte.
    ///
    /// Behaves exactly like [`append_byte`](Self::append_byte) (same grams, same positions), and
    /// additionally passes the consumer the [`GramCase`] of every emitted gram: which of its
    /// bytes are letters and which of those the query fixes to uppercase or lowercase; the rest of
    /// the letters are free (see [`QueryCase`]). The masks are computed from the requirements of
    /// the bytes the gram actually covers, regardless of how the state got there (also after
    /// [`consume_first_with_case`](Self::consume_first_with_case)). Mixing this with the methods
    /// without a case argument is allowed; bytes appended by those are free.
    ///
    /// Only ASCII letters can carry a requirement here; use
    /// [`append_char_with_case`](Self::append_char_with_case) for non-ASCII characters.
    ///
    /// The consumer is [`FnMut(NGram, u32, Option<u8>, &[u8], GramCase)`](Self#consumer-callback).
    pub fn append_byte_with_case<F>(&mut self, right: u8, case: QueryCase, mut consumer: F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8], GramCase),
    {
        self.append_byte_impl::<true, _>(right, case, false, &mut consumer);
    }

    #[inline(always)]
    fn append_byte_impl<const CASED: bool, F>(
        &mut self,
        right: u8,
        case: QueryCase,
        lead_letter: bool,
        consumer: &mut F,
    ) where
        F: FnMut(NGram, u32, Option<u8>, &[u8], GramCase),
    {
        let left = (self.content & 0xFF) as u8;
        self.content_end_idx += 1;
        self.content = (self.content << 8) | right as u64;
        // Without a case requirement (`!CASED`) the byte is free: it sets neither window bit.
        let letter = if CASED {
            is_letter(right) | u8::from(lead_letter)
        } else {
            0
        };
        self.upper = push_bit(self.upper, letter & u8::from(case == QueryCase::Upper));
        self.lower = push_bit(self.lower, letter & u8::from(case == QueryCase::Lower));

        let idx = self.content_end_idx;

        // Initialize rolling state from the first character; from then on each append consumes
        // exactly one new character via the bigram path.
        if idx == 1 {
            self.h = bigram_h(right);
        } else {
            let (value, h_b) = bigram_priority_rolling(left, right, self.h);
            self.h = h_b;
            if !self.queue.is_empty()
                && let priority = self.queue.front_value()
                && value < priority
            {
                let mut begin = self.queue.pop_front_idx();
                while !self.queue.is_empty() && self.queue.front_value() == priority {
                    let end = self.queue.pop_front_idx();
                    self.extract_gram::<CASED, _>(begin, end, consumer);
                    begin = end;
                }
                self.queue.clear();
                self.queue.push(PosState { index: idx, value });
                self.extract_gram::<CASED, _>(begin, idx, consumer);
            } else {
                self.queue.push(PosState { index: idx, value });
            }
            if idx - self.queue.front_idx() + 2 >= MAX_SPARSE_GRAM_SIZE as u32 && self.queue.len > 1
            {
                let begin = self.queue.pop_front_idx();
                let end = self.queue.front_idx();
                self.extract_gram::<CASED, _>(begin, end, consumer);
            }
        }
    }

    /// Flushes all buffered characters and emits remaining grams.
    pub fn flush<F>(self, mut consumer: F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8]),
    {
        self.flush_impl::<false, _>(&mut |gram, end, follow, bytes, _| {
            consumer(gram, end, follow, bytes)
        });
    }

    /// [`flush`](Self::flush) with the [`GramCase`] of every emitted gram; see
    /// [`append_byte_with_case`](Self::append_byte_with_case).
    pub fn flush_with_case<F>(self, mut consumer: F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8], GramCase),
    {
        self.flush_impl::<true, _>(&mut consumer);
    }

    #[inline]
    fn flush_impl<const CASED: bool, F>(mut self, consumer: &mut F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8], GramCase),
    {
        if self.content_end_idx == 2 {
            self.extract_gram::<CASED, _>(2, 2, consumer);
        } else {
            while self.queue.len > 1 {
                let begin = self.queue.pop_front_idx();
                let end = self.queue.front_idx();
                self.extract_gram::<CASED, _>(begin, end, consumer);
            }
        }
    }

    /// Consumes and emits at most one queued gram (if available), shrinking state.
    pub fn consume_first<F>(&mut self, mut consumer: F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8]),
    {
        self.consume_first_impl::<false, _>(&mut |gram, end, follow, bytes, _| {
            consumer(gram, end, follow, bytes)
        });
    }

    /// [`consume_first`](Self::consume_first) with the [`GramCase`] of the emitted gram; see
    /// [`append_byte_with_case`](Self::append_byte_with_case). The case requirements of the
    /// retained bytes stay part of the state when it collapses to its last byte.
    pub fn consume_first_with_case<F>(&mut self, mut consumer: F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8], GramCase),
    {
        self.consume_first_impl::<true, _>(&mut consumer);
    }

    #[inline]
    fn consume_first_impl<const CASED: bool, F>(&mut self, consumer: &mut F)
    where
        F: FnMut(NGram, u32, Option<u8>, &[u8], GramCase),
    {
        if self.queue.len > 1 {
            // Emit the gram spanning the first boundary to the next one, mirroring `flush`.
            let begin = self.queue.pop_front_idx();
            let end = self.queue.front_idx();
            self.extract_gram::<CASED, _>(begin, end, consumer);
        } else if self.content_end_idx == 2 {
            // Only a single bigram remains; emit it like `flush` does.
            self.extract_gram::<CASED, _>(2, 2, consumer);
        }

        // The last boundary is a dangling endpoint that never becomes its own gram (just like
        // `flush` stops at `queue.len > 1`). Once only that boundary (or nothing) is left, collapse
        // to the retained last byte so a continuation matches a fresh run starting from that byte.
        if self.queue.len <= 1 {
            self.queue.clear();
            if self.content_end_idx > 1 {
                // `self.h` already holds `bigram_h(last)` by invariant, so it needs no update.
                // Keep just the single trailing byte for now: it is the left half of the next
                // bigram, so a `consume_first` that stops here still satisfies
                // `retained-byte + suffix == fresh(retained-byte + suffix)`.
                self.content_end_idx = 1;
            } else {
                // A further `consume_first` on that lone byte drops it, converging to the default
                // state. This fixpoint is required by the regex state-set reducer, which shrinks
                // distinct states until they collapse into a shared one (see
                // `consume_first_converges_to_default`). `state()` masks `content`, so the stale
                // high bytes left in `self.content` are invisible and need not be cleared.
                self.content_end_idx = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collect_sparse_grams_deque;
    use crate::test_util::Rng64;
    use std::collections::hash_map::DefaultHasher;
    use std::ops::Range;

    // Test intervals are stored as `Range<u32>` in bigram-boundary coordinates: a gram covering
    // 0-based bytes `s..=s+L-1` is represented as `s+1..s+L-1`, the inclusive range of bigram
    // boundaries (right-byte indices) it covers. The cover-chain and DP helpers treat `end`
    // inclusively.

    fn query_intervals(input: &str) -> Vec<Range<u32>> {
        let mut q = QueryGrams::default();
        let mut out = Vec::new();
        for c in input.chars() {
            q.append_char(c, |gram, end, _follow, _bytes| {
                let begin = end + 1 - gram.len() as u32;
                out.push(begin..end - 1);
            });
        }
        q.flush(|gram, end, _follow, _bytes| {
            let begin = end + 1 - gram.len() as u32;
            out.push(begin..end - 1);
        });
        out
    }

    // The full candidate set (every sparse gram the index extractor would emit) is exactly the
    // pool the query cover must be drawn from, so reuse `collect_sparse_grams_deque` instead of
    // re-deriving the boundary rule here. `idx` is the position just after the gram, matching the
    // `Range<u32>` boundary convention above.
    fn candidate_intervals(bytes: &[u8]) -> Vec<Range<u32>> {
        let mut out = Vec::new();
        collect_sparse_grams_deque(bytes, |gram, idx| {
            let begin = idx + 1 - gram.len() as u32;
            out.push(begin..idx - 1);
        });
        out
    }

    fn min_cover_size_query_semantics(m: u32, intervals: &[Range<u32>]) -> usize {
        let inf = usize::MAX / 4;
        let mut dp = vec![0usize; m as usize + 1];
        for pos in (1..m).rev() {
            let mut best = inf;
            for iv in intervals {
                if iv.start <= pos && iv.end > pos {
                    let next = iv.end.min(m) as usize;
                    best = best.min(1 + dp[next]);
                }
            }
            dp[pos as usize] = best;
        }
        dp[1]
    }

    fn is_valid_query_cover_chain(m: u32, intervals: &[Range<u32>]) -> bool {
        if m <= 1 {
            return true;
        }
        let mut produced = 1u32;
        for iv in intervals {
            if iv.start > produced || iv.end <= produced {
                return false;
            }
            produced = iv.end;
            if produced >= m {
                return true;
            }
        }
        false
    }

    #[test]
    fn append_and_flush_emit_grams() {
        let mut q = QueryGrams::default();
        for c in "hello world".chars() {
            q.append_char(c, |_gram, _idx, _follow, _bytes| {});
        }
        let mut out = Vec::new();
        q.flush(|gram, idx, _follow, _bytes| out.push((gram, idx)));
        assert!(!out.is_empty());
        assert!(
            out.iter()
                .all(|(g, _)| (2..=MAX_SPARSE_GRAM_SIZE).contains(&g.len()))
        );
    }

    #[test]
    fn single_bigram_has_no_follow() {
        // A two-character input yields exactly one gram, the trailing bigram, emitted at flush and
        // followed by nothing.
        let bytes: Vec<u8> = "ab".bytes().collect();
        let mut q = QueryGrams::default();
        for &b in &bytes {
            q.append_byte(b, |_gram, _end, _follow, _bytes| {});
        }
        let mut emitted = Vec::new();
        q.flush(|gram, end, follow, _bytes| emitted.push((gram.len(), end, follow)));
        assert_eq!(emitted, vec![(2usize, 2u32, None)]);
    }

    #[test]
    fn emitted_follow_and_bytes_match_the_input() {
        // Whenever a gram is emitted with a follow character, it must be the actual next byte of the
        // input at the reported boundary (and a gram ending at the newest fed byte reports `None`).
        // The emitted byte slice must likewise be the input slice the gram was built from.
        for input in [
            "ab",
            "abc",
            "hello",
            "querystream",
            "aaaaaaaaaa",
            "lardeee",
            "sssdk",
        ] {
            let bytes: Vec<u8> = input.bytes().collect();
            let n = bytes.len() as u32;
            let mut q = QueryGrams::default();
            let mut check = |gram: NGram, end: u32, follow: Option<u8>, gram_bytes: &[u8]| {
                assert_eq!(
                    gram_bytes,
                    &bytes[end as usize - gram.len()..end as usize],
                    "wrong gram bytes for {input:?} at end={end}"
                );
                assert_eq!(
                    gram,
                    NGram::from_bytes(gram_bytes),
                    "gram bytes disagree with the emitted key for {input:?} at end={end}"
                );
                if let Some(b) = follow {
                    assert!(
                        end < n,
                        "follow reported past input for {input:?}: end={end}"
                    );
                    assert_eq!(
                        b, bytes[end as usize],
                        "wrong follow byte for {input:?} at end={end}"
                    );
                }
            };
            for &b in &bytes {
                q.append_byte(b, &mut check);
            }
            q.flush(&mut check);
        }
    }

    #[test]
    fn state_tracks_active_window_each_step() {
        // `state()` must report `(content_len, packed active window)` after every processed byte,
        // where the active window is exactly the last `content_len` bytes of the input so far. This
        // pins two things at once:
        //  * the pre-append snapshot equals the previous post-append snapshot (state only moves on
        //    append), and
        //  * no step collapses the window below its true length — the regression where an empty or
        //    front-coincident queue reported `(0, 0)` (dropping the retained trailing byte / the
        //    pending front bigram) would show up here as a wrong length at bytes 1, 3, 5, 7, ...
        let input = b"hello world";
        // Active-window length after each processed byte (byte 0 = after the first byte).
        let expected_len = [1u32, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5];

        let pack = |bytes: &[u8]| bytes.iter().fold(0u64, |acc, &b| (acc << 8) | b as u64);

        let mut q = QueryGrams::default();
        let mut prev = q.state();
        assert_eq!(prev, (0, 0), "a fresh state must be empty");

        for (i, &byte) in input.iter().enumerate() {
            // Before the append the state must be untouched since the last append.
            assert_eq!(
                q.state(),
                prev,
                "state moved without an append before byte {i}"
            );

            q.append_byte(byte, |_, _, _, _| {});

            let len = expected_len[i];
            let window = &input[i + 1 - len as usize..=i];
            let after = q.state();
            assert_eq!(
                after,
                (len, pack(window)),
                "unexpected state after byte {i} ({:?})",
                char::from(byte),
            );
            prev = after;
        }
    }

    #[test]
    fn state_eq_and_hash_ignore_absolute_history() {
        let mut a = QueryGrams::default();
        let mut b = QueryGrams::default();

        for c in "abc".chars() {
            a.append_char(c, |_gram, _idx, _follow, _bytes| {});
        }
        for c in "zabc".chars() {
            b.append_char(c, |_gram, _idx, _follow, _bytes| {});
        }
        b.consume_first(|_gram, _idx, _follow, _bytes| {});

        // Only assert hash consistency when Eq says they are equivalent.
        if a == b {
            let mut ha = DefaultHasher::new();
            let mut hb = DefaultHasher::new();
            a.hash(&mut ha);
            b.hash(&mut hb);
            assert_eq!(ha.finish(), hb.finish());
        }
    }

    #[test]
    fn query_flush_is_minimum_cover_on_small_inputs() {
        for input in [
            "abc",
            "abcd",
            "abcdef",
            "hello",
            "hello world",
            "ababababab",
        ] {
            let bytes = input.as_bytes();
            if bytes.len() < 3 {
                continue;
            }
            let produced = query_intervals(input);
            let candidates = candidate_intervals(bytes);
            let m = bytes.len() as u32 - 1;

            assert!(
                is_valid_query_cover_chain(m, &produced),
                "produced set is not a valid cover chain for {input:?}: {:?}",
                produced
            );
            let optimum = min_cover_size_query_semantics(m, &candidates);
            assert_eq!(
                produced.len(),
                optimum,
                "produced set is not minimum-size query cover for {input:?}; produced={:?}; optimum={optimum}",
                produced
            );
        }
    }

    #[test]
    fn query_lardeee_diagnostic() {
        let input = "lardeee";
        let bytes = input.as_bytes();
        let produced = query_intervals(input);
        let candidates = candidate_intervals(bytes);
        let m = bytes.len() as u32 - 1;

        assert!(
            is_valid_query_cover_chain(m, &produced),
            "produced set is not a valid cover chain for {input:?}: {:?}",
            produced
        );

        let optimum = min_cover_size_query_semantics(m, &candidates);

        // Diagnostic check: if this fails, query extraction emitted an interval the oracle does
        // not consider legal under its candidate rules.
        for iv in &produced {
            assert!(
                candidates
                    .iter()
                    .any(|c| c.start == iv.start && c.end == iv.end),
                "produced interval not present in oracle candidates for {input:?}: {:?}; candidates={:?}",
                iv,
                candidates
            );
        }

        // This currently captures the known mismatch that motivated the randomized check.
        assert_eq!(
            produced.len(),
            optimum,
            "minimum-cover mismatch for {input:?}; produced={:?}; optimum={optimum}; candidates={:?}",
            produced,
            candidates
        );
    }

    #[test]
    fn query_sssdk_diagnostic() {
        let input = "sssdk";
        let bytes = input.as_bytes();
        let produced = query_intervals(input);
        let candidates = candidate_intervals(bytes);
        let m = bytes.len() as u32 - 1;

        assert!(
            is_valid_query_cover_chain(m, &produced),
            "produced set is not a valid cover chain for {input:?}: {:?}",
            produced
        );

        let optimum = min_cover_size_query_semantics(m, &candidates);

        for iv in &produced {
            assert!(
                candidates
                    .iter()
                    .any(|c| c.start == iv.start && c.end == iv.end),
                "produced interval not present in oracle candidates for {input:?}: {:?}; candidates={:?}",
                iv,
                candidates
            );
        }

        assert_eq!(
            produced.len(),
            optimum,
            "minimum-cover mismatch for {input:?}; produced={:?}; optimum={optimum}; candidates={:?}",
            produced,
            candidates
        );
    }

    #[test]
    fn query_flush_is_minimum_cover_on_randomized_inputs() {
        let mut rng = Rng64::new(0xA5A5_0123_89AB_CDEF);

        for _ in 0..2000 {
            let len = 3 + rng.gen_range(14); // [3, 16]
            let mut bytes = vec![0u8; len];
            for b in &mut bytes {
                *b = b'a' + rng.gen_range(26) as u8; // casefold-stable lowercase ASCII
            }
            let input = std::str::from_utf8(&bytes).expect("ASCII should be valid UTF-8");

            let produced = query_intervals(input);
            let candidates = candidate_intervals(&bytes);
            let m = bytes.len() as u32 - 1;

            assert!(
                is_valid_query_cover_chain(m, &produced),
                "produced set is not a valid cover chain for randomized input {:?}: {:?}",
                input,
                produced
            );
            assert!(
                produced.iter().all(|iv| {
                    let gram_len = (iv.end - iv.start + 2) as usize;
                    (2..=MAX_SPARSE_GRAM_SIZE).contains(&gram_len)
                }),
                "produced set contains out-of-range gram length for randomized input {:?}: {:?}",
                input,
                produced
            );
            let optimum = min_cover_size_query_semantics(m, &candidates);
            assert_eq!(
                produced.len(),
                optimum,
                "produced set is not minimum-size query cover for randomized input {:?}; produced={:?}; optimum={optimum}",
                input,
                produced
            );
        }
    }

    #[test]
    fn query_consume_first_on_randomized_inputs() {
        let mut rng = Rng64::new(0xC0DE_CAFE_1234_5678);

        for _ in 0..2000 {
            let len = 4 + rng.gen_range(13); // [4, 16]
            let mut bytes = vec![0u8; len];
            for b in &mut bytes {
                *b = b'a' + rng.gen_range(26) as u8;
            }
            let input = std::str::from_utf8(&bytes).expect("ASCII should be valid UTF-8");

            let split = 2 + rng.gen_range(len - 2);
            let (prefix, suffix) = input.split_at(split);
            let mut q = QueryGrams::default();

            // Capture the full first-half cover: grams emitted eagerly while appending the prefix
            // plus grams drained via `consume_first`.
            let mut first_half = Vec::new();
            for c in prefix.chars() {
                q.append_char(c, |gram, end, _follow, _bytes| {
                    let begin = end + 1 - gram.len() as u32;
                    first_half.push(begin..end - 1);
                });
            }

            while !q.queue.is_empty() {
                q.consume_first(|gram, end, _follow, _bytes| {
                    let begin = end + 1 - gram.len() as u32;
                    first_half.push(begin..end - 1);
                });
            }

            assert!(first_half.iter().all(|iv| {
                let gram_len = (iv.end - iv.start + 2) as usize;
                (2..=MAX_SPARSE_GRAM_SIZE).contains(&gram_len)
            }));

            // The first half must be an optimal (minimum-size) cover of the prefix. The DP optimum
            // is only meaningful for inputs of length >= 3 (a 2-char input has no interior
            // boundary, so the DP reports 0 while a single bigram is still emitted).
            let prefix_bytes = prefix.as_bytes();
            if prefix_bytes.len() >= 3 {
                let prefix_m = prefix_bytes.len() as u32 - 1;
                let prefix_candidates = candidate_intervals(prefix_bytes);
                assert!(
                    is_valid_query_cover_chain(prefix_m, &first_half),
                    "first half is not a valid cover chain for prefix {:?}: {:?}",
                    prefix,
                    first_half
                );
                let prefix_optimum = min_cover_size_query_semantics(prefix_m, &prefix_candidates);
                assert_eq!(
                    first_half.len(),
                    prefix_optimum,
                    "first half is not a minimum-size query cover for prefix {:?}; produced={:?}; optimum={prefix_optimum}",
                    prefix,
                    first_half
                );
            }

            let retained = char::from((q.content & 0xFF) as u8);
            let local_input = format!("{retained}{suffix}");

            let mut remaining = Vec::new();
            for c in suffix.chars() {
                q.append_char(c, |gram, end, _follow, _bytes| {
                    let begin = end + 1 - gram.len() as u32;
                    remaining.push(begin..end - 1);
                });
            }
            q.flush(|gram, end, _follow, _bytes| {
                let begin = end + 1 - gram.len() as u32;
                remaining.push(begin..end - 1);
            });

            assert_eq!(
                remaining,
                query_intervals(&local_input),
                "post-drain continuation mismatch for randomized input {:?}; prefix={:?}; suffix={:?}; first_half={:?}; remaining={:?}; local_input={:?}",
                input,
                prefix,
                suffix,
                first_half,
                remaining,
                local_input
            );

            // The second half must be an optimal (minimum-size) cover of the retained tail + suffix.
            let local_bytes = local_input.as_bytes();
            if local_bytes.len() >= 3 {
                let local_m = local_bytes.len() as u32 - 1;
                let local_candidates = candidate_intervals(local_bytes);
                assert!(
                    is_valid_query_cover_chain(local_m, &remaining),
                    "second half is not a valid cover chain for {:?}: {:?}",
                    local_input,
                    remaining
                );
                let local_optimum = min_cover_size_query_semantics(local_m, &local_candidates);
                assert_eq!(
                    remaining.len(),
                    local_optimum,
                    "second half is not a minimum-size query cover for {:?}; produced={:?}; optimum={local_optimum}",
                    local_input,
                    remaining
                );
            }
        }
    }

    // -- Case requirements --

    type Emission = (NGram, u32, Option<u8>, Vec<u8>);

    fn random_query(rng: &mut Rng64, len: usize) -> Vec<(u8, QueryCase)> {
        // Lowercase letters (a few, so that grams repeat), non-letters next to the letter ranges
        // and bytes that are not ASCII.
        const BYTES: &[u8] = b"abckz_09 `{@[\x80\xc3";
        (0..len)
            .map(|_| {
                let case = match rng.gen_range(3) {
                    0 => QueryCase::Lower,
                    1 => QueryCase::Upper,
                    _ => QueryCase::Free,
                };
                (BYTES[rng.gen_range(BYTES.len())], case)
            })
            .collect()
    }

    /// The case of the query bytes `start..start + len`, recomputed from scratch.
    fn naive_query_case(query: &[(u8, QueryCase)], start: usize, len: usize) -> GramCase {
        let mut case = GramCase::default();
        let span: Vec<u8> = query[start..start + len].iter().map(|b| b.0).collect();
        for (at, &(byte, requirement)) in query[start..start + len].iter().enumerate() {
            // Bytes fed one by one carry no requirement unless they are ASCII letters; a byte
            // that starts a complete cased character of the gram is a letter, too.
            let ascii_letter = byte.is_ascii_lowercase();
            let cased_char = std::str::from_utf8(&span[at..span.len().min(at + 4)])
                .or_else(|e| std::str::from_utf8(&span[at..at + e.valid_up_to()]))
                .ok()
                .and_then(|s| s.chars().next())
                .is_some_and(|c| crate::unicode::char_case(c).cased);
            if ascii_letter || cased_char {
                case.letters |= 1 << at;
            }
            if ascii_letter {
                case.upper |= u8::from(requirement == QueryCase::Upper) << at;
                case.lower |= u8::from(requirement == QueryCase::Lower) << at;
            }
        }
        case
    }

    /// Feeds `query` into a state with case requirements, calling `consume_first` after the bytes
    /// that `drain` selects, and flushes it when `flush` is set. In lockstep, a state that was fed
    /// the same bytes through the methods without case requirements must behave identically. Every
    /// emitted gram's masks are compared with a recomputation from the query bytes it covers.
    fn check_case_masks(query: &[(u8, QueryCase)], drain: impl Fn(usize) -> usize, flush: bool) {
        let mut cased = QueryGrams::default();
        let mut plain = QueryGrams::default();
        // Positions reported by the state count from the last time it collapsed to its last byte
        // (or to nothing); `fed` is the number of bytes appended to it since, `total` overall.
        let (mut fed, mut total) = (0u32, 0usize);
        let verify =
            |emitted: Vec<(Emission, GramCase)>, plain: Vec<Emission>, fed: u32, total: usize| {
                assert_eq!(
                    emitted.iter().map(|(e, _)| e.clone()).collect::<Vec<_>>(),
                    plain,
                    "the case-aware methods must emit the same grams"
                );
                for ((gram, end, _, bytes), case) in emitted {
                    let start = total - (fed - end) as usize - gram.len();
                    let span: Vec<u8> = query[start..start + gram.len()]
                        .iter()
                        .map(|b| b.0)
                        .collect();
                    assert_eq!(bytes, span, "gram {gram:?} was not located correctly");
                    assert_eq!(
                        case,
                        naive_query_case(query, start, gram.len()),
                        "{gram:?} at {start}"
                    );
                }
            };

        for (at, &(byte, requirement)) in query.iter().enumerate() {
            let (mut emitted, mut expected) = (Vec::new(), Vec::new());
            cased.append_byte_with_case(byte, requirement, |gram, end, follow, bytes, case| {
                emitted.push(((gram, end, follow, bytes.to_vec()), case));
            });
            plain.append_byte(byte, |gram, end, follow, bytes| {
                expected.push((gram, end, follow, bytes.to_vec()));
            });
            fed += 1;
            total += 1;
            verify(emitted, expected, fed, total);
            assert_eq!(cased.state(), plain.state());

            for _ in 0..drain(at) {
                let (mut emitted, mut expected) = (Vec::new(), Vec::new());
                cased.consume_first_with_case(|gram, end, follow, bytes, case| {
                    emitted.push(((gram, end, follow, bytes.to_vec()), case));
                });
                plain.consume_first(|gram, end, follow, bytes| {
                    expected.push((gram, end, follow, bytes.to_vec()));
                });
                verify(emitted, expected, fed, total);
                assert_eq!(cased.state(), plain.state());
                // Collapsing to the last byte (or to nothing) rebases the reported positions; an
                // uncollapsed state always retains at least two bytes.
                let retained = cased.state().0;
                if retained <= 1 {
                    fed = retained;
                }
            }
        }
        if flush {
            let (mut emitted, mut expected) = (Vec::new(), Vec::new());
            cased
                .clone()
                .flush_with_case(|gram, end, follow, bytes, case| {
                    emitted.push(((gram, end, follow, bytes.to_vec()), case));
                });
            plain.flush(|gram, end, follow, bytes| {
                expected.push((gram, end, follow, bytes.to_vec()))
            });
            verify(emitted, expected, fed, total);
        }
    }

    #[test]
    fn case_masks_match_a_recomputation_from_the_query() {
        let mut rng = Rng64::new(0xCA5E_0001);
        for len in (0..40).chain([100, 300]) {
            for _ in 0..30 {
                let query = random_query(&mut rng, len);
                check_case_masks(&query, |_| 0, true);
            }
        }
    }

    #[test]
    fn case_masks_match_across_consume_first_and_flush() {
        let mut rng = Rng64::new(0xCA5E_0002);
        for len in (0..40).chain([100, 300]) {
            for round in 0..40 {
                let query = random_query(&mut rng, len);
                // `consume_first` after every byte, after some bytes (several times) and never.
                match round % 3 {
                    0 => check_case_masks(&query, |_| 1, true),
                    1 => {
                        let pattern: Vec<usize> = (0..len).map(|_| rng.gen_range(4)).collect();
                        check_case_masks(&query, |at| pattern[at], round % 2 == 0)
                    }
                    _ => check_case_masks(&query, |at| usize::from(at % 5 == 4) * 8, false),
                }
            }
        }
    }

    #[test]
    fn case_masks_of_a_known_query() {
        // `a` free, `b` fixed uppercase, `c` fixed lowercase, `_` is not a letter (and fixed
        // uppercase, which doesn't matter).
        let query = [
            (b'a', QueryCase::Free),
            (b'b', QueryCase::Upper),
            (b'c', QueryCase::Lower),
            (b'_', QueryCase::Upper),
        ];
        let mut q = QueryGrams::default();
        let mut grams = Vec::new();
        for (byte, case) in query {
            q.append_byte_with_case(byte, case, |_, _, _, bytes, case| {
                grams.push((bytes.to_vec(), case))
            });
        }
        q.flush_with_case(|_, _, _, bytes, case| grams.push((bytes.to_vec(), case)));
        let expected = |bytes: &[u8]| match bytes {
            b"ab" => (0b11, 0b10, 0b00),
            b"bc" => (0b11, 0b01, 0b10),
            b"abc" => (0b111, 0b010, 0b100),
            b"c_" => (0b01, 0b00, 0b01),
            b"bc_" => (0b011, 0b001, 0b010),
            b"abc_" => (0b0111, 0b0010, 0b0100),
            other => panic!("unexpected gram {other:?}"),
        };
        assert!(!grams.is_empty());
        for (bytes, case) in grams {
            let (letters, upper, lower) = expected(&bytes);
            assert_eq!(
                case,
                GramCase {
                    letters,
                    upper,
                    lower
                },
                "{bytes:?}"
            );
        }
    }

    fn feed(q: &mut QueryGrams, bytes: &[(u8, QueryCase)]) {
        for &(byte, case) in bytes {
            q.append_byte_with_case(byte, case, |_, _, _, _, _| {});
        }
    }

    fn hash_of(q: &QueryGrams) -> u64 {
        let mut hasher = DefaultHasher::new();
        q.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn states_with_different_case_requirements_differ() {
        let letter = |case| {
            [
                (b'a', QueryCase::Free),
                (b'b', case),
                (b'c', QueryCase::Free),
            ]
        };
        let state = |bytes: &[(u8, QueryCase)]| {
            let mut q = QueryGrams::default();
            feed(&mut q, bytes);
            q
        };
        let (lower, upper, free) = (
            state(&letter(QueryCase::Lower)),
            state(&letter(QueryCase::Upper)),
            state(&letter(QueryCase::Free)),
        );
        assert_eq!(lower.state(), upper.state());
        assert_eq!(lower.state(), free.state());
        assert!(lower != upper && lower != free && upper != free);
        assert!(lower == state(&letter(QueryCase::Lower)));
        assert_eq!(hash_of(&lower), hash_of(&state(&letter(QueryCase::Lower))));

        // The requirement of a byte that is not a letter is irrelevant.
        let digit = |case| [(b'1', case), (b'2', case)];
        assert!(state(&digit(QueryCase::Lower)) == state(&digit(QueryCase::Upper)));
        assert_eq!(
            hash_of(&state(&digit(QueryCase::Lower))),
            hash_of(&state(&digit(QueryCase::Upper)))
        );
    }

    #[test]
    fn states_compare_by_the_requirements_of_the_retained_bytes_only() {
        let mut rng = Rng64::new(0xCA5E_0003);
        for _ in 0..2000 {
            let len = 1 + rng.gen_range(6);
            let suffix = random_query(&mut rng, len);
            let mut states = Vec::new();
            for _ in 0..2 {
                // Different histories, drained to the default state, then the same bytes with
                // possibly different requirements.
                let mut q = QueryGrams::default();
                let len = 1 + rng.gen_range(12);
                feed(&mut q, &random_query(&mut rng, len));
                for _ in 0..16 {
                    q.consume_first(|_, _, _, _| {});
                }
                assert!(q == QueryGrams::default());
                let bytes: Vec<_> = if states.is_empty() {
                    suffix.clone()
                } else {
                    // Same bytes, requirements re-rolled for half of the positions.
                    let other = random_query(&mut rng, suffix.len());
                    suffix
                        .iter()
                        .zip(other)
                        .map(|(&(byte, case), (_, other))| {
                            (byte, if rng.gen_range(2) == 0 { case } else { other })
                        })
                        .collect()
                };
                feed(&mut q, &bytes);
                states.push((q, bytes));
            }
            let [(a, a_bytes), (b, b_bytes)] = &states[..] else {
                unreachable!()
            };
            assert_eq!(a.state(), b.state());
            let retained = a.state().0 as usize;
            let tail = |bytes: &[(u8, QueryCase)]| {
                naive_query_case(bytes, bytes.len() - retained, retained)
            };
            assert_eq!(
                a == b,
                tail(a_bytes) == tail(b_bytes),
                "{a_bytes:?} {b_bytes:?}"
            );
            if a == b {
                assert_eq!(hash_of(a), hash_of(b));
            }
        }
    }

    #[test]
    fn consume_first_keeps_the_case_of_the_retained_byte() {
        // A state collapsed to its last byte equals a fresh state holding only that byte with the
        // same requirement, however the two got there.
        let word = |case| {
            [
                (b'x', QueryCase::Free),
                (b'y', QueryCase::Free),
                (b'z', case),
            ]
        };
        for case in [QueryCase::Lower, QueryCase::Upper, QueryCase::Free] {
            let mut collapsed = QueryGrams::default();
            feed(&mut collapsed, &word(case));
            for _ in 0..8 {
                collapsed.consume_first_with_case(|_, _, _, _, _| {});
                if collapsed.state().0 <= 1 {
                    break;
                }
            }
            let mut fresh = QueryGrams::default();
            feed(&mut fresh, &[(b'z', case)]);
            assert_eq!(collapsed.state_with_case(), fresh.state_with_case());
            assert!(collapsed == fresh);
        }
    }

    /// Repeatedly calling `consume_first` (without any intervening `append`) must eventually reach
    /// the default state. Consumers such as the regex state-set reducer shrink a *set* of states by
    /// calling `consume_first` on the lowest-priority ones until distinct states collapse into a
    /// shared one; if a state could get stuck at a non-default fixed point, two such states with
    /// different retained bytes would never merge and the reducer would loop forever.
    #[test]
    fn consume_first_converges_to_default() {
        for input in ["abc", "abcdef", "hello world", "ababababab", "mississippi"] {
            let mut q = QueryGrams::default();
            for c in input.chars() {
                q.append_char(c, |_gram, _idx, _follow, _bytes| {});
            }
            // Far more calls than there are bytes: the state must be at the default fixpoint well
            // before this loop ends, and further calls must keep it there.
            for _ in 0..(input.len() + 8) {
                q.consume_first(|_gram, _idx, _follow, _bytes| {});
            }
            assert_eq!(
                q.state(),
                QueryGrams::default().state(),
                "consume_first did not converge to the default state for input {input:?}",
            );
        }
    }

    // -- Unicode: the byte approach --

    use crate::test_util::{canonicalize, classes, random_unicode_text};
    use crate::{GramSpelling, collect_sparse_grams_folded};
    use std::collections::{HashMap, HashSet};

    /// All grams of a query of characters with requirements: `(bytes, end, case)`.
    fn char_query_grams(query: &[(char, QueryCase)]) -> Vec<(Vec<u8>, u32, GramCase)> {
        let mut grams = Vec::new();
        let mut q = QueryGrams::default();
        for &(c, case) in query {
            q.append_char_with_case(c, case, |_, end, _, bytes, case| {
                grams.push((bytes.to_vec(), end, case))
            });
        }
        q.flush_with_case(|_, end, _, bytes, case| grams.push((bytes.to_vec(), end, case)));
        grams
    }

    /// The index spellings of every gram of `text`.
    fn index_of(text: &str) -> HashMap<NGram, HashSet<GramSpelling>> {
        let mut index: HashMap<NGram, HashSet<GramSpelling>> = HashMap::new();
        collect_sparse_grams_folded(text.as_bytes(), |gram, _end, case| {
            index.entry(gram).or_default().insert(case);
        });
        index
    }

    /// Whether an occurrence of a gram with this spelling satisfies the query's requirements.
    fn satisfies(spelling: GramSpelling, query: GramCase) -> bool {
        spelling.letters == query.letters
            && spelling.upper & query.upper == query.upper
            && spelling.upper & query.lower == 0
    }

    fn query_matches(index: &HashMap<NGram, HashSet<GramSpelling>>, query: &[(char, QueryCase)]) {
        for (bytes, _end, case) in char_query_grams(query) {
            let gram = NGram::from_bytes(&bytes);
            let spellings = index
                .get(&gram)
                .unwrap_or_else(|| panic!("gram {bytes:x?} of {query:?} is not indexed"));
            assert!(
                spellings.iter().any(|&s| satisfies(s, case)),
                "{bytes:x?} of {query:?}: {case:?} matches none of {spellings:?}"
            );
        }
    }

    #[test]
    fn append_char_feeds_the_canonical_bytes() {
        for (c, canonical) in [
            ('a', "a"),
            ('A', "a"),
            ('é', "é"),
            ('É', "é"),
            ('\u{212A}', "k"),
            ('ẞ', "ß"),
            ('Ⱥ', "Ⱥ"),
            ('ⱥ', "Ⱥ"),
            ('中', "中"),
            ('İ', "İ"),
        ] {
            let mut fed = Vec::new();
            let mut q = QueryGrams::default();
            for c in ['x', c, 'y'] {
                q.append_char(c, |_, _, _, bytes| fed.push(bytes.to_vec()));
            }
            q.flush(|_, _, _, bytes| fed.push(bytes.to_vec()));
            let expected = format!("x{canonical}y");
            let mut reference = Vec::new();
            let mut r = QueryGrams::default();
            for &b in expected.as_bytes() {
                r.append_byte(b, |_, _, _, bytes| reference.push(bytes.to_vec()));
            }
            r.flush(|_, _, _, bytes| reference.push(bytes.to_vec()));
            assert_eq!(fed, reference, "{c:?}");
        }
    }

    #[test]
    fn char_requirements_sit_on_the_lead_byte_of_complete_characters() {
        let grams = char_query_grams(&[
            ('a', QueryCase::Free),
            ('É', QueryCase::Upper),
            ('b', QueryCase::Lower),
            ('Σ', QueryCase::Free),
        ]);
        let case_of = |bytes: &[u8]| {
            grams
                .iter()
                .find(|g| g.0 == bytes)
                .unwrap_or_else(|| panic!("no gram {bytes:x?} in {grams:x?}"))
                .2
        };
        let case = |letters, upper, lower| GramCase {
            letters,
            upper,
            lower,
        };
        // `É` = `é` = C3 A9: letter and requirement on the lead byte (`a` is a free letter).
        assert_eq!(case_of(&[b'a', 0xC3, 0xA9]), case(0b011, 0b010, 0));
        assert_eq!(case_of(&[0xC3, 0xA9, b'b']), case(0b101, 0b001, 0b100));
        // Starts on the continuation byte of `é` and ends on the lead byte of `σ`: both
        // characters are cut and have no bit, only the `b` between them is a letter.
        assert_eq!(case_of(&[0xA9, b'b', 0xCF]), case(0b010, 0, 0b010));
        // `σ` = CF 83 is free: a letter without a requirement.
        assert_eq!(case_of(&[b'b', 0xCF, 0x83]), case(0b011, 0, 0b001));
    }

    #[test]
    fn queries_match_the_index_of_the_text_they_were_taken_from() {
        let mut rng = Rng64::new(0xA11CE);
        let classes = classes();
        let class_of: HashMap<char, &Vec<char>> = classes
            .iter()
            .flat_map(|class| class.iter().map(move |&c| (c, class)))
            .collect();
        for round in 0..400 {
            let chars: Vec<char> = String::from_utf8(random_unicode_text(&mut rng, 60, 0))
                .unwrap()
                .chars()
                .collect();
            let text: String = chars.iter().collect();
            // The same text, every character spelled as a random member of its class.
            let respelled: Vec<char> = chars
                .iter()
                .map(|c| match class_of.get(c) {
                    Some(class) => class[rng.gen_range(class.len())],
                    None => *c,
                })
                .collect();
            let respelled_text: String = respelled.iter().collect();
            assert_eq!(
                canonicalize(text.as_bytes()).bytes,
                canonicalize(respelled_text.as_bytes()).bytes
            );

            let (index, respelled_index) = (index_of(&text), index_of(&respelled_text));
            for _ in 0..10 {
                let start = rng.gen_range(chars.len() - 1);
                let end = start + 2 + rng.gen_range(10.min(chars.len() - start - 1));
                let range = start..end.min(chars.len());
                // Exactly the spelling of the text, or a random mix of exact and free letters.
                let exact: Vec<_> = chars[range.clone()]
                    .iter()
                    .map(|&c| (c, QueryCase::of_char(c)))
                    .collect();
                query_matches(&index, &exact);
                let mixed: Vec<_> = exact
                    .iter()
                    .map(|&(c, case)| (c, [case, QueryCase::Free][rng.gen_range(2)]))
                    .collect();
                query_matches(&index, &mixed);
                // Free letters accept every spelling.
                let free: Vec<_> = respelled[range.clone()]
                    .iter()
                    .map(|&c| (c, QueryCase::Free))
                    .collect();
                query_matches(&index, &free);
                query_matches(&respelled_index, &free);
                // The spelling of the respelled text is found in its own index.
                let respelled_exact: Vec<_> = respelled[range]
                    .iter()
                    .map(|&c| (c, QueryCase::of_char(c)))
                    .collect();
                query_matches(&respelled_index, &respelled_exact);
            }
            let _ = round;
        }
    }

    #[test]
    fn exact_queries_reject_the_other_spelling() {
        let satisfied = |text: &str, query: &[(char, QueryCase)]| {
            let index = index_of(text);
            char_query_grams(query).iter().all(|(bytes, _, case)| {
                index
                    .get(&NGram::from_bytes(bytes))
                    .is_some_and(|spellings| spellings.iter().any(|&s| satisfies(s, *case)))
            })
        };
        for (lower, upper) in [
            ("é", "É"),
            ("σ", "Σ"),
            ("д", "Д"),
            ("k", "\u{212A}"),
            ("ß", "ẞ"),
        ] {
            let (l, u) = (lower.chars().next().unwrap(), upper.chars().next().unwrap());
            for (text, query_char, matches) in [
                (lower, l, true),
                (upper, u, true),
                (upper, l, false),
                (lower, u, false),
            ] {
                let query = [(query_char, QueryCase::of_char(query_char))];
                // A single character has the one bigram of its bytes, or (for the 1 byte `k`)
                // none; pad with a neighbour so there always is one.
                let text = format!("x{text}");
                let query = [('x', QueryCase::Free), query[0]];
                assert_eq!(satisfied(&text, &query), matches, "{text:?} {query:?}");
            }
            // Free accepts both.
            for text in [lower, upper] {
                let query = [('x', QueryCase::Free), (l, QueryCase::Free)];
                assert!(satisfied(&format!("x{text}"), &query));
            }
        }
    }
}
