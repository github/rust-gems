# sparse-ngrams

Fast sparse n-gram extraction from byte slices.

Sparse grams select variable-length n-grams (2–8 bytes) without extracting all possible substrings. The algorithm is deterministic: the same extraction logic applies to every substring, making it suitable for substring search indexes.

For background, see:
- [The technology behind GitHub's new code search](https://github.blog/engineering/architecture-optimization/the-technology-behind-githubs-new-code-search/#fn-69904-bignote)
- [Sparse n-grams: smarter trigram selection](https://cursor.com/blog/fast-regex-search#sparse-n-grams-smarter-trigram-selection)

## Caveats

The bigram priority model only scores ASCII byte pairs; any byte with the high bit set resolves to priority `0`. The plain extraction functions work on the bytes they are given. For case-insensitive indexes use the case-aware extraction (see [Case-aware indexes](#case-aware-indexes)), which canonicalizes the text on the fly.

## How it works

Each consecutive byte pair (bigram) is assigned a frequency-based priority from a compact factored model (see [Bigram priority model](#bigram-priority-model)). An n-gram boundary occurs wherever a bigram has lower priority than the bigrams between it and the previous boundary. This is computed efficiently using a monotone deque or a scan-based approach.

For a document of N bytes, this produces at most 3(N−1) n-grams: N−1 bigrams, plus up to 2(N−1) algorithmically selected longer n-grams (up to 8 bytes).

Each n-gram is returned as an opaque 32-bit `NGram` key that packs the byte length together with a payload — the raw bytes for grams of 3 bytes or fewer, a multiplicative hash for longer ones — so grams of different lengths never collide. The packed value is run through a bijective mixing permutation so the key bits are well distributed.

### Selection criterion

A substring of length 3–8 is emitted as a sparse n-gram when both its left and right boundary bigram priorities are strictly less than every interior bigram priority.

## Usage

```rust
use sparse_ngrams::{collect_sparse_grams, NGram, MAX_SPARSE_GRAM_SIZE};

let input = b"hello world";
let grams = collect_sparse_grams(input);
for gram in &grams {
    assert!(gram.len() >= 2);
    assert!(gram.len() <= MAX_SPARSE_GRAM_SIZE);
}
```

`collect_sparse_grams` is a convenience wrapper that collects into a `Vec`. To avoid the
intermediate allocation — streaming grams straight into an index, deduplicating, or filtering —
call `collect_sparse_grams_deque` (or `collect_sparse_grams_scan`) with your own closure, which is
invoked once per n-gram in emission order:

```rust
use sparse_ngrams::{collect_sparse_grams_deque, NGram};

let mut count = 0;
collect_sparse_grams_deque(b"hello world", |gram: NGram, _idx| {
    count += 1;
    // ... insert `gram` into an index, hash it, etc.
});
assert!(count > 0);
```

### Query-time extraction

`collect_sparse_grams` emits *every* candidate gram, which is what you want when building an index.
At query time you instead want the *minimum* set of grams that still covers the query string, fed
incrementally as the user types. `QueryGrams` is a streaming state machine for exactly that: it
accepts one character (or already canonical byte) at a time, emits grams as soon as they are
determined, and can be `flush`ed to drain the tail.

The consumer receives `(gram, end, follow, bytes)`: the n-gram, the position of the character just
after it, that following byte when it has already been fed (`None` at the current stream end), and
the gram's canonical bytes. `bytes` borrows a stack buffer valid only for the duration of the
call — copy it if you need to keep it — so nothing is allocated per gram. A consumer that ignores
the argument optimizes back to code identical to not reporting the bytes at all.

```rust
use sparse_ngrams::{QueryGrams, NGram};

let mut q = QueryGrams::default();
let mut grams = Vec::new();
// Feed the query one character at a time (each is canonicalized internally).
for c in "hello world".chars() {
    q.append_char(c, |gram: NGram, _end: u32, _follow: Option<u8>, bytes: &[u8]| {
        assert_eq!(gram, NGram::from_bytes(bytes));
        grams.push(gram);
    });
}
// Drain the remaining tail grams.
q.flush(|gram: NGram, _end, _follow, _bytes| {
    grams.push(gram);
});

assert!(!grams.is_empty());
assert!(grams.iter().all(|g| g.len() >= 2 && g.len() <= 8));
```

`QueryGrams` is `Clone` and hashes/compares by its canonical `state()`, so it can be used as an
automaton state (e.g. cloned across branches while traversing a trie). Callers that buffer
already-canonical bytes (`canonical_char`) can feed them with `append_byte`, and `consume_first`
drains a single leading gram to shrink retained state.

### Case-aware indexes

A case-aware index extracts grams from *canonicalized* UTF-8 text and records which spellings of each gram occur. `collect_sparse_grams_folded` reads the original bytes and yields exactly the grams of `collect_sparse_grams_deque(&canonical_text, ..)`, plus the `GramSpelling` (letter and upper masks, one bit per gram byte) of every occurrence; `collect_sparse_grams_folded_premix` reports `NGram::from_premix_key` keys so callers can deduplicate before the final mix.

On the query side, `append_char_with_case` (a character with a `QueryCase`), `append_byte_with_case`, `consume_first_with_case` and `flush_with_case` take a per-character or per-byte requirement (lower, upper or free) and report a `GramCase` (letters, fixed-upper and fixed-lower masks) for every emitted gram. `state_with_case()` also drives `Eq`/`Hash`, so states with different case requirements never compare equal. How the masks are grouped or stored is up to the caller.

#### The byte approach

The text stays UTF-8 and grams are made of its bytes. Every character that has case partners is replaced by one canonical member of its case-equivalence class before gram extraction, so all spellings of a text have the same grams:

* A class is the set of characters with the same Unicode *simple* case fold (the `casefold` crate). The multi-character folds (`ß` → `ss`) and the Turkic folds are not used, so `İ`, `ı` and `ǰ` have no case partner and `ß` is only equivalent to `ẞ`.
* The canonical member is the member with the **shortest UTF-8 encoding**; among equally short members the lowercase form wins (then the smaller code point). ASCII stays lowercase, `K` (KELVIN SIGN, 3 bytes), `ſ` and `S` all become the one byte `k`/`s`; `ẞ` becomes `ß`, `Ω` (OHM SIGN) becomes `ω`, and `Ⱥ` (2 bytes) stays `Ⱥ` although its lowercase form `ⱥ` takes 3. Canonicalization therefore never makes the text longer. `canonical_char` exposes the mapping; the table is generated by `build.rs` from the `casefold` crate (about 7 KB, two stages over 64-code-point pages, two loads for scripts without case).
* Bytes that are not part of a valid UTF-8 sequence (stray continuation bytes, truncated, overlong or surrogate sequences) are left as they are and are uncased.

**Case masks.** A gram has one bit per byte. A *letter* bit is set for ASCII letters and on the **lead byte** of a *cased* character that lies **completely** inside the gram; the continuation bytes never carry a bit. A gram that starts on a continuation byte or ends before the last byte of a character cannot classify that character from its bytes, so it has no bit for it. Index and query side derive the letters from the gram's byte values alone, so they always agree. The `upper` bit says that the spelling is *not the lowercase form of its class*: `É`, `K` (KELVIN SIGN), `ſ`, `ς`, `Ⱥ` and `ǅ` are "upper", `é`, `k`, `σ`, `ⱥ` are not. (For `Ⱥ`/`ⱥ` the canonical member is the uppercase one, but the lowercase form is still `ⱥ`.) `QueryCase::of_char` returns the requirement that pins a literal character to its own spelling.

**Offsets.** The index side reports `end` as an offset into the *original* bytes: the end of the original character that contributes the gram's last byte (so grams that cut a character share its end). The query side counts canonical bytes, like `collect_sparse_grams_deque` on the canonical text does.

```rust
use sparse_ngrams::{collect_sparse_grams_folded, GramCase, GramSpelling, NGram, QueryCase, QueryGrams};

// Index: `É` and `é` produce the same gram, the case pattern tells them apart.
let mut index = Vec::new();
collect_sparse_grams_folded("Éa".as_bytes(), |gram: NGram, _end, spelling: GramSpelling| {
    index.push((gram, spelling));
});

// Query: the literal `é` (lowercase) followed by a free `a`.
let mut query = Vec::new();
let mut q = QueryGrams::default();
for (c, case) in [('é', QueryCase::Lower), ('a', QueryCase::Free)] {
    q.append_char_with_case(c, case, |gram, _end, _follow, _bytes, case: GramCase| {
        query.push((gram, case));
    });
}
q.flush_with_case(|gram, _end, _follow, _bytes, case| query.push((gram, case)));

// A gram of the query matches an occurrence with the same letters whose `upper` bits satisfy it.
let satisfied = |s: GramSpelling, c: GramCase| {
    s.letters == c.letters && s.upper & c.upper == c.upper && s.upper & c.lower == 0
};
for (gram, case) in &query {
    let found = index.iter().find(|(g, _)| g == gram).expect("every query gram is indexed");
    // The text has the uppercase `É`: the lowercase requirement rejects it for the gram with `é`.
    assert_eq!(satisfied(found.1, *case), case.lower == 0);
}
```

## Performance

Throughput on an Apple M4 Max (the ~15 KB `benchmarks/fixtures/sample_code.txt` corpus):

| Variant | Throughput |
|---------|-----------|
| `deque` | ~220 MiB/s |
| `scan`  | ~320 MiB/s |

The `scan` variant is ~45% faster than the deque variant by replacing the monotone deque with a fixed-size circular buffer and a suffix-minimum scan.

The factored bigram model computes each priority (instead of reading a large lookup table) and each key is passed through a mixing permutation. Compared to the earlier table-based implementation this trades roughly 1.6× throughput for a ~7.5× smaller table (~8.5 KB vs ~64 KB in memory) and better-distributed keys.

## Bigram priority model

Priorities come from a compact factored model (~8.5 KB) rather than a full 256×256 lookup table (~64 KB in memory). The ASCII bigram `(a, b)` is scored as `H[a] + H[b] + (code << 10) + 1`, where `H` is a shared 128-entry per-byte weight and `code` is a 4-bit per-bigram correction; a per-bigram index folded into the low bits makes every priority unique while a higher score still means a more frequent bigram. The model was trained offline against a frequency ranking from a large code corpus (~1.4% inversions vs. the exact ranking).

## Maximum n-gram length

Increasing the maximum n-gram length produces more unique longer grams, with diminishing returns:

![Unique n-grams vs. max length](images/unique_ngrams_vs_max_length.png)

| Max length | Unique n-grams | vs. len=8 |
|-----------|---------------|-----------|
| 2         | 1.2M          | 16%       |
| 3         | 4.1M          | 54%       |
| 4         | 5.3M          | 70%       |
| 6         | 6.8M          | 89%       |
| 8         | 7.6M          | 100%      |
| 12        | 8.5M          | 113%      |
| 16        | 9.1M          | 120%      |
| 24        | 9.7M          | 128%      |
| 32        | 10.1M         | 133%      |
| 48        | 10.4M         | 137%      |
| 64        | 10.5M         | 139%      |

The default of 8 captures most of the discriminative power. Going to 16 adds ~20% more unique grams but doubles the scan window; going to 64 adds only ~39% total.
