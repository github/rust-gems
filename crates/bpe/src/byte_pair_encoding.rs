use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::hash::Hasher;
use std::ops::Range;

use aneubeck_daachorse::{DoubleArrayAhoCorasick, DoubleArrayAhoCorasickBuilder};
use fnv::{FnvHashMap, FnvHasher};
use itertools::{Either, Itertools};
use serde::de::Visitor;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::backtrack_encoder::BacktrackEncoder;
use crate::bitfield::BitField;

/// Representation of the byte pair dictionary.
/// This struct provides various conversions.
/// We put all of them into a single struct so that they can be reused by different implementations.
#[derive(Serialize, Deserialize)]
pub struct BytePairEncoding {
    /// All the decoded tokens concatenated into
    all_tokens: Vec<u8>,
    /// Start index of each token in all_tokens.
    /// The end is simply the next entry in this vector.
    token_starts: Vec<u32>,
    /// Mapping from hash of token to token id.
    bytes_hash_to_token: FnvHashMap<u32, u32>,
    /// The two tokens from which the token got merged.
    /// If the token is an original one, than the two tokens point back to itself.
    split_table: Vec<(u32, u32)>,
    /// Mapping from a pair of tokens to a merged token if such a merged token exists.
    pair_lookup: FnvHashMap<(u32, u32), u32>,
    /// An aho corasick automaton to find the next longest token in a byte sequence.
    #[serde(
        serialize_with = "serialize_daac",
        deserialize_with = "deserialize_daac"
    )]
    longest_searcher: DoubleArrayAhoCorasick<u32>,
    /// An aho corasick automaton to find ALL tokens in a byte sequence.
    #[serde(
        serialize_with = "serialize_daac",
        deserialize_with = "deserialize_daac"
    )]
    pub(crate) overlapping_searcher: DoubleArrayAhoCorasick<u32>,
    /// An aho corasick automaton to find ALL tokens in a byte sequence which is being processed in reverse order.
    #[serde(
        serialize_with = "serialize_daac",
        deserialize_with = "deserialize_daac"
    )]
    pub(crate) overlapping_searcher_rev: DoubleArrayAhoCorasick<u32>,
    /// Mapping from a token to the next longest prefix token.
    /// This is in principle information represented by the AhoCorasick automaton.
    /// But we don't have efficient access to it and therefore store it here again.
    /// If there is none, then the value is set to u32::MAX.
    next_prefix_match: Vec<u32>,
    /// Hash factor used to prevent hash collisions.
    hash_factor: u64,
}

fn serialize_daac<S: Serializer>(
    daac: &DoubleArrayAhoCorasick<u32>,
    s: S,
) -> Result<S::Ok, S::Error> {
    s.serialize_bytes(&daac.serialize())
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("slice of length 4"),
    )
}

fn validate_daac_bytes(v: &[u8]) -> Result<(), &'static str> {
    const STATE_SIZE: usize = 12;
    const OUTPUT_SIZE: usize = 12;
    const MAX_OUTPUTS: u32 = 0x00ff_ffff;

    if v.len() < 4 {
        return Err("truncated DoubleArrayAhoCorasick states length");
    }
    let states_len = read_u32_le(v, 0);
    if states_len < 256 || !states_len.is_multiple_of(256) {
        return Err("invalid DoubleArrayAhoCorasick states length");
    }
    let states_bytes_len = (states_len as usize)
        .checked_mul(STATE_SIZE)
        .ok_or("DoubleArrayAhoCorasick states byte length overflow")?;
    let outputs_offset = 4usize
        .checked_add(states_bytes_len)
        .ok_or("DoubleArrayAhoCorasick states offset overflow")?;
    let outputs_header_end = outputs_offset
        .checked_add(4)
        .ok_or("DoubleArrayAhoCorasick outputs header overflow")?;
    if v.len() < outputs_header_end {
        return Err("truncated DoubleArrayAhoCorasick states data");
    }

    let outputs_len = read_u32_le(v, outputs_offset);
    if outputs_len > MAX_OUTPUTS {
        return Err("invalid DoubleArrayAhoCorasick outputs length");
    }
    let outputs_bytes_len = (outputs_len as usize)
        .checked_mul(OUTPUT_SIZE)
        .ok_or("DoubleArrayAhoCorasick outputs byte length overflow")?;
    let outputs_end = outputs_header_end
        .checked_add(outputs_bytes_len)
        .ok_or("DoubleArrayAhoCorasick outputs end overflow")?;
    let total_len = outputs_end
        .checked_add(5)
        .ok_or("DoubleArrayAhoCorasick total length overflow")?;
    if v.len() != total_len {
        return Err("unexpected DoubleArrayAhoCorasick byte length");
    }

    let match_kind = v[outputs_end];
    if match_kind > 2 {
        return Err("invalid DoubleArrayAhoCorasick match kind");
    }
    let num_states = read_u32_le(v, outputs_end + 1);
    if num_states > states_len {
        return Err("invalid DoubleArrayAhoCorasick num_states");
    }

    for chunk in v[4..outputs_offset].as_chunks::<STATE_SIZE>().0 {
        let base = read_u32_le(chunk, 0);
        let fail = read_u32_le(chunk, 4);
        let opos_ch = read_u32_le(chunk, 8);
        let output_pos = opos_ch >> 8;
        if base >= states_len || fail >= states_len || output_pos > outputs_len {
            return Err("DoubleArrayAhoCorasick state out of bounds");
        }
    }

    for (i, chunk) in v[outputs_header_end..outputs_end]
        .as_chunks::<OUTPUT_SIZE>()
        .0
        .iter()
        .enumerate()
    {
        let length = read_u32_le(chunk, 4);
        let parent = read_u32_le(chunk, 8);
        if length == 0 || (parent as usize) > i {
            return Err("DoubleArrayAhoCorasick output out of bounds");
        }
    }

    Ok(())
}

struct DaacVisitor;
impl Visitor<'_> for DaacVisitor {
    type Value = DoubleArrayAhoCorasick<u32>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a serialized DoubleArrayAhoCorasick automaton")
    }

    fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
        validate_daac_bytes(v).map_err(E::custom)?;
        Ok(unsafe { DoubleArrayAhoCorasick::deserialize_unchecked(v).0 })
    }
}

fn deserialize_daac<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<DoubleArrayAhoCorasick<u32>, D::Error> {
    d.deserialize_bytes(DaacVisitor)
}

fn token_iter<'a>(all_tokens: &'a [u8], token_starts: &'a [u32]) -> impl Iterator<Item = &'a [u8]> {
    token_starts
        .iter()
        .tuple_windows()
        .map(|(start, end)| &all_tokens[*start as usize..*end as usize])
}

fn next_match(longest_searcher: &DoubleArrayAhoCorasick<u32>, text: &[u8]) -> Option<u32> {
    longest_searcher
        .leftmost_find_iter(text)
        .map(|m| m.value())
        .next()
}

fn is_valid_token_pair(
    pair_lookup: &FnvHashMap<(u32, u32), u32>,
    split_table: &[(u32, u32)],
    mut token1: u32,
    mut token2: u32,
) -> bool {
    // Keep track of the maximum token which can still be chosen across the split point.
    let mut limit = u32::MAX;
    loop {
        // Check whether BPE would choose a different token pair across the split point.
        if let Some(combined) = pair_lookup.get(&(token1, token2)) {
            if *combined < limit {
                return false;
            }
        }
        // Reverse the merge operation from BPE.
        if token1 > token2 {
            limit = token1;
            token1 = split_table[token1 as usize].1;
            if token1 == limit {
                limit = token2 + 1;
                token2 = split_table[token2 as usize].0;
                if token2 + 1 == limit {
                    return true;
                }
            }
        } else {
            limit = token2 + 1;
            token2 = split_table[token2 as usize].0;
            if token2 + 1 == limit {
                limit = token1;
                token1 = split_table[token1 as usize].1;
                if token1 == limit {
                    return true;
                }
            }
        }
    }
}

fn token_range(token_starts: &[u32], token_id: u32) -> Range<usize> {
    let idx = token_id as usize;
    token_starts[idx] as usize..token_starts[idx + 1] as usize
}

fn token_bytes<'a>(all_tokens: &'a [u8], token_starts: &[u32], token_id: u32) -> &'a [u8] {
    &all_tokens[token_range(token_starts, token_id)]
}

fn hash_bytes(bytes: &[u8], factor: u64) -> u32 {
    let mut hasher = FnvHasher::default();
    // Write the length ourselves instead of `bytes.hash(&mut hasher)`. The slice impl
    // prefixes it with `write_usize`, which is native-endian and pointer-sized, so the
    // same token hashed differently on big-endian or 32-bit targets and the hardcoded
    // hash factors stopped preventing collisions (`from_dictionary` then panics).
    // On 64-bit little-endian this writes exactly the same bytes as before.
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
    // Note: we save 1/3 of space for the hashmap by only using the most significant bits of the hash.
    // To make them unique for the given tokens, we have to add unfortunately another multiplication.
    ((hasher.finish().wrapping_mul(factor)) >> 32) as u32
}

/// Find a suitable hash factor for the given tiktoken data that prevents collisions when
/// constructing a [`BytePairEncoding`] from those tokens.
#[cfg(all(feature = "rand", feature = "tiktoken"))]
pub fn find_hash_factor_for_tiktoken(data: &str) -> Result<u64, base64::DecodeError> {
    Ok(find_hash_factor_for_dictionary(read_tiktoken(data)?))
}

/// Find a suitable hash factor for a set of given tokens that prevents collisions when
/// constructing a [`BytePairEncoding`] from those tokens.
#[cfg(feature = "rand")]
pub fn find_hash_factor_for_dictionary(tokens: impl IntoIterator<Item = Vec<u8>>) -> u64 {
    use std::collections::HashSet;

    use rand::RngExt;

    let all_tokens = tokens.into_iter().collect_vec();
    let mut rnd = rand::rng();
    loop {
        let factor: u64 = rnd.random();
        let mut seen = HashSet::new();
        if all_tokens
            .iter()
            .all(|token| seen.insert(hash_bytes(token, factor)))
        {
            return factor;
        }
    }
}

fn find_token_by_bytes(
    all_tokens: &[u8],
    token_starts: &[u32],
    bytes_hash_to_token: &FnvHashMap<u32, u32>,
    bytes: &[u8],
    hash_factor: u64,
) -> Option<u32> {
    let hash = hash_bytes(bytes, hash_factor);
    let token = *bytes_hash_to_token.get(&hash)?;
    if token_bytes(all_tokens, token_starts, token) == bytes {
        Some(token)
    } else {
        None
    }
}

/// Read the tokens from a tiktoken data file, which contains base64 encoded tokens at
/// the start of each line, in descending frequency order.
#[cfg(feature = "tiktoken")]
pub fn read_tiktoken(data: &str) -> Result<Vec<Vec<u8>>, base64::DecodeError> {
    use base64::prelude::*;
    data.lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let encoded_token = line
                .split_whitespace()
                .next()
                .expect("non-empty line has first field");
            BASE64_STANDARD.decode(encoded_token)
        })
        .try_collect()
}

impl BytePairEncoding {
    /// Construct a BytePairEncoding instance from a tiktoken data file.
    /// A suitable hash factor may be necessary to prevent hash collisions, which can be
    /// found using [`find_hash_factor_for_tiktoken`].
    ///
    /// The recommended approach is to store the serialized value and reuse that,
    /// to prevent repeating the cost of computing the hash factor and encoding.
    #[cfg(feature = "tiktoken")]
    pub fn from_tiktoken(
        data: &str,
        hash_factor: Option<u64>,
    ) -> Result<Self, base64::DecodeError> {
        Ok(Self::from_dictionary(read_tiktoken(data)?, hash_factor))
    }

    /// Construct a BytePairEncoding instance from an iterator that enumerates all tokens.
    /// A suitable hash factor may be necessary to prevent hash collisions, which can be
    /// found using [`find_hash_factor_for_dictionary`].
    ///
    /// The recommended approach is to store the serialized value and reuse that,
    /// to prevent repeating the cost of computing the hash factor and encoding.
    pub fn from_dictionary(
        tokens: impl IntoIterator<Item = Vec<u8>>,
        hash_factor: Option<u64>,
    ) -> Self {
        let hash_factor = hash_factor
            .inspect(|f| assert_ne!(*f, 0, "hash factor must be larger than zero"))
            .unwrap_or(1);
        let mut all_tokens = Vec::new();
        let mut all_tokens_rev = Vec::new();
        let mut token_starts = vec![0];
        let mut bytes_hash_to_token = FnvHashMap::default();
        for (i, token) in tokens.into_iter().enumerate() {
            bytes_hash_to_token.insert(hash_bytes(&token, hash_factor), i as u32);
            all_tokens_rev.extend(token.iter().copied().rev());
            all_tokens.extend(token);
            token_starts.push(all_tokens.len() as u32);
        }
        assert_eq!(bytes_hash_to_token.len() + 1, token_starts.len());

        let longest_searcher = DoubleArrayAhoCorasickBuilder::new()
            .match_kind(aneubeck_daachorse::MatchKind::LeftmostLongest)
            .build(token_iter(&all_tokens, &token_starts))
            .expect("failed to build AhoCorasick");

        let overlapping_searcher =
            DoubleArrayAhoCorasick::<u32>::new(token_iter(&all_tokens, &token_starts)).expect("");
        let overlapping_searcher_rev =
            DoubleArrayAhoCorasick::<u32>::new(token_iter(&all_tokens_rev, &token_starts))
                .expect("");

        let next_prefix_match: Vec<_> = token_iter(&all_tokens, &token_starts)
            .map(|token| {
                next_match(&longest_searcher, &token[0..token.len() - 1]).unwrap_or(u32::MAX)
            })
            .collect();

        let mut split_table = vec![];
        let mut pair_lookup = FnvHashMap::default();
        // Reverse engineer the merge/split table.
        for (id, token) in token_iter(&all_tokens, &token_starts).enumerate() {
            let mut token1 = next_prefix_match[id];
            while token1 != u32::MAX {
                let rest = &token[token_range(&token_starts, token1).len()..];
                if let Some(token2) = find_token_by_bytes(
                    &all_tokens,
                    &token_starts,
                    &bytes_hash_to_token,
                    rest,
                    hash_factor,
                ) {
                    if token1 < id as u32
                        && token2 < id as u32
                        && is_valid_token_pair(&pair_lookup, &split_table, token1, token2)
                    {
                        pair_lookup.insert((token1, token2), id as u32);
                        split_table.push((token1, token2));
                        break;
                    }
                }
                token1 = next_prefix_match[token1 as usize];
            }
            if token1 == u32::MAX {
                split_table.push((id as u32, id as u32));
            }
        }
        let bpe = Self {
            all_tokens,
            token_starts,
            bytes_hash_to_token,
            overlapping_searcher,
            overlapping_searcher_rev,
            longest_searcher,
            next_prefix_match,
            pair_lookup,
            split_table,
            hash_factor,
        };
        for token_id in 0..bpe.num_tokens() as u32 {
            let bytes = bpe.token_bytes(token_id);
            let tokens = bpe.encode_via_bitfield(bytes);
            assert_eq!(
                tokens,
                vec![token_id],
                "token {token_id} with bytes {bytes:?} encodes to {tokens:?} instead of to itself"
            );
        }
        bpe
    }

    /// Return the number of tokens in this BPE dictionary.
    pub fn num_tokens(&self) -> usize {
        self.token_starts.len() - 1
    }

    /// Converts a token id into its corresponding token bytes.
    /// Panics if the token_id is not within the valid 0..num_tokens() range!
    pub fn token_bytes(&self, token_id: u32) -> &[u8] {
        token_bytes(&self.all_tokens, &self.token_starts, token_id)
    }

    pub(crate) fn is_valid_token_pair(&self, token1: u32, token2: u32) -> bool {
        is_valid_token_pair(&self.pair_lookup, &self.split_table, token1, token2)
    }

    /// Returns the length of the decoded byte slice of a token.
    pub fn token_len(&self, token_id: u32) -> usize {
        token_range(&self.token_starts, token_id).len()
    }

    /// Returns the first longest match in the provided text.
    pub(crate) fn next_match(&self, text: &[u8]) -> Option<u32> {
        next_match(&self.longest_searcher, text)
    }

    /// Returns the next token which shares the longest prefix with the specified token.
    pub(crate) fn next_prefix(&self, token_id: u32) -> Option<u32> {
        let prefix = self.next_prefix_match[token_id as usize];
        if prefix == u32::MAX {
            None
        } else {
            Some(prefix)
        }
    }

    fn find_token_by_bytes(&self, bytes: &[u8]) -> Option<u32> {
        find_token_by_bytes(
            &self.all_tokens,
            &self.token_starts,
            &self.bytes_hash_to_token,
            bytes,
            self.hash_factor,
        )
    }

    /// Decode a sequence of tokens back to its original byte sequence.
    /// Note: we don't return here a str, since not every token sequence corresponds to a valid
    /// utf8 sequence.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Vec<u8> {
        let mut text = vec![];
        for token in tokens {
            text.extend(self.token_bytes(*token));
        }
        text
    }

    /// Computes for every prefix of the input text a corresponding last token.
    pub(crate) fn encode_all_prefixes(&self, text: &[u8]) -> Vec<u32> {
        let mut last_token = Vec::with_capacity(text.len());
        let mut state = self.overlapping_searcher.start_state();
        for (pos, c) in text.iter().enumerate() {
            let (s, iter) = self.overlapping_searcher.consume(state, pos + 1, *c);
            state = s;
            for m in iter {
                let new_token = m.value();
                let new_range = m.start()..m.end();
                assert_eq!(new_range.end, last_token.len() + 1);
                if new_range.start == 0 {
                    last_token.push(new_token);
                    break;
                } else {
                    let prev_token = last_token[new_range.start - 1];
                    if self.is_valid_token_pair(prev_token, new_token) {
                        last_token.push(new_token);
                        break;
                    }
                }
            }
        }
        last_token
    }

    /// Returns the backtracking encoder for the text, or the token if the text is a single token.
    /// The bytes of a token always encode to that token, i.e. there is nothing to search for then.
    /// This is the common case for pre-tokenized text, and it needs none of the encoder's buffers.
    fn backtrack<'a>(&'a self, text: &'a [u8]) -> Either<u32, BacktrackEncoder<'a>> {
        let next_token = self.next_match(text);
        match next_token {
            Some(token) if self.token_len(token) == text.len() => Either::Left(token),
            _ => Either::Right(BacktrackEncoder::with_next_token(
                self,
                text,
                text.len() / 3,
                next_token,
            )),
        }
    }

    /// Counts the number tokens produced when encoding the text.
    pub fn count(&self, text: &[u8]) -> usize {
        let mut enc = match self.backtrack(text) {
            Either::Left(_) => return 1,
            Either::Right(enc) => enc,
        };
        while enc.step().is_some() {}
        enc.count()
    }

    /// Returns the token count iff the total token count stays below the specified `token_limit`.
    /// Otherwise, it returns none.
    /// This function can be faster than `count` when the token_limit is much smaller than the provided text.
    pub fn count_till_limit(&self, text: &[u8], token_limit: usize) -> Option<usize> {
        let mut enc = match self.backtrack(text) {
            Either::Left(_) => return (token_limit >= 1).then_some(1),
            Either::Right(enc) => enc,
        };
        // When the text has exactly the desired number of tokens, then it could in theory happen that
        // the token_limit is exceeded before the end of the text is reached (and a different encoding is tested).
        // To be on the "safe" side, we add a little buffer for such cases.
        // TODO: Determine exactly how large this buffer must be in the worst case.
        let limit_with_buffer = token_limit.saturating_add(10);
        while enc.step().is_some() {
            if enc.count() > limit_with_buffer {
                return None;
            }
        }
        if enc.count() <= token_limit {
            Some(enc.count())
        } else {
            None
        }
    }

    pub fn encode_via_table(&self, text: &[u8]) -> Vec<u32> {
        let last_token = self.encode_all_prefixes(text);
        let mut encoded = Vec::with_capacity(text.len() / 3);
        let mut pos = text.len();
        while pos > 0 {
            let token = last_token[pos - 1];
            encoded.push(token);
            pos -= self.token_len(token);
        }
        encoded.reverse();
        encoded
    }

    pub fn encode_via_backtracking(&self, text: &[u8]) -> Vec<u32> {
        let mut enc = match self.backtrack(text) {
            Either::Left(token) => return vec![token],
            Either::Right(enc) => enc,
        };
        while enc.step().is_some() {}
        enc.into_tokens()
    }

    fn encode_into_bitfield(&self, bytes: &[u8]) -> (BitField, usize) {
        // Reserve for every byte a bit in the bitfield.
        let mut bitfield = BitField::new(bytes.len() + 1);
        let mut heap = BinaryHeap::with_capacity(bytes.len() * 2);
        heap.extend((0..bytes.len().saturating_sub(1)).filter_map(|i| {
            self.find_token_by_bytes(&bytes[i..i + 2])
                .map(|e| Reverse((e, i as u32)))
        }));
        let mut count = bytes.len();
        while let Some(Reverse((token, start))) = heap.pop() {
            let start = start as usize;
            if !bitfield.is_set(start) {
                continue;
            }
            let mid = bitfield.successor(start + 1);
            if mid >= bytes.len() {
                continue;
            }
            let end = bitfield.successor(mid + 1);
            if self.token_len(token) != end - start {
                continue;
            }
            bitfield.clear(mid);
            count -= 1;
            if end < bytes.len() {
                let new_end = bitfield.successor(end + 1);
                if let Some(e) = self.find_token_by_bytes(&bytes[start..new_end]) {
                    heap.push(Reverse((e, start as u32)));
                }
            }
            if start > 0 {
                let new_start = bitfield.predecessor(start - 1);
                if let Some(e) = self.find_token_by_bytes(&bytes[new_start..end]) {
                    heap.push(Reverse((e, new_start as u32)));
                }
            }
        }
        (bitfield, count)
    }

    fn bitfield_into_tokens(&self, bytes: &[u8], bitfield: BitField, count: usize) -> Vec<u32> {
        let mut encoded = Vec::with_capacity(count);
        let mut start = 0;
        while start < bytes.len() {
            let end = bitfield.successor(start + 1);
            let token = self.find_token_by_bytes(&bytes[start..end]).expect("");
            encoded.push(token);
            start = end;
        }
        encoded
    }

    pub fn encode_via_bitfield(&self, text: &[u8]) -> Vec<u32> {
        let (bitfield, count) = self.encode_into_bitfield(text);
        self.bitfield_into_tokens(text, bitfield, count)
    }

    /// It is not recommended to use this function, since it doesn't output the correct BPE encoded sequence.
    pub fn encode_greedy(&self, text: &[u8]) -> Vec<u32> {
        self.longest_searcher
            .leftmost_find_iter(text)
            .map(|m| m.value())
            .collect()
    }

    /// This function computes the shortest possible encoding sequence which will usually differ from the
    /// tokenization produced by the original BPE algorithm.
    pub fn encode_minimal(&self, text: &[u8]) -> Vec<u32> {
        let mut last_token: Vec<(u32, u32)> = Vec::with_capacity(text.len());
        let mut state = self.overlapping_searcher_rev.start_state();
        for (pos, c) in text.iter().rev().enumerate() {
            let (s, iter) = self.overlapping_searcher_rev.consume(state, pos + 1, *c);
            state = s;
            let mut best = (0, u32::MAX);
            for m in iter {
                if m.start() == 0 {
                    best = (m.value(), 1);
                    break;
                } else if last_token[m.start() - 1].1 + 1 < best.1 {
                    best = (m.value(), last_token[m.start() - 1].1 + 1)
                }
            }
            last_token.push(best);
        }
        let mut encoded = Vec::with_capacity(last_token.last().map(|l| l.1 as usize).unwrap_or(0));
        let mut pos = text.len();
        while pos > 0 {
            let token = last_token[pos - 1].0;
            encoded.push(token);
            pos -= self.token_len(token);
        }
        encoded
    }

    /// This function computes the encoding while randomly rejecting some merges.
    /// Result of the encoding will be non-deterministic unless `seed` is provided.
    /// Implementation loosely follows original BPE dropout paper: https://arxiv.org/abs/1910.13267
    ///
    /// In more detail: the tokenization uses dynamic programming, i.e. it models the tokenization as a graph,
    /// where every position between text bytes is a node and two nodes are connected when the text slice between those two nodes matches a token.
    // It then tries to find the shortest possible path from the beginning of the text till the end, i.e. it finds the shortest possible encoding.
    // For this nodes are processed from right to left. At each node, edges starting at that node and ending on the right are tested and
    // the one producing the shortest path is stored together with the length of the shortest path to that node.
    // The length of the shortest path is stored as second value, the edge (or rather token) is stored as first value.
    // Then, we walk in reverse direction through the table along the shortest path.
    // Note: the reason for constructing the table from back to front is that
    // the reconstruction outputs the path from start till end (i.e. we don't have to reverse the path afterwards).
    //
    // For the dropout (when dropout > 0.0), we uniformly drop edges from the graph, but always keep the one-byte tokens such that the graph stays connected.
    // Note: this is very different from how BPE works and cannot produce the same output as the algorithm
    // in the [paper's repository](https://github.com/VProv/BPE-Dropout/blob/master/bpe.py#L98), for two main reasons:
    //   - `encode_minimal` already doesn't follow the original heap-based BPE procedure
    //   - BPE-dropout authors discard all multi-byte tokens for each word separately, while this implementation does not split the "sentence" into words first
    //     and hence may include previously discarded token later down the byte stream. At the sentence level though we don't expect it to make much difference.
    //     Also, this implementation of BPE constructs merges on the fly from the set of tokens, hence might come up with a different set of merges with the same dictionary.
    #[cfg(feature = "rand")]
    pub fn encode_minimal_dropout<R: rand::RngExt>(
        &self,
        text: &[u8],
        dropout: f32,
        mut rng: R,
    ) -> Vec<u32> {
        assert!(0.0 <= dropout);
        assert!(dropout <= 1.0);

        let mut last_token: Vec<(u32, u32)> = Vec::with_capacity(text.len());
        let mut state = self.overlapping_searcher_rev.start_state();
        for (pos, c) in text.iter().rev().enumerate() {
            let (s, iter) = self.overlapping_searcher_rev.consume(state, pos + 1, *c);
            state = s;
            let mut best = (0, u32::MAX);
            for m in iter {
                if m.end() > m.start() + 1 && dropout >= rng.random() {
                    continue;
                }
                if m.start() == 0 {
                    best = (m.value(), 1);
                    break;
                } else if last_token[m.start() - 1].1 + 1 < best.1 {
                    best = (m.value(), last_token[m.start() - 1].1 + 1);
                }
            }
            last_token.push(best);
        }
        let mut encoded = Vec::with_capacity(last_token.last().map(|l| l.1 as usize).unwrap_or(0));
        let mut pos = text.len();
        while pos > 0 {
            let token = last_token[pos - 1].0;
            encoded.push(token);
            pos -= self.token_len(token);
        }
        encoded
    }
}

/// Create a random test string for the given [`BytePairEncoding`]. The string will be at least [`min_bytes`] long.
#[cfg(feature = "rand")]
pub fn create_test_string(bpe: &BytePairEncoding, min_bytes: usize) -> String {
    create_test_string_with_predicate(bpe, min_bytes, |_| true)
}

/// Create a random test string for the given [`BytePairEncoding`]. The string will be at least [`min_bytes`] long.
/// The given predicate enforces other properties on the generated string. Note that this can hurt performance or
/// even cause non-termination!
#[cfg(feature = "rand")]
pub fn create_test_string_with_predicate(
    bpe: &BytePairEncoding,
    min_bytes: usize,
    predicate: impl Fn(&str) -> bool,
) -> String {
    use rand::{rng, RngExt};
    // the string we accumulated thus far
    let mut result = String::new();
    // the tokens we added so we can backtrack
    let mut tokens = Vec::new();
    'keep: while result.len() < min_bytes {
        // try a few times to find a suitable token
        'next: for _ in 0..8 {
            // pick a random token and provisionally add it
            let i = rng().random_range(0..bpe.num_tokens()) as u32;
            // We only use tokens that are valid UTF-8. This is true for ~99% of tokens in OpenAI's
            // token set. The chance of constructing a valid UTF-8 character across a token boundary
            // by picking random tokens is so small that it is unlikely to happen anyway.
            if let Ok(token) = std::str::from_utf8(bpe.token_bytes(i)) {
                result.push_str(token);
            } else {
                continue 'next;
            }
            if predicate(&result) {
                tokens.push(i);
                continue 'keep;
            } else {
                result.truncate(result.len() - bpe.token_len(i));
            }
        }
        // we didn't find anything after a few tries, backtrack
        if let Some(i) = tokens.pop() {
            result.truncate(result.len() - bpe.token_len(i));
        }
    }
    result
}

#[cfg(feature = "rand")]
pub fn select_test_string(text: &str, min_bytes: usize) -> &str {
    use rand::{rng, RngExt};
    let mut start = rng().random_range(0..text.len() - min_bytes);
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = start + min_bytes;
    while !text.is_char_boundary(end) {
        end += 1;
    }
    &text[start..end]
}

/// Generate test bytes by concatenating random tokens.
#[cfg(feature = "rand")]
pub fn create_test_bytes(bpe: &BytePairEncoding, min_bytes: usize) -> Vec<u8> {
    use rand::{rng, RngExt};
    let mut result = Vec::new();
    while result.len() < min_bytes {
        let i = rng().random_range(0..bpe.num_tokens());
        result.extend(bpe.token_bytes(i as u32));
    }
    result
}

#[cfg(test)]
mod tests {
    use aneubeck_daachorse::DoubleArrayAhoCorasick;

    use super::{hash_bytes, read_u32_le, validate_daac_bytes, BytePairEncoding};

    /// The hash must not depend on the target. It keys the serialized `bytes_hash_to_token`,
    /// and a hardcoded hash factor is only collision-free for one particular mapping.
    /// These are the values 64-bit little-endian has always produced, so a target whose
    /// hashes drift fails here, and so does a change that would break existing users.
    #[test]
    fn hash_bytes_is_the_same_on_every_target() {
        // The factor `bpe-openai` uses for cl100k_base, o200k_base and voyage3_base.
        const FACTOR: u64 = 17846336922010275747;
        assert_eq!(hash_bytes(b"", FACTOR), 3616665607);
        assert_eq!(hash_bytes(b"a", FACTOR), 2433636812);
        assert_eq!(hash_bytes(b" the", FACTOR), 1767689079);
        assert_eq!(hash_bytes(b"hello", FACTOR), 2209557787);
        assert_eq!(hash_bytes("🦀".as_bytes(), FACTOR), 2548432741);
        // Tiktoken vocabularies contain arbitrary bytes, not just UTF-8.
        assert_eq!(hash_bytes(&[0, 0xff, 0x80], FACTOR), 3276605559);
    }

    #[test]
    #[should_panic]
    fn token_bytes_out_of_bounds_panics() {
        let tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let bpe = BytePairEncoding::from_dictionary(tokens, None);
        let _ = bpe.token_bytes(999);
    }

    /// "ab" and "abc" are tokens, "abcd" is not, and the longest match "abc" of "abcab" is only
    /// the start of the text.
    #[test]
    fn backtracking_handles_single_tokens() {
        let tokens = (0..=255u8)
            .map(|b| vec![b])
            .chain([b"ab".to_vec(), b"abc".to_vec()]);
        let bpe = BytePairEncoding::from_dictionary(tokens, None);
        for (text, expected) in [
            ("", vec![]),
            ("a", vec![97]),
            ("ab", vec![256]),
            ("abc", vec![257]),
            ("abcd", vec![257, 100]),
            ("abcab", vec![257, 256]),
            ("ba", vec![98, 97]),
        ] {
            let text = text.as_bytes();
            assert_eq!(bpe.encode_via_backtracking(text), expected);
            assert_eq!(bpe.encode_via_bitfield(text), expected);
            assert_eq!(bpe.count(text), expected.len());
            for limit in 0..4 {
                assert_eq!(
                    bpe.count_till_limit(text, limit),
                    (expected.len() <= limit).then_some(expected.len())
                );
            }
        }
    }

    #[test]
    fn validate_daac_bytes_checks_invariants() {
        let pma =
            DoubleArrayAhoCorasick::<u32>::new(vec!["a", "ab", "bab"]).expect("valid patterns");
        let valid = pma.serialize();
        assert!(validate_daac_bytes(&valid).is_ok());

        // Truncated input
        assert!(validate_daac_bytes(&valid[..valid.len() - 1]).is_err());

        // Non-multiple-of-256 states_len
        let mut bad_states_len = valid.clone();
        bad_states_len[0..4].copy_from_slice(&255u32.to_le_bytes());
        assert!(validate_daac_bytes(&bad_states_len).is_err());

        // Out-of-bounds state `base`
        let mut bad_base = valid.clone();
        bad_base[4..8].copy_from_slice(&9999u32.to_le_bytes());
        assert!(validate_daac_bytes(&bad_base).is_err());

        // Out-of-bounds state `fail`
        let mut bad_fail = valid.clone();
        bad_fail[8..12].copy_from_slice(&9999u32.to_le_bytes());
        assert!(validate_daac_bytes(&bad_fail).is_err());

        // Out-of-bounds output `parent` (self-referential 1-based parent == 1 at index 0)
        let states_len = read_u32_le(&valid, 0) as usize;
        let first_output_parent_offset = 4 + states_len * 12 + 4 + 8;
        let mut bad_parent = valid.clone();
        bad_parent[first_output_parent_offset..first_output_parent_offset + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        assert!(validate_daac_bytes(&bad_parent).is_err());
    }
}
