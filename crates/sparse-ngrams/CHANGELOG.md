# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-08-03

### Changed

- **Breaking:** `QueryGrams` consumer callbacks in `QueryGrams::append_char`, `QueryGrams::append_byte`, `QueryGrams::flush`, and `QueryGrams::consume_first` now take `FnMut(NGram, u32, Option<u8>, &[u8])`, additionally receiving each emitted gram's index-folded bytes as a borrowed stack slice at zero extra cost when ignored.

## [0.3.0] - 2026-07-21

### Changed

- **Breaking:** `QueryGrams::min_priority` now returns `u32::MAX` instead of `0` when the active boundary queue is empty, preventing empty states from being selected ahead of active states in state-set reduction loops.

### Fixed

- Fixed `QueryGrams::consume_first` retaining the final trailing byte indefinitely instead of dropping it on a subsequent call, allowing repeated calls to converge to `QueryGrams::default()` without looping forever.

## [0.2.0] - 2026-07-20

### Added

- Added streaming query-time sparse n-gram extraction via `QueryGrams` (`append_char`, `append_byte`, `flush`, `consume_first`, `state`, and `min_priority`), emitting the minimal covering set of grams and supporting cloning, hashing, and equality by canonical active-window state.
- Re-exported `casefold::index_fold_char` at the crate root (adding a dependency on `casefold` 0.1) so callers feeding `QueryGrams::append_byte` can fold characters identically to `QueryGrams::append_char`.

### Changed

- **Breaking:** `collect_sparse_grams_deque` and `collect_sparse_grams_scan` now pass `(gram, idx)` (`FnMut(NGram, u32)`) instead of `gram` (`FnMut(NGram)`) to their `emit` callback, reporting the byte position just after each emitted gram.
- Updated the crate to Rust 2024 edition.

## [0.1.0] - 2026-07-20

### Added

- Deterministic sparse n-gram extraction (lengths `2..=MAX_SPARSE_GRAM_SIZE`, up to 8 bytes) from byte slices using a compact factored bigram-priority model (`bigram_priority`).
- `collect_sparse_grams`, `collect_sparse_grams_deque`, `collect_sparse_grams_scan`, and `max_sparse_grams` extraction APIs.
- Compact 32-bit `NGram` identifier (`NGram::from_bytes`, `NGram::len`, `NGram::is_empty`, `NGram::as_u32`) with optional `serde` (`Serialize` / `Deserialize`) support via the `serde` feature.
- Excluded `data/` (offline bigram model training and verification data) from the published crate package.
