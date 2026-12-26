# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Optimize the token pair lookup of `BytePairEncoding` with a cheaper hash function. This speeds up `count`, `encode_via_backtracking`, `encode_via_table` and the `AppendableEncoder`. The serialized format does not change.

## [0.2.4](https://github.com/github/rust-gems/compare/bpe-v0.2.3...bpe-v0.2.4) - 2026-11-30

### Other

- Remove RustSec dependencies from benchmarks
- Enable benchmark library regression tests
- Fix benchmark tokenizer API calls
- Replace unmaintained tokenizer benchmark dependencies
- Replace unwrap() calls in validate_daac_bytes_checks_invariants test
- Use slice try_into in read_u32_le
- Avoid unwrap() in validate_daac_bytes to satisfy clippy::unwrap_used
- Validate DAAC deserialization and check token bounds in bpe

## [0.2.3](https://github.com/github/rust-gems/compare/6d4fd2ff14d3...bpe-v0.2.3) - 2026-10-08

### Other

- Publish crates to crates.io via trusted publishing
- Update base64 requirement from 0.22 to 0.23

## [0.2.2] - 2026-08-26

### Added

- Add `BytePairEncoding::encode_minimal_dropout` behind the `rand` feature for randomized minimal BPE encoding.

### Fixed

- Fix `hash_bytes` to encode slice lengths as little-endian `u64` bytes so token hashes match across big-endian and 32-bit targets.

### Other

- Cite the "Incremental BPE Tokenization" paper in `README.md`.
- Update `itertools` to 0.15, optional `rand` to 0.10, and `tiktoken-rs` dev-dependency to 0.12.

## [0.2.1] - 2025-05-07

### Fixed

- Fix compiler lints and unnecessary lifetime warnings on newer Rust toolchains.

### Other

- Update `itertools` from 0.12 to 0.14 and optional `rand` from 0.8 to 0.9.

## [0.2.0] - 2024-10-22

### Added

- Verify during `BytePairEncoding::from_dictionary` construction that every token encodes back to itself.
- Add `read_tiktoken` and string test helpers (`create_test_string`, `create_test_string_with_predicate`, `select_test_string`).

### Changed

- **Breaking:** Replace the `tiktoken-rs` feature with the `tiktoken` feature (`base64`) and update `BytePairEncoding::from_tiktoken` and `find_hash_factor_for_tiktoken` to parse raw tiktoken data directly instead of taking `&tiktoken_rs::CoreBPE`.

### Other

- Clarify `BytePairEncoding::count_till_limit` documentation, reorganize equivalence tests into `bpe-openai` and `crates/bpe/tests`, and remove the unused `rmp-serde` dependency.

## [0.1.0] - 2024-10-07

### Removed

- **Breaking:** Remove embedded `BytePairEncoding::cl100k` and `BytePairEncoding::o200k` dictionaries from `bpe` in favor of the `bpe-openai` crate.

### Other

- Add `o200k` correctness test, add worst-case benchmark results to `README.md`, and disable the benchmark target as a test target.

## [0.0.1] - 2024-10-03

### Added

- Initial release of fast, exact Byte-Pair Encoding algorithms (`BytePairEncoding`, `AppendableEncoder`, `PrependableEncoder`, `IntervalEncoding`), dictionary construction (`from_dictionary`, `from_tiktoken`), token counting (`count`, `count_till_limit`), `cl100k` and `o200k` dictionaries, and optional `rand` and `tiktoken-rs` features.
