# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.3](https://github.com/github/rust-gems/compare/bpe-openai-v0.3.2...bpe-openai-v0.3.3) - 2026-11-30

### Fixed

- Assert in `Pretokenizer::split` that every regex match consumes at least one character to prevent infinite loops on empty-matching patterns (resolves code-scanning security alerts).

## [0.3.2](https://github.com/github/rust-gems/compare/01fa926a1197...bpe-openai-v0.3.2) - 2026-10-08

### Other

- Update base64 requirement from 0.22 to 0.23

## [0.3.1] - 2026-08-26

### Changed

- Optimize pretokenization in `Pretokenizer::split` by using `Regex::find` instead of `Captures`.

### Other

- Update `tiktoken-rs` dev-dependency from 0.6 to 0.12.

## [0.3.0] - 2025-05-07

### Added

- Add Voyage 3 tokenizer (`voyage3_base`) and NFC Unicode normalization support (`normalizer` module, `Normalizable`, `NormalizedString`, `Tokenizer::normalize`).

### Changed

- **Breaking:** Add `nfc: bool` parameter to `Tokenizer::new` and `Tokenizer::new_lookahead`, accept `Normalizable` inputs in `Tokenizer::count` and `Tokenizer::encode`, and take `&NormalizedString` in `Tokenizer::count_till_limit`.
- Relax `bpe` and `base64` dependency version requirements and add `unicode-normalization`.

## [0.2.1] - 2024-12-06

### Fixed

- Fix `Tokenizer::count_till_limit` to accumulate consumed token counts across pretokenized pieces instead of returning the remaining token budget.
- Fix clippy and unnecessary lifetime warnings on newer Rust toolchains.

## [0.2.0] - 2024-10-22

### Added

- Add `Tokenizer` and `Pretokenizer` with OpenAI regex input splitting (`cl100k_base`, `o200k_base`), replacing look-ahead regexes with multi-pattern automata for >3x faster pretokenization.
- Add `Tokenizer::count_till_limit` accounting for input splitting.

### Changed

- Bundle compressed tiktoken vocabulary files directly in the crate instead of depending on `tiktoken-rs` at build time.

### Removed

- **Breaking:** Drop legacy `r50k` and `p50k` token sets and replace bare `cl100k` and `o200k` accessors with pretokenizing `cl100k_base` and `o200k_base` tokenizers.

## [0.1.0] - 2024-10-07

### Added

- Initial release providing prebuilt serialized OpenAI `BytePairEncoding` instances generated at build time (`cl100k`, `o200k`, `p50k`, `r50k`) and re-exporting `bpe`.
