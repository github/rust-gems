# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2](https://github.com/github/rust-gems/compare/string-offsets-v0.2.1...string-offsets-v0.2.2) - 2026-11-30

### Changed

- `StringOffsets::new` and `StringOffsets::from_bytes` now panic if `content.len() >= u32::MAX` and document this precondition.

### Fixed

- Use saturating arithmetic in `utf8_to_char` (and therefore `utf8_to_utf16`) and `line_to_utf8_end` to avoid integer overflow on large offsets (resolves code-scanning security alerts).

## [0.2.1](https://github.com/github/rust-gems/compare/7ac476f29a2d...string-offsets-v0.2.1) - 2026-10-08

### Fixed

- fix npm build
- fix lints

### Other

- Bump js-yaml
- Bump browserslist
- *(deps)* update js-yaml to 3.15.1
- Bump the npm_and_yarn group across 1 directory with 1 update
- Bump jest and @types/jest in /crates/string-offsets/js
- and more :(
- lints + build errors
- Bump the npm_and_yarn group across 1 directory with 2 updates
- Merge pull request #103 from github/deps/npm-updates-2026-03-12
- *(deps)* update cargo dependencies
- Bump minimatch
- Update criterion requirement from 0.7 to 0.8
- Update criterion requirement from 0.6 to 0.7
- Update criterion requirement from 0.5 to 0.6

## [0.2.0] - 2025-03-28

### Added

- Add optional `wasm` feature (`wasm-bindgen`) and WebAssembly/JavaScript wrapper package in `crates/string-offsets/js`.
- Make tracked offset features configurable at compile time via `AllConfig` (default on `StringOffsets<C = AllConfig>`) and `OnlyLines`.
- Add `StringOffsets::len` and `StringOffsets::is_empty` methods and Criterion benchmarks.

### Changed

- Simplify `BitRank` and improve offset conversion performance.

### Fixed

- Fix 64-bit `UTF8_WIDTH` constant typing in `utf8_width` on 32-bit targets such as `wasm32`.

### Other

- Update `rand` and `rand_chacha` dev-dependencies to 0.9.

## [0.1.0] - 2024-11-13

### Added

- Initial release of `StringOffsets` and `Pos` for converting between UTF-8 byte offsets, UTF-16 code units, Unicode scalar values (`char`s), and 0-based line/column positions.
