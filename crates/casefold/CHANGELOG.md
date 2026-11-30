# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-07-09

### Added

- Compact Unicode simple (1-to-1) case-folding backed by a paged bitmap and run-length encoded table.
- `simple_fold` and `simple_fold_char` for Unicode simple case folding of `String`s and individual `char`s, reusing the input `String` allocation untouched when no characters fold.
- `index_fold` and `index_fold_char` for single-byte-per-character case-folded index keys (lowercased ASCII bytes with the high bit clear, and `0x80 | (cp & 0x7F)` of the folded code point for multibyte characters).
- `utf8_len` helper for computing the UTF-8 sequence byte length from a lead byte.
