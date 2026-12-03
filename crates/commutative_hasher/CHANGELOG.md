# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Update `parking_lot` from 0.12 to 0.13.

## [0.1.1](https://github.com/github/rust-gems/compare/24cec2c...commutative_hasher-v0.1.1) - 2026-11-30

### Other

- Require curve25519-dalek 5.1 in commutative_hasher
- Update rstest requirement from 0.26 to 0.28

## [0.1.0] - 2026-10-06

### Added

- Initial release of `commutative_hasher` with `ParallelHasher` (for parallel, out-of-order block hashing) and `SequentialHasher` (for in-order, buffered hashing producing the same digest) using Ristretto points, generic over 64-byte `digest::Digest` implementations.
- `CommutativeHashDigest` for 32-byte digest inspection and hex encoding/decoding, plus `ParallelHasherError` and `CommutativeHashDigestError`.
- Optional `serde` feature implementing `Serialize` and `Deserialize` for `CommutativeHashDigest`.
