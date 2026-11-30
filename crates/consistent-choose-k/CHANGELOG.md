# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.3](https://github.com/github/rust-gems/compare/5eeca083b7ef...consistent-choose-k-v0.1.3) - 2026-11-30

### Changed

- Assert `k <= n` in `ConsistentReservoir::new` (panicking if `k > n`) to resolve code-scanning security alerts.

## [0.1.2] - 2026-10-07

### Changed

- Allow constructing a `ConsistentPermutation` of zero elements (`n == 0`), yielding an empty iterator instead of panicking.

## [0.1.1] - 2026-09-04

### Other

- Version bump to test automated trusted publishing to crates.io (no functional changes).

## [0.1.0] - 2026-09-02

### Added

- Initial release of `consistent-choose-k` with `ConsistentChooseKHasher` for stateless consistent choose-k hashing, `ConsistentHasher` (`ConsistentHashIterator` and `ConsistentHashRevIterator`), `HashSequence`, `HashSeqBuilder`, and `ManySeqBuilder`.
- `ConsistentNodeMap` for deletion-tolerant consistent node placement.
- `ConsistentPermutation` and `ConsistentReservoir` for key-driven consistent permutation and online reservoir sampling.
