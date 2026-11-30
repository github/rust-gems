# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0](https://github.com/github/rust-gems/compare/geo_filters-v0.4.1...geo_filters-v0.5.0) - 2026-11-27

### Other

- Simplify geo_filters review changes
- Replace geo_filters once_cell with LazyLock
- Replace private once_cell lazy with std
- Link BITS_PER_BLOCK in bitchunks doc comments
- Document parameter constraints and use BITS_PER_BLOCK in mask_size panic message
- Guard `_pdep_u64` in `nth_one` behind `target_feature = "bmi2"` and assert `mask_size` is in `1..=63` in `MaskedBitChunksIterator::new` (resolves code-scanning security alerts)
- Refactor geo_filters unaligned storage into Unaligned<T> wrapper
- Nest PartialOrd match branches in GeoDiffCount
- Use zero-copy unaligned bucket reads for GeoDiffCount::msb
- Use zero-copy unaligned block reads in BitVec
- Avoid unaligned slice casts in GeoDiffCount and BitVec::from_bytes

### Changed

- **Breaking:** `Lookups::get_lookups()` now returns `&'static [std::sync::LazyLock<Lookup>]` instead of `&'static [once_cell::sync::Lazy<Lookup>]`.
- Remove the direct dependency on `once_cell`.

## [0.4.1](https://github.com/github/rust-gems/compare/6d4fd2ff14d3...geo_filters-v0.4.1) - 2026-10-08

### Other

- Use the standard library's version of the Euler-Mascheroni constant

## [0.4.0] - 2026-08-26

### Added

- Expose `GeoConfig::bucket_position_bits` to report the bit width required to store bucket positions for a configuration.

### Changed

- Pack richer compact `u64` keys in `GeoDiffCount::masked_sort_key` using `GeoConfig::bucket_position_bits` and an order-preserving prefix of the next bucket position.

## [0.3.0] - 2026-07-09

### Added

- Add `GeoDiffCountBuilder` (`with_capacity`, `reserve`, `push`, `push_hash`, `extend_by_hashes`, `build`) for faster bulk construction of `GeoDiffCount` filters.

## [0.2.0] - 2026-07-07

### Added

- Add customizable hasher support via `build_hasher::ReproducibleBuildHasher` and `UnstableDefaultBuildHasher` across `FixedConfig`, `VariableConfig`, and predefined filter configs.
- Add little-endian binary serialization and deserialization on `GeoDiffCount` (`GeoDiffCount::write` and `GeoDiffCount::from_bytes`).
- Export `SimHash` publicly and add an optional `serde` feature deriving `Serialize` and `Deserialize` on `SimHash`.
- Add medium-precision diff filter configuration `GeoDiffConfig10` and `GeoDiffCount10`.
- Add metric-space nearest-neighbor support via `Metric`, `MetricSpace`, `GeoDiffMetric`, and `OnesMetric`, using closed-form approximations for expected bucket counts and size estimation.
- Add `GeoDiffCount::masked_sort_key` for fast masked filter ordering.

### Changed

- **Breaking:** Change `Count::size` and `Count::size_with_sketch` to return rounded `usize` estimates and add `Count::size_f32` and `Count::size_with_sketch_f32` for floating-point estimates.
- **Breaking:** Change `GeoDiffCount::sim_hashes_search` to return `(impl Iterator<Item = SimHash> + '_, usize)`; `GeoDiffCount::sim_hashes` now returns an `ExactSizeIterator`.

### Fixed

- Fix `GeoDiffCount` msb/lsb invariants when XORing buckets and building from bit chunks, fix `SimHash` search filtering, and fix building with `--features serde`.

### Other

- Add deterministic PRNG test harness and update `itertools` to 0.15, optional `rand` to 0.10, and `criterion` to 0.8.

## [0.1.0] - 2024-03-13

### Added

- Initial implementation of geometric filters for set cardinality and symmetric difference estimation (`Count`, `GeoDistinctCount`, `GeoDiffCount`, `FixedConfig`, `VariableConfig`, and optional `evaluation` benchmarks and simulations) with repository metadata.

## [0.0.1] - 2024-03-12

### Added

- Initial placeholder release on crates.io.
