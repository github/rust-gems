# AGENTS.md

## Maintaining Crate Changelogs

Every publishable crate under `crates/<crate>/` maintains its own `crates/<crate>/CHANGELOG.md` following [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html). There is no root `CHANGELOG.md`.

### Updating `CHANGELOG.md` on Changes

Whenever a change modifies a publishable crate's public API, observable behavior, performance, Cargo features, MSRV, or runtime dependencies, add concise bullet point(s) under `## [Unreleased]` in `crates/<crate>/CHANGELOG.md` under the appropriate Keep a Changelog heading (`### Added`, `### Changed`, `### Deprecated`, `### Removed`, `### Fixed`, or `### Security`).

- Prefix breaking changes with `**Breaking:**` (for example, `- **Breaking:** ...`).
- Describe only changes affecting that publishable crate; do not include changes limited to other crates, repository-wide CI/tooling, or unpublished benchmark/test subcrates (such as `crates/<crate>/benchmarks` or `crates/<crate>/tests`).
- Reference public symbols and observable behavior rather than private helpers or raw multi-crate commit messages.

### Working with `release-plz`

Releases, version bumps, `<crate>-v<version>` git tags, crates.io publishing, and GitHub Releases are managed with [`release-plz`](https://release-plz.dev) (`.github/workflows/create-release-pr.yaml`, `.github/workflows/publish-release.yaml`, and `release-plz.toml`). Release PRs are triggered manually via the *Create release PR* workflow, and merging them triggers `publish-release.yaml` on push to `main` (npm publishing for `string-offsets` is handled separately by `.github/workflows/publish.yaml`).

- Do not remove the `## [Unreleased]` heading — `release-plz` inserts each new version section (including its auto-generated `### Other` commit list) directly below `## [Unreleased]`, so manual entries left under that heading end up in the new version section; check their placement and merge or deduplicate them with `### Other` in the release PR.
- Do not invent a version heading or release date ahead of a release; leave upcoming changes under `## [Unreleased]`.
- When reviewing or updating a `release-plz` release PR, verify that each crate's generated entries describe only changes to that crate (replacing vague, cross-crate, or benchmark-only commit messages with crate-specific notes) and that compare links (`https://github.com/github/rust-gems/compare/<crate>-v<prev>...<crate>-v<version>`, or using a commit SHA as the base when no previous tag exists) point to valid tags or commits.

### Adding New Crates

- **Publishable crates (`crates/<crate>/`):** Add an initial `crates/<crate>/CHANGELOG.md` with the standard Keep a Changelog header and `## [Unreleased]` section (shown below) so contributors have a place for unreleased entries before the first release and `release-plz release` can read it without warnings if the crate is published manually first.
- **Development-only crates (benchmarks or test helpers):** Set `publish = false` under `[package]` in `Cargo.toml`, add the crate path to `members` in the root `Cargo.toml`, and exclude it in `release-plz.toml` with a `[[package]]` entry (`name = "<crate-name>"`, `publish = false`, `release = false`); they do not need a `CHANGELOG.md`.

```markdown
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
```
