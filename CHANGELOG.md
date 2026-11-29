# Changelog

All notable changes to PitchIQ are documented in this file.

## [0.1.0] - 2026-11-29

### Added
- Standard Python package architecture with `pyproject.toml` and `pitchiq` CLI (`pitchiq run`, `pitchiq build-data`, `pitchiq train`, `pitchiq score`, `pitchiq test`).
- Native LightGBM text model (`ball_outcome_model.txt`) with reproducible training metadata (`model_meta.json`).
- Parameterized read-only DuckDB SQL query execution in `nl_query.py`.
- Pluggable `FeedAdapter` architecture:
  - `ReplayAdapter` for historical match replay with speed scaling.
  - `ManualScorerAdapter` for live ball-by-ball user scoring without external APIs.
  - `HttpPollAdapter` template for custom REST score feeds.
- 3D ball trajectory simulator with aerodynamic swing, spin deviation, and LBW protocol.
- Field setting analyzer with ICC 30-yard circle rule validation and gap detection.
- Empirical Bayes matchup shrinkage across 25,000+ head-to-head pairs.
- GitHub Actions CI workflow for automated testing and linting across Python 3.10–3.12.
