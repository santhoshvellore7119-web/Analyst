# Contributing to PitchIQ

We welcome contributions from cricket enthusiasts, data scientists, and developers.

## Quick Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/santhoshvellore7119-web/Analyst.git
   cd Analyst
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```
3. Install package in editable mode with development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
4. Build canonical analytics dataset:
   ```bash
   pitchiq build-data
   ```
5. Run the test suite:
   ```bash
   pitchiq test
   ```

## Development Guidelines

- **Code Style**: Follow PEP 8 guidelines. Run linting with `ruff check .` before submitting.
- **Tests**: Add unit or integration tests in `tests/` for any new feature or adapter.
- **Branch Naming**: Use descriptive prefixes such as `feat/`, `fix/`, or `docs/`.
- **Pull Requests**: Provide a clear explanation of changes and ensure all CI checks pass.
