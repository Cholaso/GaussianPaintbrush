# Repository Instructions

## Project

Surface-Aligned Gaussian Paintbrush — COMP 5115 Geometry Processing.

Read SPECIFICATION.md before beginning implementation work. It defines the project's mathematical methodology, architecture, requirements, constraints, and acceptance criteria.

## Environment

- Native Windows development environment.
- PowerShell terminal.
- Python 3.12.
- Dependencies managed using uv.
- pyproject.toml and uv.lock are authoritative dependency files.
- Use `uv add` to install dependencies.
- Use `uv run python` to execute Python.
- Use `uv run pytest` to execute tests.
- Do not create additional virtual environments.
- Do not introduce requirements.txt as a separate dependency source.

## Architecture

- Keep curvature fitting, adaptive scale constraints, and spatial stroke logic in NumPy-only modules.
- Reuse the prepared mesh caches and batched VTK Gaussian renderer.
- The desktop shell uses PySide6.QtWidgets and PyVistaQt.QtInteractor.
- Native projects embed the mesh and store versioned JSON mathematical data; never serialize GUI objects or use pickle.
- The current authorized scope is revised milestones A–F in SPECIFICATION.md. Full experimental evaluation remains subsequent work.

## Development Rules

- Prioritize mathematical correctness and simplicity.
- Preserve existing working functionality.
- Keep numerical geometry independent of visualization where practical.
- Test numerical functionality independently.
- Do not introduce dependencies without justification.
- Do not implement unrelated features.
- Do not fabricate test results.
- Explicitly report graphical functionality requiring manual verification.
- Update README.md to reflect actual implementation status.
- Do not automatically commit or push changes.
- Treat the user's current task as the active implementation milestone.
- Do not advance to subsequent milestones without instruction.
