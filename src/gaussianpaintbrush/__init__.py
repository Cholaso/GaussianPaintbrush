def main() -> None:
    """Launch the desktop application, importing visualization only when needed."""
    from .app import main as run

    run()
