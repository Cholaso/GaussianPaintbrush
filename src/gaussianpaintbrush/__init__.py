def main() -> int:
    """Launch the desktop application, importing visualization only when needed."""
    from .launcher import main as run

    return run()
