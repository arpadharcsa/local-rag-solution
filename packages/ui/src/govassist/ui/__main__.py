"""``govassist-ui`` / ``python -m govassist.ui``: ``streamlit run`` on the installed page.

Extra arguments go to Streamlit, e.g. ``govassist-ui --server.port 8501``. Run it from the
folder holding ``.streamlit/config.toml`` (the theme), as ``streamlit run`` reads it from
the working directory.
"""

import sys
from pathlib import Path

from streamlit.web import cli


def main() -> None:
    """Start ``streamlit run`` on the installed page; extra arguments go to Streamlit."""
    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), *sys.argv[1:]]
    sys.exit(cli.main())


if __name__ == "__main__":
    main()
