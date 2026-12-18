"""Command-line entry point.

    python main.py                       interactive agent (default profile and model)
    python main.py --profile research    another profile (general, internet, research, coding, data_analysis,
                                         computer_vision, productivity, custom)
    python main.py -q "question"         one request
    python main.py --list-tools | --list-providers | --list-mcp | --list-profiles
    python main.py --test-tool web_search [--args '{"query": "..."}']
    python main.py --doctor              environment check
"""

import sys

from interfaces.cli import main

if __name__ == "__main__":
    sys.exit(main())
