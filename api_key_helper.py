"""
Shared utility for loading the Gemini API key.

Tries 3 sources in order:
    1. Environment variable (GEMINI_API_KEY)
    2. .env file in the project root
    3. Interactive prompt (asks the user to paste their key)

This ensures the code works for:
    - The developer (who has .env locally)
    - Evaluators (who can paste their key when prompted)
    - CI/CD (via environment variable)
"""

import os
import sys
from pathlib import Path


def load_api_key() -> str:
    """
    Load GEMINI_API_KEY from environment, .env file, or interactive prompt.

    Returns:
        The API key string.

    Exits:
        If no key can be obtained.
    """
    # 1. Check environment variable first
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key and key != "your-api-key-here":
        return key

    # 2. Try loading from .env file (check multiple locations)
    try:
        from dotenv import load_dotenv

        # Look for .env in current dir, parent dir, and project root
        possible_paths = [
            Path.cwd() / ".env",
            Path.cwd().parent / ".env",
            Path(__file__).resolve().parent.parent / ".env",
        ]

        for env_path in possible_paths:
            if env_path.exists():
                load_dotenv(env_path)
                key = os.environ.get("GEMINI_API_KEY", "").strip()
                if key and key != "your-api-key-here":
                    return key
    except ImportError:
        pass  # python-dotenv not installed, skip

    # 3. Interactive prompt as final fallback
    print()
    print("  +---------------------------------------------------------+")
    print("  |  GEMINI API KEY REQUIRED                                 |")
    print("  |                                                         |")
    print("  |  Get a free key at: https://aistudio.google.com/apikey  |")
    print("  |  Or copy .env.example to .env and paste your key there  |")
    print("  +---------------------------------------------------------+")
    print()

    try:
        key = input("  Paste your Gemini API key here: ").strip()
        if key:
            # Save to environment for this session
            os.environ["GEMINI_API_KEY"] = key
            return key
    except (EOFError, KeyboardInterrupt):
        pass

    print("\n  No API key provided. Exiting.\n")
    sys.exit(1)
