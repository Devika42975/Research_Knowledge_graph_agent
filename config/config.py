import os
from pathlib import Path
from dotenv import load_dotenv

# Locate project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env", override=True)


class Settings:
    PROJECT_NAME = os.getenv(
        "PROJECT_NAME",
        "Research Knowledge Graph Agent"
    )

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )

    DEBUG = os.getenv("DEBUG", "False").lower() == "true"


settings = Settings()

if not settings.GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY missing. Check your .env file.")