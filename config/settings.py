import os
from dataclasses import dataclass
from dotenv import load_dotenv


load_dotenv()


@dataclass
class Settings:
    API_KEY: str = os.getenv("API_KEY", "")
    ENDPOINT: str = os.getenv("ENDPOINT", "")
    DEPLOYMENT_NAME: str = os.getenv("DEPLOYMENT_NAME", "")
    API_VERSION: str = os.getenv("API_VERSION", "")


settings = Settings()