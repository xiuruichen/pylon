"""Runtime settings. Data lives outside OneDrive (file locks) under NFLML_DATA_DIR."""
import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "nflml"


ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NFLML_")

    data_dir: Path = _default_data_dir()

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"


settings = Settings()

# Result files are written under these folders by many commands; a fresh data directory must not make them fail
# (this crashed the evaluation commands in a clean-clone run, because 'runs/' had only ever been created by earlier runs).
for _sub in ("runs", "predictions", "reports", "prospects"):
    (settings.data_dir / _sub).mkdir(parents=True, exist_ok=True)
