from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_ignore_empty=True
    )

    openai_api_key: SecretStr | None = None
    transcription_enabled: bool = True
    audio_review_enabled: bool = True
    frontend_origin: str | None = None
    review_access_code: SecretStr | None = None

    @property
    def configured(self) -> bool:
        return bool(self.openai_api_key)
