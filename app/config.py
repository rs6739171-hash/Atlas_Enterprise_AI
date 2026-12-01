from functools import lru_cache
from pydantic_settings import BaseSettings,SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    # Gemini
    GEMINI_API_KEY: str
    EMBED_DIM: int
    GEMINI_MODEL : str = 'gemini-3.5-flash-lite'
    GEMINI_EMBEDDING_MODEL : str = 'gemini-embedding-2'
    max_upload_bytes:int = 10485760
    

    # Pinecone
    PINECONE_API_KEY: str
    PINECONE_INDEX_HOST: str
    PINECONE_CLOUD: str
    PINECONE_REGION: str
    PINECONE_READY_TIMEOUT: int
    PINECONE_INDEX_NAME :str = 'atlas-enterprise-ai'
    hitl_enables:bool=True

    # Postgres
    POSTGRES_DATABASE_URL: str
    POSTGRES_HOST: str
    POSTGRES_PORT: int
    database: str
    user: str
    memory_turns:int = 6
    min_relevance:float = 0.25

    # Rius
    RIUS_API_KEY: str
    RIUS_SERVICE_NAME: str
    RIUS_DISABLED: bool
    RIUS_CAPTURE_CONTENT: bool

@lru_cache
def settings()->Settings:
    return Settings()