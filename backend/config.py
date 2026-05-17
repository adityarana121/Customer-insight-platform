from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    groq_api_key: str = ""
    database_url: str = "sqlite:///./tickets.db"
    chroma_persist_dir: str = "./chroma_db"
    embedding_model: str = "all-MiniLM-L6-v2"
    groq_model: str = "llama-3.1-8b-instant"

    class Config:
        env_file = ".env"

settings = Settings()