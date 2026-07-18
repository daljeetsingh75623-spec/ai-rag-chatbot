import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    nvidia_api_key: str = os.getenv("NVIDIA_API_KEY", "")

    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dimension: int = 384

    llm_model_name: str = os.getenv("LLM_MODEL_NAME", "meta/llama-3.1-8b-instruct")

    faiss_index_path: str = os.getenv("FAISS_INDEX_PATH", "indexes/faiss_index")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    top_k: int = int(os.getenv("TOP_K", "5"))

    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))

    data_dir: Path = Path("data")
    index_dir: Path = Path("indexes")

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()

settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.index_dir.mkdir(parents=True, exist_ok=True)
