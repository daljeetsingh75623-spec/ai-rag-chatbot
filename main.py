from fastapi import FastAPI

from config import settings
from src.api.routes import router

app = FastAPI(title="RAG Document QA System", version="1.0.0")
app.include_router(router)
