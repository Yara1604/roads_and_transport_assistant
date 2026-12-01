from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SOURCE_DIR = PROJECT_ROOT / "data" / "raw" / "pdf"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_langchain_db"
CHECKPOINT_DB_PATH = PROJECT_ROOT / "chat_checkpoints.sqlite"
MAX_CLARIFICATION_QUESTIONS = 3
DOCLING_MODELS_DIR = "C:/Users/yyaghi/Models/docling-models"
EMBEDDINGS_MODEL_DIR = "C:/Users/yyaghi/Models/all-mpnet-base-v2"