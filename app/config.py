"""Settings, read from environment variables or a local .env file."""
import os

from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "data/index")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "8"))
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")
NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-xsmall")
NLI_THRESHOLD = float(os.getenv("NLI_THRESHOLD", "0.5"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_PAGES = int(os.getenv("MAX_PAGES", "400"))
MAX_QUESTION_LENGTH = int(os.getenv("MAX_QUESTION_LENGTH", "500"))
REQUESTS_PER_MINUTE = int(os.getenv("REQUESTS_PER_MINUTE", "20"))
LOG_PATH = os.getenv("LOG_PATH", "data/answers.jsonl")
QUESTIONS_PER_DAY = int(os.getenv("QUESTIONS_PER_DAY", "0"))  # all visitors together, 0 for no limit
DEMO = os.getenv("DEMO", "").lower() == "true"  # a public copy where the plans cannot be changed
VISITOR_MINUTES = int(os.getenv("VISITOR_MINUTES", "30"))  # a visitor's PDF is deleted after this long without use
MAX_VISITORS = int(os.getenv("MAX_VISITORS", "10"))  # visitors with their own PDF at the same time
