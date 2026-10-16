from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Full-Stack Starter API"
    api_prefix: str = "/api/v1"
    # 127.0.0.1 rather than localhost (here and for Ollama below): on the dev
    # machine localhost resolves to ::1 first, where WSL's relay owns port 5432
    # and Ollama has no listener — IPv6 connections there can hang instead of
    # failing fast, which froze requests needing a new DB connection.
    database_url: str = "postgresql+psycopg://app_user:app_password@127.0.0.1:5432/app_db"
    cors_origins: str = "http://localhost:5173"
    jwt_secret_key: str = "change-me-in-development-use-a-long-secret-key"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    paper_upload_dir: str = "uploads/papers"
    max_pdf_upload_size_mb: int = 25
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    faiss_index_path: str = "storage/faiss/index.faiss"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    # Context window sent on every Ollama call. Ollama's default (4096 here) made
    # it silently truncate long prompts to ~2k tokens; one fixed value also avoids
    # a model reload each time a call asks for a different size. 8192 is Llama 3's
    # maximum.
    ollama_num_ctx: int = 8192
    llm_request_timeout_seconds: int = 300
    arxiv_api_base_url: str = "https://export.arxiv.org/api/query"
    semantic_scholar_api_base_url: str = "https://api.semanticscholar.org/graph/v1"
    semantic_scholar_api_key: str | None = None
    external_api_timeout_seconds: float = 15.0
    external_api_max_retries: int = 2
    notification_check_interval_hours: int = 4
    notification_candidate_limit: int = 20
    # 0.50 goes with classifier v2 (its calibrated scores run higher): measured on
    # dev it keeps v1's alert rate with precision 0.81 / recall 0.61
    # (ml_models/v2/recommendation_recheck.json). With CLASSIFIER_VERSION=v1 use 0.35.
    notification_score_threshold: float = 0.50
    # Phase 27: which arXiv category classifier serves predictions — "v2"
    # (ml_models/category_classifier_v2.joblib: retrained on a temporal split,
    # calibrated, per-label thresholds, separate primary category; default since
    # the owner's switch rule was met on 2026-10-16) or "v1" (the original TF-IDF
    # model; set NOTIFICATION_SCORE_THRESHOLD=0.35 with it).
    classifier_version: str = "v2"
    # Phase 26: which retrieval index chat uses — "v1" (the original chunks and
    # FAISS index, default) or "v2" (structure-aware chunks in document_chunks_v2
    # with their own FAISS index per embedder; a paper without a ready v2 index
    # falls back to v1). The options below only apply to v2.
    retrieval_index_version: str = "v1"
    retrieval_v2_embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieval_v2_context_headers: bool = True
    retrieval_v2_sci_bm25: bool = False  # measured on dev: no gain (Phase 26 ablation A3)
    retrieval_v2_section_routing: bool = True
    retrieval_v2_caption_routing: bool = True
    retrieval_v2_index_dir: str = "storage/faiss_v2"
    # Phase 18: the current Ollama chat model's Hindi output had real quality
    # problems in testing (e.g. "state-of-the-art" rendered as the nonsensical
    # "राज्य-शीर्ष" instead of "अत्याधुनिक", plus "generator"/"generated"
    # mistranslated) — a dedicated translation model does this correctly, so
    # translation is intentionally NOT routed through `llm_service`.
    translation_model_name: str = "facebook/nllb-200-distilled-600M"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()