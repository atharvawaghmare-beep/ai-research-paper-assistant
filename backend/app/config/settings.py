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
    # Recommendation score an alert needs. 0.50 suits the classifier's calibrated
    # scores: measured on dev it keeps the earlier alert rate with precision 0.81 /
    # recall 0.61 (ml_models/v2/recommendation_recheck.json).
    notification_score_threshold: float = 0.50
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

    # --- Speed switches (2026-11-26) ------------------------------------------
    # Each one turns on a faster path; set it to false in backend/.env and
    # restart the backend to get the earlier behaviour back exactly.
    # Format review: after the chosen template finishes, the other templates are
    # checked too (so switching templates is instant), and a requested Hindi
    # translation starts right away instead of on the next poll.
    fast_format_review: bool = True
    # Chat answers, concept explanations and format-review findings are
    # translated sentence by sentence in one batch with the vocabulary shortlist
    # (translation_service.translate_short_texts) instead of translate_text().
    fast_short_translation: bool = True
    # Chat: the search for the user's own wording runs while the model is still
    # reading the question (same results, found earlier).
    fast_chat_retrieval: bool = True
    # Load the search models, the classifier, the translation model and the
    # Ollama model in the background when the backend starts, so the first
    # question doesn't wait for them.
    warmup_on_startup: bool = True
    # How long Ollama keeps the model in GPU memory after a call ("5m" is
    # Ollama's own default; empty = don't send it). Reloading costs ~10 s.
    ollama_keep_alive: str = "30m"
    # Hindi: fix research terms the translation model gets wrong ("Methodology"
    # -> "प्रणाली" = "system", "Figure 3" -> "आंकड़ा 3" = "statistic", "paper" ->
    # "अखबार" = "newspaper", ...) — see translation_service._TERM_FIXES. Cached
    # translations made with the other setting are re-translated once.
    hindi_term_fixes: bool = True
    # Format review: find the paper's sections with paper_structure_service (the
    # summary's detector) instead of the older outline detector, which missed
    # numbered chapters in Word/IEEE-style reports ("II. LITERATURE WORK" ...)
    # and listed body sentences as sections. Slide decks keep the old detector.
    format_review_better_sections: bool = True
    # Chat: POST /papers/{id}/chat/stream sends live steps and the answer word
    # by word. false = that endpoint answers 404 and the page falls back to the
    # normal POST /papers/{id}/chat (which is unchanged either way).
    chat_streaming: bool = True
    # Chat with several papers (Compare page, multi-paper sessions): search each
    # paper separately, give the model each paper's datasets and limitations too,
    # and ask for one paragraph per paper + "Key differences", every claim
    # attributed. false = the earlier combined search and instruction.
    chat_balanced_comparison: bool = True
    # Chat search experiment (2026-11-26), OFF by default: rank the candidate
    # passages against the user's own question (best sentence window + whole
    # passage) instead of the model's rewritten query. Dev: MRR 0.610 -> 0.740
    # [paired +0.129, CI +0.061..+0.198]; but on the frozen test split (measured
    # once) MRR 0.718 -> 0.724 [+0.006, CI -0.043..+0.057] and section acc@1
    # 0.787 -> 0.707 [-0.080, CI -0.160..-0.013] — it did not carry over, so it is
    # not the default (eval/results/2026-11-26_chat_search_*.json).
    chat_search_question_scoring: bool = False

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()