"""Background warm-up at backend start (switch: WARMUP_ON_STARTUP, default on).

Every model in the app loads lazily on first use, so the first chat answer
after a restart measured 29 s instead of ~10 s (search models ~10 s, Ollama
model ~10 s), and the first Hindi translation waited for NLLB to load. This
loads them in a background thread right after start-up, using the same
loader functions the features use, so nothing about how they work changes —
only when the loading happens. Requests are served normally meanwhile; a step
that fails is logged and skipped (the feature then loads it on first use, as
before)."""
from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger("app.warmup")


def _step(name: str, fn) -> None:
    start = time.perf_counter()
    try:
        fn()
        logger.info("warmup_step name=%s elapsed_s=%.1f", name, time.perf_counter() - start)
    except Exception as error:  # warm-up must never break the app
        logger.warning("warmup_step_failed name=%s error=%s", name, error)


def _warm_search() -> None:
    from app.services import embedding_service, faiss_index_service, retrieval_service

    embedding_service.embed_texts(["warm up"])
    faiss_index_service.index_size()
    retrieval_service.get_cross_encoder().predict([("warm up", "warm up")])


def _warm_classifier() -> None:
    from app.services import classification_service

    classification_service.predict_categories_detailed("Warm up", "Warm up the classifier.")


def _warm_llm() -> None:
    from app.services.llm_service import generate_chat_completion

    generate_chat_completion([{"role": "user", "content": "Reply with the single word OK."}], temperature=0.0)


def _warm_translation() -> None:
    from app.services import translation_service

    tokenizer, _model = translation_service._get_translation_model()
    for code in translation_service._NLLB_LANGUAGE_CODES.values():
        translation_service._base_shortlist(tokenizer, code)


def run_warmup() -> None:
    start = time.perf_counter()
    _step("search_models", _warm_search)
    _step("ollama_model", _warm_llm)
    _step("classifier", _warm_classifier)
    _step("translation_model", _warm_translation)
    logger.info("warmup_done elapsed_s=%.1f", time.perf_counter() - start)


def start_warmup_thread() -> None:
    threading.Thread(target=run_warmup, name="startup-warmup", daemon=True).start()
