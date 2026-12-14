from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
TITAN_V2_DIMS = {256, 512, 1024}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(BACKEND_DIR.parent / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "openai"

    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-large"
    embedding_dim: int = 1536
    embedding_provider: str = ""
    local_embedding_model: str = "BAAI/bge-m3"
    local_embedding_max_seq: int = 1024
    local_embedding_batch: int = 16

    vllm_base_url: str = "https://vllm.danhnc.io.vn/v1"
    vllm_api_key: str = ""
    vllm_llm_model: str = "cyankiwi/gemma-4-31B-it-AWQ-4bit"

    aws_profile: str = ""
    aws_region: str = "ap-southeast-2"
    bedrock_llm_model: str = "au.anthropic.claude-haiku-4-5-20251001-v1:0"
    bedrock_embedding_model: str = "amazon.titan-embed-text-v2:0"
    bedrock_rerank_region: str = "ap-northeast-1"
    bedrock_rerank_model: str = "cohere.rerank-v3-5:0"
    bedrock_max_workers: int = 8
    llm_max_tokens: int = 2048
    llm_timeout_s: float = 60.0
    query_budget_s: float = 60.0
    llm_price_input_per_mtok: float = 0.0
    llm_price_output_per_mtok: float = 0.0
    condense_history_messages: int = 6

    eval_judge_model: str = ""
    eval_judge_model_bedrock: str = "au.anthropic.claude-sonnet-5"
    eval_judge_model_openai: str = "gpt-4o"
    eval_judge_model_vllm: str = ""

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    chunk_max_chars: int = 2000
    chunk_overlap_paragraphs: int = 1

    vector_top_k: int = 30
    keyword_top_k: int = 30
    rerank_candidates: int = 20
    final_top_k: int = 5
    require_verified_quote: bool = True
    hnsw_ef_search: int = 100
    hnsw_iterative_scan: str = "relaxed_order"
    reranker: str = "llm"
    cross_encoder_model: str = "BAAI/bge-reranker-v2-m3"

    upload_dir: Path = BACKEND_DIR / "storage" / "uploads"
    markdown_dir: Path = BACKEND_DIR / "storage" / "markdown"
    enable_ocr: bool = True

    cors_origins: str = "http://localhost:5173"

    app_env: str = "development"
    jwt_secret: str = ""
    jwt_expire_minutes: int = 15
    refresh_token_days: int = 14
    refresh_reuse_grace_seconds: int = 30
    cookie_secure: bool = False
    allow_registration: bool = True
    min_password_length: int = 8

    metadata_llm: bool = True

    docling_artifacts_path: str = ""
    docling_table_mode: str = "fast"
    docling_threads: int = 8
    formula_vlm: bool = True
    figure_descriptions: bool = True
    max_figure_descriptions: int = 40
    min_figure_pixels: int = 120
    vision_model: str = ""
    figure_dir: Path = BACKEND_DIR / "storage" / "figures"

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        self.llm_provider = self.llm_provider.strip().lower()
        self.reranker = self.reranker.strip().lower()
        self.app_env = self.app_env.strip().lower()
        if not self.is_development and len(self.jwt_secret) < 32:
            raise ValueError("JWT_SECRET (tối thiểu 32 ký tự) là bắt buộc khi APP_ENV khác 'development'")
        if self.llm_provider not in {"openai", "bedrock", "vllm"}:
            raise ValueError("LLM_PROVIDER phải là 'openai', 'bedrock' hoặc 'vllm'")
        self.embedding_provider = self.embedding_provider.strip().lower()
        if not self.embedding_provider:
            self.embedding_provider = "local" if self.llm_provider == "vllm" else self.llm_provider
        if self.embedding_provider not in {"openai", "bedrock", "local"}:
            raise ValueError("EMBEDDING_PROVIDER phải là 'openai', 'bedrock' hoặc 'local' (vLLM không có endpoint embeddings)")
        self.hnsw_iterative_scan = self.hnsw_iterative_scan.strip().lower()
        if self.hnsw_iterative_scan not in {"off", "relaxed_order", "strict_order"}:
            raise ValueError("HNSW_ITERATIVE_SCAN phải là off | relaxed_order | strict_order")
        if self.reranker not in {"llm", "bedrock", "cross_encoder", "none"}:
            raise ValueError("RERANKER phải là llm | bedrock | cross_encoder | none")
        if (
            self.embedding_provider == "bedrock"
            and self.bedrock_embedding_model.startswith("amazon.titan-embed-text-v2")
            and self.embedding_dim not in TITAN_V2_DIMS
        ):
            raise ValueError("Titan Text Embeddings V2 chỉ hỗ trợ EMBEDDING_DIM = 256, 512 hoặc 1024")
        return self

    @property
    def is_development(self) -> bool:
        return self.app_env in {"development", "dev", "local", "test"}

    @property
    def active_llm_model(self) -> str:
        if self.llm_provider == "vllm":
            return self.vllm_llm_model
        return self.bedrock_llm_model if self.llm_provider == "bedrock" else self.llm_model

    @property
    def judge_model(self) -> str:
        if self.eval_judge_model:
            return self.eval_judge_model
        if self.llm_provider == "vllm":
            return self.eval_judge_model_vllm or self.vllm_llm_model
        return self.eval_judge_model_bedrock if self.llm_provider == "bedrock" else self.eval_judge_model_openai

    @property
    def active_embedding_model(self) -> str:
        if self.embedding_provider == "local":
            return self.local_embedding_model
        return self.bedrock_embedding_model if self.embedding_provider == "bedrock" else self.embedding_model


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    s.markdown_dir.mkdir(parents=True, exist_ok=True)
    s.figure_dir.mkdir(parents=True, exist_ok=True)
    return s
