# single source file for all the configuration 
# without centralized settings, developers use os.getenv() is scattered across many files
# for example, if the environment variable name changes

# pydantic settings
# all environment variables are defined in one place - settings.py
# if my OPENAI_API_KEY is missing from .env, I will get an error immediately when the app starts
# NOT after 1st LLM call is invoked - fail first technique
import os
from pydantic_settings import BaseSettings, SettingsConfigDict
# BaseSettings: it knows how to read values from environment variables and .env file
# pydantic BaseModel reads from the Python dict()
# BaseSettinsg is going to read from environment
# SettingsConfigDict: how we configure the base settings behavior

from pydantic import Field
# Field: adds metadata to each setting

class Settings(BaseSettings):
    """
    all configs defined at one place only
    case insensitive: openai_api_key = OPENAI_API_KEY
    """
    model_config = SettingsConfigDict(
        env_file = ".env",
        env_file_encoding = "utf-8",
        case_sensitive = False,
        extra = "ignore",
    )

    groq_heavy_model: str = Field(
        default="openai/gpt-oss-120b",
        description="heavy reasoning model"
    )

    groq_medium_model: str = Field(
        default="qwen/qwen3.8-27b",
        description="medium reasoning model"
    )

    groq_fast_model: str = Field(
        default="openai/gpt-oss-20b",
        description="quick model"
    )

    ollama_local_fallback_model: str = Field(
        default="qwen3:4b",
        description="local qwen fallback model when all Groq daily limits are hit"
    )

    groq_api_key : str = Field(
        ...,
        description="Groq API Key for Agent Reasoning"
    )

    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Local Sentence Transformers embedding model"
    )

    langsmith_api_key : str | None = Field(
        default = None,
        description = "Langsmith API Key for Agent Tracing"
    )

    langsmith_project : str | None = Field(
        default = None,
        description = "Langsmith project name"
    )

    langsmith_tracing : bool = Field(
        default = True,
        description = "Enable Langsmith for all the agent runs"
    )

    gcp_project_id : str = Field(
        ...,
        description = "GCP Project ID"
    )

    gcp_region : str = Field(
        default = "us-central1",
        description = "GCP region for all the cloud resources"
    )

    gcs_bucket_name : str = Field(
        ...,
        description = "Google Cloud Storage bucket name"
    )

    db_host : str = Field(
        ...,
        description = "Cloud SQL Host IP (local) or Socket Path (Cloud Run)"
    )

    db_port : int = Field(
        default = 5433, # updated to match .env
        description = "PostgreSQL port"
    )

    db_name : str = Field(
        default = "clinical_trial_db",
        description = "PostgreSQL database name"
    )

    db_user : str = Field(
        ...,
        description = "PostgreSQL database user"
    )

    db_password : str = Field(
        ...,
        description = "PostgreSQL database password"
    )

    clinical_trials_base_url : str = Field(
        default = "https://clinicaltrials.gov/api/v2",
        description = "ClinicalTrials.gov API V2 Base URL"
    )

    clinical_trials_page_size : int = Field(
        default = 100, # how many studies requested per API call - setting to 100 for rate limits
        description = "Number of studies to fetch per API page"
    )

    pubmed_base_url : str = Field(
        default = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
        description = "PubMed eutils API Base URL"
    )

    api_host : str = Field(
        default = "0.0.0.0",
        description = "FastAPI host address"
    )

    api_port : int = Field(
        default = 8000,
        description = "FastAPI port"
    )

    api_env : str = Field(
        default = "development", # can be 'development' or 'production'
        description = "Environment name: development or production"
    )

    storage_mode : str = Field(
        default = "local", # 'gcs' or 'local' (MinIO)
        description = "Storage backend to use"
    )

    minio_endpoint : str = Field(
        default = "localhost:9000",
        description = "MinIO API endpoint"
    )

    minio_access_key : str = Field(
        default = "minioadmin",
        description = "MinIO access key"
    )

    minio_secret_key : str = Field(
        default = "minioadmin",
        description = "MinIO secret key"
    )

    @property
    def database_url(self) -> str :
        """
        build the full async postgreSQL connection string from parts
        we use asyncpg as the async postgreSQL driver
        asyncpg is used to handle concurrency
        asyncpg requires the connection string to start with:
        postgresql+asyncpg://

        returns :
        str : full connection url ready for asyncpg.create_pool()
        example : postgresql+asyncpg://mosaic_user:password@35.232.74.203:5432/mosaic
        """
        return (
            f"postgresql+asyncpg://"
            f"{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}"
            f"/{self.db_name}"
        )
    
    @property
    def is_production(self) -> bool :
        """
        returns True if the app is running in production
        """
        return self.api_env.lower() == "production"

# singleton instance
settings = Settings()

# from config.settings import settings
if settings.langsmith_api_key and settings.langsmith_tracing:
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    if settings.langsmith_project:
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
