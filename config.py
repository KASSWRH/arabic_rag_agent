"""
Configuration module for Arabic RAG Agent system
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional
import logging


class Settings(BaseSettings):
    """Application settings from environment variables"""
    
    # API Keys
    anthropic_api_key: str
    pinecone_api_key: str
    
    # Pinecone Configuration
    pinecone_environment: str = "us-west1-gcp"
    pinecone_index_name: str = "arabic-rag-index"
    
    # Embedding Configuration
    embedding_model: str = "intfloat/multilingual-e5-large-instruct"
    embedding_dimension: int = 1024
    
    # LLM Configuration
    # Any current Claude model ID works here (override with LLM_MODEL).
    # Current models think adaptively and reject sampling parameters such as
    # temperature, so the agent no longer sends one.
    llm_model: str = "claude-opus-5-5"
    llm_max_tokens: int = 16000
    # If the model declines a request, let the API retry it on a fallback model.
    llm_refusal_fallback: bool = True
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    
    # Logging
    log_level: str = "INFO"
    
    # RAG Configuration
    top_k_retrieval: int = 5  # عدد الوثائق المسترجعة
    relevance_threshold: float = 0.7  # حد أدنى للملاءمة
    
    # extra="ignore" keeps older .env files (e.g. with LLM_TEMPERATURE) working
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")


# Initialize settings
settings = Settings()


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


class RAGConfig:
    """RAG System Configuration"""
    
    # System prompt for the agent
    SYSTEM_PROMPT = """أنت مساعد ذكي متخصص في تحليل المستندات والإجابة على الأسئلة.

لديك القدرة على:
1. البحث في قاعدة المعارف عند الحاجة
2. الإجابة المباشرة على الأسئلة إذا كنت متأكداً
3. الاستشهاد بالمصادر بوضوح

عندما تبحث، اجعل عملية البحث ذكية:
- ابحث فقط عندما تحتاج معلومات خارجية
- استخدم الأسئلة المحسّنة للبحث الأفضل
- استشهد بالمصادر المستخدمة"""
    
    # Tool definitions
    TOOLS = [
        {
            "name": "search_knowledge_base",
            "description": "البحث في قاعدة المعارف عن معلومات ذات صلة",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "سؤال البحث المحسّن"
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "عدد النتائج المطلوبة",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    ]
    
    # Routing thresholds
    ROUTING_CONFIG = {
        "use_retrieval_threshold": 0.5,  # احتمالية استخدام الـ retrieval
        "answer_confidence_threshold": 0.8,  # ثقة في الإجابة المباشرة
    }
