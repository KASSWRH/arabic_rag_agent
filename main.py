"""
FastAPI application - Main API endpoints
"""
import logging
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from config import settings
from agent import get_agent, AgentResponse
from retriever import get_retriever

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Arabic RAG Agent API",
    description="نظام استرجاع المعلومات الذكي العربي",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Pydantic Models ====================

class QueryRequest(BaseModel):
    """نموذج طلب استعلام"""
    query: str = Field(..., description="السؤال العربي", min_length=1)
    top_k: Optional[int] = Field(5, description="عدد النتائج المطلوبة", ge=1, le=20)


class DocumentResponse(BaseModel):
    """نموذج استجابة وثيقة"""
    id: str
    text: str
    score: float = Field(..., description="درجة التشابه", ge=0, le=1)
    metadata: dict


class QueryResponse(BaseModel):
    """نموذج استجابة الاستعلام"""
    decision: str = Field(..., description="قرار الـ Agent")
    answer: str = Field(..., description="الإجابة")
    sources: list[DocumentResponse] = Field(default_factory=list)
    reasoning: str = Field("", description="التفسير")


class IndexRequest(BaseModel):
    """نموذج طلب فهرسة الوثائق"""
    documents: list[str] = Field(..., description="قائمة الوثائق")
    metadata: Optional[list[dict]] = Field(None, description="البيانات الوصفية")


class HealthResponse(BaseModel):
    """نموذج استجابة الصحة"""
    status: str
    message: str


# ==================== Health Check ====================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """فحص صحة الخادم"""
    return HealthResponse(
        status="healthy",
        message="النظام يعمل بشكل صحيح"
    )


# ==================== Query Endpoint ====================

@app.post("/api/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    معالجة استعلام عربي والإجابة عليه
    
    يستخدم نظام RAG الذكي:
    1. تحليل السؤال
    2. البحث إذا لزم الأمر
    3. توليد الإجابة
    
    Args:
        request: طلب الاستعلام
        
    Returns:
        الإجابة مع المصادر والتفسير
    """
    try:
        logger.info(f"Query received: {request.query}")
        
        # الحصول على الـ Agent
        agent = get_agent()
        
        # معالجة الاستعلام
        response: AgentResponse = await agent.process_query(request.query)
        
        # تحويل النتائج
        return QueryResponse(
            decision=response.decision.value,
            answer=response.answer,
            sources=[
                DocumentResponse(
                    id=doc.id,
                    text=doc.text,
                    score=doc.score,
                    metadata=doc.metadata
                )
                for doc in (response.sources or [])
            ],
            reasoning=response.reasoning
        )
    
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"خطأ في معالجة الاستعلام: {str(e)}"
        )


# ==================== Index Endpoint ====================

@app.post("/api/index")
async def index_documents(request: IndexRequest):
    """
    فهرسة مجموعة من الوثائق
    
    Args:
        request: طلب الفهرسة يحتوي على الوثائق
        
    Returns:
        رسالة توضح عدد الوثائق المفهرسة
    """
    try:
        logger.info(f"Indexing {len(request.documents)} documents")
        
        retriever = get_retriever()
        count = retriever.index_documents(
            documents=request.documents,
            metadata_list=request.metadata
        )
        
        return {
            "status": "success",
            "indexed_count": count,
            "message": f"تم فهرسة {count} وثيقة بنجاح"
        }
    
    except Exception as e:
        logger.error(f"Error indexing documents: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"خطأ في فهرسة الوثائق: {str(e)}"
        )


# ==================== Search Endpoint ====================

@app.get("/api/search")
async def search_documents(query: str, top_k: int = 5):
    """
    البحث المباشر في قاعدة المعارف
    (بدون المعالجة الـ agentic)
    
    Args:
        query: استعلام البحث
        top_k: عدد النتائج المطلوبة
        
    Returns:
        قائمة الوثائق المسترجعة
    """
    try:
        logger.info(f"Search query: {query}")
        
        retriever = get_retriever()
        documents = retriever.search(query=query, top_k=top_k)
        
        return {
            "results": [
                {
                    "id": doc.id,
                    "text": doc.text,
                    "score": doc.score,
                    "metadata": doc.metadata
                }
                for doc in documents
            ],
            "count": len(documents)
        }
    
    except Exception as e:
        logger.error(f"Error searching documents: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"خطأ في البحث: {str(e)}"
        )


# ==================== Info Endpoint ====================

@app.get("/api/info")
async def get_info():
    """معلومات عن النظام"""
    return {
        "name": "Arabic RAG Agent",
        "version": "1.0.0",
        "description": "نظام استرجاع المعلومات الذكي العربي",
        "model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "features": [
            "RAG",
            "Agentic Reasoning",
            "Arabic NLP",
            "Tool Use",
            "Document Indexing"
        ]
    }


# ==================== Server ====================

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower()
    )
