"""
Embeddings module - Convert Arabic text to vectors
"""
import asyncio
import logging
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from config import settings

logger = logging.getLogger(__name__)


class ArabicEmbeddingModel:
    """
    يتعامل مع تحويل النصوص العربية إلى متجهات (embeddings)
    يستخدم نموذج متعدد اللغات محسّن للعربية
    """
    
    def __init__(self, model_name: Optional[str] = None):
        """
        تهيئة نموذج الـ embeddings
        
        Args:
            model_name: اسم النموذج (default: intfloat/multilingual-e5-large-instruct)
        """
        self.model_name = model_name or settings.embedding_model
        logger.info(f"Loading embedding model: {self.model_name}")
        
        try:
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded successfully. Dimension: {self.embedding_dim}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {str(e)}")
            raise
    
    def embed_text(self, text: str, instruction: Optional[str] = None) -> np.ndarray:
        """
        تحويل نص واحد إلى متجه (embedding)
        
        Args:
            text: النص العربي
            instruction: تعليمات للنموذج (مثلاً: "Search document:")
            
        Returns:
            متجه من نوع numpy array
        """
        if instruction:
            text = f"{instruction}{text}"
        
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            logger.error(f"Error embedding text: {str(e)}")
            raise
    
    def embed_documents(self, documents: List[str]) -> np.ndarray:
        """
        تحويل قائمة من المستندات إلى متجهات
        
        Args:
            documents: قائمة من النصوص العربية
            
        Returns:
            مصفوفة numpy من الـ embeddings
        """
        try:
            # Add instruction for documents
            instructions = ["Represent this document for retrieval: "] * len(documents)
            embeddings = self.model.encode(
                [f"{inst}{doc}" for inst, doc in zip(instructions, documents)],
                convert_to_numpy=True,
                batch_size=32,  # معالجة 32 وثيقة في البatch
                show_progress_bar=True
            )
            return embeddings
        except Exception as e:
            logger.error(f"Error embedding documents: {str(e)}")
            raise
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        تحويل استعلام إلى متجه (embedding)
        يستخدم تعليمات خاصة للاستعلامات
        
        Args:
            query: السؤال/الاستعلام العربي
            
        Returns:
            متجه من نوع numpy array
        """
        instruction = "Represent this search query for retrieval: "
        return self.embed_text(query, instruction)
    
    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        حساب التشابه بين متجهين (cosine similarity)
        
        Args:
            embedding1: المتجه الأول
            embedding2: المتجه الثاني
            
        Returns:
            درجة التشابه بين 0 و 1
        """
        # تطبيع المتجهات (normalize)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        # حساب cosine similarity
        sim = np.dot(embedding1, embedding2) / (norm1 * norm2)
        return float(sim)


# Global instance (lazy loading)
_embedding_model: Optional[ArabicEmbeddingModel] = None


def get_embedding_model() -> ArabicEmbeddingModel:
    """
    الحصول على نموذج الـ embeddings (Singleton pattern)
    يضمن تحميل النموذج مرة واحدة فقط
    """
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = ArabicEmbeddingModel()
    return _embedding_model


async def embed_text_async(text: str) -> np.ndarray:
    """
    تحويل نص إلى embedding بشكل غير متزامن
    
    Args:
        text: النص العربي
        
    Returns:
        embedding vector
    """
    loop = asyncio.get_event_loop()
    model = get_embedding_model()
    return await loop.run_in_executor(None, model.embed_query, text)
