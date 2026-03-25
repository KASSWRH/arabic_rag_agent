"""
Retriever module - Search and retrieve relevant documents from Pinecone
"""
import logging
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import numpy as np

try:
    from pinecone import Pinecone
except ImportError:
    # Fallback for testing without Pinecone
    Pinecone = None

from config import settings
from embeddings import get_embedding_model

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """تمثيل وثيقة مسترجعة"""
    id: str
    text: str
    metadata: Dict[str, Any]
    score: float


class PineconeRetriever:
    """
    نظام البحث والاسترجاع باستخدام Pinecone
    يدعم:
    - البحث الدلالي (Semantic Search)
    - الفلترة حسب البيانات الوصفية
    - إعادة الترتيب حسب الملاءمة
    """
    
    def __init__(self):
        """تهيئة Pinecone client والاتصال بالـ index"""
        if Pinecone is None:
            logger.warning("Pinecone not installed. Using mock retriever.")
            self.pc = None
            self.index = None
            return
        
        try:
            self.pc = Pinecone(api_key=settings.pinecone_api_key)
            self.index = self.pc.Index(settings.pinecone_index_name)
            self.embedding_model = get_embedding_model()
            logger.info(f"Connected to Pinecone index: {settings.pinecone_index_name}")
        except Exception as e:
            logger.error(f"Failed to connect to Pinecone: {str(e)}")
            raise
    
    def index_documents(
        self,
        documents: List[str],
        metadata_list: Optional[List[Dict[str, Any]]] = None,
        batch_size: int = 100
    ) -> int:
        """
        فهرسة مجموعة من المستندات في Pinecone
        
        Args:
            documents: قائمة المستندات النصية
            metadata_list: البيانات الوصفية لكل وثيقة
            batch_size: حجم البatch للمعالجة
            
        Returns:
            عدد المستندات المفهرسة
        """
        if self.index is None:
            logger.warning("Pinecone index not available. Skipping indexing.")
            return 0
        
        if metadata_list is None:
            metadata_list = [{} for _ in documents]
        
        # تحويل المستندات إلى embeddings
        logger.info(f"Generating embeddings for {len(documents)} documents...")
        embeddings = self.embedding_model.embed_documents(documents)
        
        # فهرسة البيانات على دفعات
        indexed_count = 0
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i+batch_size]
            batch_embeddings = embeddings[i:i+batch_size]
            batch_metadata = metadata_list[i:i+batch_size]
            
            # إعداد البيانات للفهرسة
            vectors = []
            for j, (doc, embedding, meta) in enumerate(zip(batch_docs, batch_embeddings, batch_metadata)):
                doc_id = f"doc_{i+j}"
                vector = (
                    doc_id,
                    embedding.tolist(),
                    {
                        "text": doc,
                        "doc_id": doc_id,
                        **meta
                    }
                )
                vectors.append(vector)
            
            # إرسال للـ index
            try:
                self.index.upsert(vectors=vectors)
                indexed_count += len(vectors)
                logger.info(f"Indexed batch {i//batch_size + 1}: {len(vectors)} documents")
            except Exception as e:
                logger.error(f"Error indexing batch: {str(e)}")
                raise
        
        logger.info(f"Successfully indexed {indexed_count} documents")
        return indexed_count
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0
    ) -> List[Document]:
        """
        البحث عن المستندات الأكثر ملاءمة لاستعلام معين
        
        Args:
            query: السؤال/الاستعلام العربي
            top_k: عدد النتائج المطلوبة
            filter_dict: فلترة حسب البيانات الوصفية
            min_score: الحد الأدنى لدرجة التشابه
            
        Returns:
            قائمة من المستندات المسترجعة مع درجات الملاءمة
        """
        if self.index is None:
            logger.warning("Pinecone index not available. Returning empty results.")
            return []
        
        try:
            # تحويل الاستعلام إلى embedding
            query_embedding = self.embedding_model.embed_query(query)
            
            # البحث في Pinecone
            results = self.index.query(
                vector=query_embedding.tolist(),
                top_k=top_k,
                include_metadata=True,
                filter=filter_dict
            )
            
            # تحويل النتائج إلى Document objects
            documents = []
            for match in results.get("matches", []):
                if match["score"] >= min_score:
                    doc = Document(
                        id=match["id"],
                        text=match["metadata"].get("text", ""),
                        metadata={k: v for k, v in match["metadata"].items() if k != "text"},
                        score=match["score"]
                    )
                    documents.append(doc)
            
            logger.info(f"Retrieved {len(documents)} documents for query")
            return documents
            
        except Exception as e:
            logger.error(f"Error during search: {str(e)}")
            return []
    
    def rerank_documents(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None
    ) -> List[Document]:
        """
        إعادة ترتيب المستندات حسب الملاءمة (optional fine-tuning)
        
        Args:
            query: الاستعلام الأصلي
            documents: المستندات المسترجعة
            top_k: عدد النتائج النهائية المطلوبة
            
        Returns:
            المستندات المعاد ترتيبها
        """
        if not documents:
            return []
        
        # في نسخة متقدمة يمكن استخدام reranker model
        # للآن نستخدم الترتيب الحالي
        result = documents
        
        if top_k:
            result = result[:top_k]
        
        return result


class MockRetriever:
    """
    Retriever وهمي للاختبار بدون Pinecone
    يحافظ على وثائق في الذاكرة
    """
    
    def __init__(self):
        """تهيئة المستودع الوهمي"""
        self.documents = []
        self.embeddings = []
        self.embedding_model = get_embedding_model()
    
    def index_documents(
        self,
        documents: List[str],
        metadata_list: Optional[List[Dict[str, Any]]] = None
    ) -> int:
        """تخزين المستندات في الذاكرة"""
        self.documents = documents
        self.embeddings = self.embedding_model.embed_documents(documents)
        return len(documents)
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        **kwargs
    ) -> List[Document]:
        """البحث في المستندات المخزنة"""
        if not self.documents:
            return []
        
        # حساب التشابه
        query_embedding = self.embedding_model.embed_query(query)
        scores = [
            self.embedding_model.similarity(query_embedding, doc_emb)
            for doc_emb in self.embeddings
        ]
        
        # ترتيب حسب الدرجة
        sorted_idx = np.argsort(scores)[::-1][:top_k]
        
        # إنشاء Document objects
        results = [
            Document(
                id=f"doc_{idx}",
                text=self.documents[idx],
                metadata={},
                score=float(scores[idx])
            )
            for idx in sorted_idx
        ]
        
        return results


def get_retriever() -> PineconeRetriever:
    """الحصول على retriever (يدعم Pinecone والمحاكاة)"""
    try:
        return PineconeRetriever()
    except Exception as e:
        logger.warning(f"Pinecone not available, using mock retriever: {str(e)}")
        return MockRetriever()
