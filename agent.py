"""
Agent module - Agentic Reasoning layer with tool use and routing
"""
import logging
import json
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from enum import Enum

import anthropic

from config import settings, RAGConfig
from retriever import get_retriever, Document

logger = logging.getLogger(__name__)


class AgentDecision(str, Enum):
    """قرارات الـ Agent الممكنة"""
    SEARCH_KNOWLEDGE_BASE = "search_knowledge_base"
    DIRECT_ANSWER = "direct_answer"
    NEED_CLARIFICATION = "need_clarification"


@dataclass
class AgentResponse:
    """استجابة الـ Agent المنسقة"""
    decision: AgentDecision
    answer: str
    sources: List[Document] = None
    reasoning: str = ""
    tool_calls: List[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """تحويل الاستجابة إلى قاموس"""
        return {
            "decision": self.decision.value,
            "answer": self.answer,
            "reasoning": self.reasoning,
            "sources": [
                {
                    "id": source.id,
                    "text": source.text,
                    "score": source.score,
                    "metadata": source.metadata
                }
                for source in (self.sources or [])
            ],
            "tool_calls": self.tool_calls or []
        }


class ArabicRAGAgent:
    """
    Agent ذكي يتخذ قرارات حول البحث والإجابة
    
    الخطوات:
    1. تحليل السؤال
    2. قرار: البحث أم الإجابة المباشرة
    3. تنفيذ الأدوات إن احتيج
    4. توليد الإجابة النهائية
    """
    
    def __init__(self):
        """تهيئة Agent مع Anthropic client و retriever"""
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.retriever = get_retriever()
        self.model = settings.llm_model
        logger.info(f"Initialized ArabicRAGAgent with model: {self.model}")

    def _create_message(self, **kwargs: Any) -> Any:
        """
        استدعاء Claude Messages API

        إذا كان LLM_REFUSAL_FALLBACK مفعلاً، تعيد الـ API تشغيل الطلب على نموذج بديل
        عندما يرفض النموذج الأساسي الطلب.
        """
        if settings.llm_refusal_fallback:
            return self.client.beta.messages.create(
                model=self.model,
                max_tokens=settings.llm_max_tokens,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                **kwargs
            )
        return self.client.messages.create(
            model=self.model,
            max_tokens=settings.llm_max_tokens,
            **kwargs
        )
    
    async def process_query(self, query: str) -> AgentResponse:
        """
        معالجة استعلام عبر الـ agentic loop
        
        Args:
            query: السؤال العربي
            
        Returns:
            AgentResponse يحتوي على القرار والإجابة والمصادر
        """
        logger.info(f"Processing query: {query}")
        
        # الخطوة 1: الاتصال بـ Claude مع tools
        messages = [
            {
                "role": "user",
                "content": query
            }
        ]
        
        # إضافة أدوات متاحة
        tools = [
            {
                "name": "search_knowledge_base",
                "description": RAGConfig.TOOLS[0]["description"],
                "input_schema": RAGConfig.TOOLS[0]["input_schema"]
            }
        ]
        
        try:
            # استدعاء Claude مع القدرة على استخدام الأدوات
            response = self._create_message(
                system=RAGConfig.SYSTEM_PROMPT,
                tools=tools,
                messages=messages
            )
            
            # معالجة الاستجابة
            return await self._process_agent_response(
                response=response,
                original_query=query,
                messages=messages
            )
            
        except Exception as e:
            logger.error(f"Error in agent processing: {str(e)}")
            return AgentResponse(
                decision=AgentDecision.DIRECT_ANSWER,
                answer=f"حدث خطأ في معالجة السؤال: {str(e)}",
                reasoning="خطأ في الاتصال بـ LLM"
            )
    
    async def _process_agent_response(
        self,
        response: Any,
        original_query: str,
        messages: List[Dict[str, Any]]
    ) -> AgentResponse:
        """
        معالجة استجابة Claude والتعامل مع tool calls
        
        Args:
            response: الاستجابة من Claude
            original_query: السؤال الأصلي
            messages: سجل الرسائل
            
        Returns:
            AgentResponse منسقة
        """
        # النموذج رفض الطلب (حتى بعد النموذج البديل إن وُجد)
        if getattr(response, "stop_reason", None) == "refusal":
            return self._refusal_response()

        # فحص محتوى الاستجابة
        tool_calls_made = []
        sources = []
        
        for block in response.content:
            if hasattr(block, "type"):
                if block.type == "tool_use":
                    # استخراج tool call
                    tool_calls_made.append({
                        "name": block.name,
                        "input": block.input,
                        "id": block.id
                    })
                    
                    # تنفيذ الأداة
                    if block.name == "search_knowledge_base":
                        sources = await self._execute_search(
                            query=block.input.get("query", original_query),
                            num_results=block.input.get("num_results", 5)
                        )
                        logger.info(f"Retrieved {len(sources)} documents")
        
        # إذا كانت هناك tool calls، نحتاج تفاعل إضافي
        if tool_calls_made and sources:
            # إرسال النتائج مرة أخرى لـ Claude للإجابة النهائية
            return await self._generate_final_answer(
                original_query=original_query,
                sources=sources,
                tool_calls=tool_calls_made
            )
        
        # استخراج النص من الاستجابة
        answer_text = ""
        for block in response.content:
            if hasattr(block, "text"):
                answer_text += block.text
        
        return AgentResponse(
            decision=AgentDecision.DIRECT_ANSWER if not tool_calls_made else AgentDecision.SEARCH_KNOWLEDGE_BASE,
            answer=answer_text,
            sources=sources,
            tool_calls=tool_calls_made,
            reasoning="تم الإجابة بناءً على المعرفة الأساسية"
        )
    
    @staticmethod
    def _refusal_response(
        sources: Optional[List[Document]] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None
    ) -> AgentResponse:
        """استجابة موحدة عندما يرفض النموذج الإجابة"""
        return AgentResponse(
            decision=AgentDecision.SEARCH_KNOWLEDGE_BASE if tool_calls else AgentDecision.DIRECT_ANSWER,
            answer="عذراً، لا أستطيع الإجابة على هذا السؤال.",
            sources=sources or [],
            tool_calls=tool_calls or [],
            reasoning="رفض النموذج الطلب (stop_reason=refusal)"
        )

    async def _execute_search(self, query: str, num_results: int = 5) -> List[Document]:
        """
        تنفيذ عملية البحث
        
        Args:
            query: استعلام البحث
            num_results: عدد النتائج المطلوبة
            
        Returns:
            قائمة المستندات المسترجعة
        """
        logger.info(f"Executing search for: {query}")
        
        documents = self.retriever.search(
            query=query,
            top_k=num_results,
            min_score=settings.relevance_threshold
        )
        
        return documents
    
    async def _generate_final_answer(
        self,
        original_query: str,
        sources: List[Document],
        tool_calls: List[Dict[str, Any]]
    ) -> AgentResponse:
        """
        توليد الإجابة النهائية بناءً على المصادر المسترجعة
        
        Args:
            original_query: السؤال الأصلي
            sources: المستندات المسترجعة
            tool_calls: الأدوات التي تم استخدامها
            
        Returns:
            AgentResponse مع الإجابة النهائية
        """
        # صياغة السياق من المصادر
        context = "\n\n".join([
            f"**مصدر {i+1}** (درجة التشابه: {doc.score:.2%}):\n{doc.text}"
            for i, doc in enumerate(sources)
        ])
        
        # إنشء prompt للإجابة النهائية
        final_prompt = f"""بناءً على المستندات التالية، أجب على السؤال بدقة واستشهد بالمصادر:

السؤال: {original_query}

المستندات:
{context}

يرجى:
1. الإجابة بوضوح على السؤال
2. الاستشهاد بالمصادر (مثلاً "وفقاً للمصدر 1...")
3. إذا كانت المستندات غير كافية، قل ذلك صراحة"""
        
        try:
            response = self._create_message(
                messages=[
                    {"role": "user", "content": final_prompt}
                ]
            )

            if getattr(response, "stop_reason", None) == "refusal":
                return self._refusal_response(sources=sources, tool_calls=tool_calls)
            
            answer_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    answer_text += block.text
            
            return AgentResponse(
                decision=AgentDecision.SEARCH_KNOWLEDGE_BASE,
                answer=answer_text,
                sources=sources,
                tool_calls=tool_calls,
                reasoning="تم البحث في قاعدة المعارف والإجابة بناءً على المصادر"
            )
        
        except Exception as e:
            logger.error(f"Error generating final answer: {str(e)}")
            return AgentResponse(
                decision=AgentDecision.SEARCH_KNOWLEDGE_BASE,
                answer=f"عذراً، حدث خطأ في توليد الإجابة: {str(e)}",
                sources=sources,
                tool_calls=tool_calls
            )


# Global agent instance
_agent: Optional[ArabicRAGAgent] = None


def get_agent() -> ArabicRAGAgent:
    """الحصول على instance وحيد من الـ Agent"""
    global _agent
    if _agent is None:
        _agent = ArabicRAGAgent()
    return _agent
