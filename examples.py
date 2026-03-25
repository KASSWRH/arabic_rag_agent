"""
Example Usage - أمثلة عملية على استخدام نظام RAG الذكي
"""

import asyncio
import json
from typing import List

# ============================================
# EXAMPLE 1: Setup والتهيئة الأساسية
# ============================================

async def example_1_basic_setup():
    """
    المثال 1: التهيئة الأساسية والبدء السريع
    """
    print("=" * 60)
    print("مثال 1: التهيئة الأساسية")
    print("=" * 60)
    
    # الخطوة 1: استيراد المكونات
    from embeddings import get_embedding_model
    from retriever import get_retriever
    from agent import get_agent
    
    # الخطوة 2: تحميل النموذج (يحدث مرة واحدة)
    print("\n📦 تحميل نموذج الـ embeddings...")
    embedding_model = get_embedding_model()
    print(f"✅ تم التحميل بنجاح! البُعد: {embedding_model.embedding_dim}")
    
    # الخطوة 3: تهيئة retriever
    print("\n🔧 تهيئة نظام البحث...")
    retriever = get_retriever()
    print("✅ نظام البحث جاهز!")
    
    # الخطوة 4: تهيئة Agent
    print("\n🤖 تهيئة الـ Agent...")
    agent = get_agent()
    print("✅ الـ Agent جاهز للعمل!")


# ============================================
# EXAMPLE 2: فهرسة الوثائق
# ============================================

async def example_2_indexing():
    """
    المثال 2: فهرسة مجموعة من الوثائق السعودية
    """
    print("\n" + "=" * 60)
    print("مثال 2: فهرسة الوثائق")
    print("=" * 60)
    
    from retriever import get_retriever
    
    # وثائق عن المملكة العربية السعودية
    documents = [
        "الرياض هي عاصمة المملكة العربية السعودية وتقع في وسط شبه الجزيرة العربية",
        "تأسست المملكة العربية السعودية عام 1932 على يد الملك عبدالعزيز بن عبدالرحمن آل سعود",
        "يبلغ عدد سكان المملكة حوالي 35 مليون نسمة وفقاً لآخر إحصائيات",
        "الاقتصاد السعودي يعتمد بشكل أساسي على النفط والغاز الطبيعي",
        "تستضيف المملكة الحرمين الشريفين وهما أقدس مكان للمسلمين حول العالم",
        "تحتوي السعودية على أكثر من 25% من احتياطيات النفط العالمية",
        "جدة هي أكبر مدينة ساحلية في المملكة وتطل على البحر الأحمر",
    ]
    
    # البيانات الوصفية لكل وثيقة
    metadata = [
        {"source": "wikipedia", "category": "geography", "lang": "ar"},
        {"source": "wikipedia", "category": "history", "lang": "ar"},
        {"source": "census", "category": "demographics", "lang": "ar"},
        {"source": "ministry_economy", "category": "economy", "lang": "ar"},
        {"source": "islamic_org", "category": "religion", "lang": "ar"},
        {"source": "ministry_oil", "category": "resources", "lang": "ar"},
        {"source": "wikipedia", "category": "geography", "lang": "ar"},
    ]
    
    retriever = get_retriever()
    
    print(f"\n📚 يتم فهرسة {len(documents)} وثيقة...")
    count = retriever.index_documents(documents, metadata)
    print(f"✅ تم فهرسة {count} وثيقة بنجاح!")
    print("\n✨ الوثائق جاهزة للبحث!")


# ============================================
# EXAMPLE 3: البحث البسيط (بدون Agent)
# ============================================

async def example_3_simple_search():
    """
    المثال 3: البحث المباشر في قاعدة المعارف
    """
    print("\n" + "=" * 60)
    print("مثال 3: البحث البسيط المباشر")
    print("=" * 60)
    
    from retriever import get_retriever
    
    retriever = get_retriever()
    
    queries = [
        "ما هي عاصمة السعودية؟",
        "معلومات عن اقتصاد المملكة",
        "الحرمين الشريفين",
    ]
    
    for query in queries:
        print(f"\n🔍 البحث عن: '{query}'")
        results = retriever.search(query, top_k=3)
        
        print(f"📊 تم العثور على {len(results)} نتائج:")
        for i, doc in enumerate(results, 1):
            print(f"\n  النتيجة {i}:")
            print(f"    النص: {doc.text[:100]}...")
            print(f"    درجة التشابه: {doc.score:.1%}")
            print(f"    المصدر: {doc.metadata.get('source', 'غير معروف')}")


# ============================================
# EXAMPLE 4: استخدام Agent الذكي
# ============================================

async def example_4_agent_query():
    """
    المثال 4: الاستعلام عبر Agent الذكي
    يقرر Agent متى يبحث ومتى يجيب مباشرة
    """
    print("\n" + "=" * 60)
    print("مثال 4: الاستعلام عبر Agent الذكي")
    print("=" * 60)
    
    from agent import get_agent
    
    agent = get_agent()
    
    queries = [
        "ما هي عاصمة السعودية؟",
        "أين يقع الحرمين الشريفين؟",
    ]
    
    for query in queries:
        print(f"\n🤖 السؤال: '{query}'")
        print("   جاري معالجة السؤال...")
        
        response = await agent.process_query(query)
        
        print(f"\n📌 قرار الـ Agent: {response.decision.value}")
        print(f"📝 الإجابة: {response.answer[:200]}...")
        
        if response.sources:
            print(f"\n📚 المصادر المستخدمة ({len(response.sources)} وثائق):")
            for i, source in enumerate(response.sources[:2], 1):
                print(f"   {i}. {source.text[:80]}... (درجة: {source.score:.1%})")
        
        if response.reasoning:
            print(f"\n💭 التفسير: {response.reasoning}")


# ============================================
# EXAMPLE 5: استخدام FastAPI
# ============================================

async def example_5_api_usage():
    """
    المثال 5: استخدام API مع requests
    """
    print("\n" + "=" * 60)
    print("مثال 5: استخدام FastAPI")
    print("=" * 60)
    
    print("""
    🌐 بعد تشغيل الخادم:
    
    python main.py
    
    يمكنك استخدام الـ API:
    """)
    
    print("""
    1️⃣ الاستعلام العادي:
    
    curl -X POST "http://localhost:8000/api/query" \\
      -H "Content-Type: application/json" \\
      -d '{
        "query": "ما هي عاصمة السعودية؟",
        "top_k": 5
      }'
    
    الاستجابة:
    {
      "decision": "search_knowledge_base",
      "answer": "الرياض هي عاصمة المملكة العربية السعودية...",
      "sources": [
        {
          "id": "doc_0",
          "text": "الرياض هي عاصمة المملكة العربية السعودية...",
          "score": 0.95,
          "metadata": {...}
        }
      ],
      "reasoning": "تم البحث في قاعدة المعارف والإجابة بناءً على المصادر"
    }
    """)
    
    print("""
    2️⃣ فهرسة وثائق:
    
    curl -X POST "http://localhost:8000/api/index" \\
      -H "Content-Type: application/json" \\
      -d '{
        "documents": ["نص الوثيقة الأولى", "نص الوثيقة الثانية"],
        "metadata": [
          {"source": "source1"},
          {"source": "source2"}
        ]
      }'
    """)
    
    print("""
    3️⃣ البحث المباشر:
    
    curl "http://localhost:8000/api/search?query=السعودية&top_k=3"
    """)


# ============================================
# EXAMPLE 6: معالجة الأخطاء والقيود
# ============================================

async def example_6_error_handling():
    """
    المثال 6: معالجة الأخطاء بشكل احترافي
    """
    print("\n" + "=" * 60)
    print("مثال 6: معالجة الأخطاء")
    print("=" * 60)
    
    from agent import get_agent
    from config import settings
    
    agent = get_agent()
    
    print("""
    ✅ الأخطاء الشائعة والحلول:
    
    1. **خطأ في API Key**
       ❌ "Invalid API key"
       ✅ الحل: تحقق من .env وأن المفتاح صحيح
    
    2. **Pinecone غير متصل**
       ❌ "Failed to connect to Pinecone"
       ✅ الحل: استخدم MockRetriever للاختبار المحلي
    
    3. **استعلام طويل جداً**
       ❌ "Input too long"
       ✅ الحل: قسم الاستعلام إلى أسئلة أصغر
    
    4. **الكثير من الاستعلامات بسرعة**
       ❌ "Rate limit exceeded"
       ✅ الحل: أضف delay أو استخدم queue
    """)
    
    # مثال على معالجة الأخطاء
    print("\n💻 مثال كود:")
    print("""
    try:
        response = await agent.process_query("سؤالي")
    except Exception as e:
        print(f"خطأ: {str(e)}")
        # معالجة الخطأ
        return default_response()
    """)


# ============================================
# EXAMPLE 7: الأداء والتحسينات
# ============================================

async def example_7_performance():
    """
    المثال 7: نصائح الأداء والتحسينات
    """
    print("\n" + "=" * 60)
    print("مثال 7: نصائح الأداء")
    print("=" * 60)
    
    print("""
    ⚡ تحسينات الأداء:
    
    1. **Caching** للاستعلامات المتكررة:
    
    from functools import lru_cache
    
    @lru_cache(maxsize=100)
    async def cached_query(query: str):
        return await agent.process_query(query)
    
    2. **Batch Processing** للوثائق:
    
    # بدلاً من:
    for doc in documents:
        retriever.index_documents([doc])
    
    # استخدم:
    retriever.index_documents(documents)  # ✅ أسرع
    
    3. **Async/Await** للتطبيقات المتزامنة:
    
    # ✓ معالجة استعلامات متعددة بتوازي
    results = await asyncio.gather(*[
        agent.process_query(q) for q in queries
    ])
    
    4. **توفير Token الـ API**:
    
    # قصر الإجابات
    llm_max_tokens: int = 1024  # بدلاً من 2048
    
    5. **استخدام Embeddings محلية**:
    
    # بدلاً من API calls باهظة
    embeddings = get_embedding_model()  # محلي وسريع
    """)


# ============================================
# Main - تشغيل جميع الأمثلة
# ============================================

async def main():
    """تشغيل جميع الأمثلة"""
    
    print("""
╔═══════════════════════════════════════════════════════╗
║     أمثلة عملية على نظام RAG العربي الذكي           ║
║                                                       ║
║  اختر المثال الذي تريد تشغيله أو شغل الكل           ║
╚═══════════════════════════════════════════════════════╝
    """)
    
    examples = {
        "1": ("التهيئة الأساسية", example_1_basic_setup),
        "2": ("فهرسة الوثائق", example_2_indexing),
        "3": ("البحث البسيط", example_3_simple_search),
        "4": ("الـ Agent الذكي", example_4_agent_query),
        "5": ("استخدام FastAPI", example_5_api_usage),
        "6": ("معالجة الأخطاء", example_6_error_handling),
        "7": ("نصائح الأداء", example_7_performance),
    }
    
    print("\n📋 الأمثلة المتاحة:\n")
    for num, (name, _) in examples.items():
        print(f"  {num}. {name}")
    
    print(f"  0. تشغيل جميع الأمثلة")
    print(f"  exit. خروج")
    
    choice = input("\n👉 اختر رقم المثال: ").strip()
    
    if choice.lower() == "exit":
        print("👋 إلى اللقاء!")
        return
    
    if choice == "0":
        print("\n🚀 تشغيل جميع الأمثلة...\n")
        for num in ["1", "2", "3", "4", "5", "6", "7"]:
            try:
                await examples[num][1]()
            except Exception as e:
                print(f"❌ خطأ في المثال {num}: {str(e)}")
            await asyncio.sleep(1)
    elif choice in examples:
        print(f"\n🚀 تشغيل المثال: {examples[choice][0]}\n")
        try:
            await examples[choice][1]()
        except Exception as e:
            print(f"❌ خطأ: {str(e)}")
    else:
        print("❌ اختيار غير صحيح!")


if __name__ == "__main__":
    asyncio.run(main())
