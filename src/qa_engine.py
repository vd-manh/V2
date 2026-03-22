import math
import os

from retrieval_utility import (
    retrieve_with_mmr_and_rerank,
    build_metadata_filter,
    get_subject_retrieval_config,
    rerank_documents,
)

# --- Cấu hình thông báo mặc định ---
LOW_RELIABILITY_MESSAGE = "Rất tiếc, tôi không tìm thấy thông tin đủ tin cậy trong tài liệu để trả lời câu hỏi này."

def _mode_instruction(query_mode):
    mode = (query_mode or "Explain").strip().lower()
    if mode == "exam answer":
        return "Provide a structured exam-style answer with clear headings and a concise conclusion."
    if mode == "short notes":
        return "Provide brief summary notes in bullet points (5-8 lines)."
    return "Explain clearly and academically."

def _language_instruction():
    # CHIẾN THUẬT: Yêu cầu AI tự soi gương ngôn ngữ của người dùng
    return (
        "CRITICAL: Identify the language of the User's question and respond ONLY in that language. "
        "If the user asks in Vietnamese, answer in Vietnamese. If in English, answer in English. "
        "Do not be influenced by the language of the provided context."
    )

def format_context(scored_docs, limit=3):
    if not scored_docs:
        return ""
    context_parts = []
    for idx, (doc, _) in enumerate(scored_docs[:limit], start=1):
        metadata = doc.metadata or {}
        filename = os.path.basename(metadata.get("filename") or metadata.get("source") or "Document")
        page_number = metadata.get("page", "N/A")
        if isinstance(page_number, int): page_number += 1
        
        context_parts.append(
            f"[Source {idx}] File: {filename} | Page: {page_number}\n{doc.page_content.strip()}"
        )
    return "\n\n".join(context_parts)

def build_citations(scored_docs, limit=4):
    if not scored_docs:
        return []
    citations = []
    for doc, score in scored_docs[:limit]:
        metadata = doc.metadata or {}
        page = metadata.get("page")
        if isinstance(page, int): page += 1
        filename = os.path.basename(metadata.get("filename") or metadata.get("source") or "Doc")

        citations.append({
            "filename": filename,
            "page": page or "N/A",
            "score": float(score),
            "snippet": doc.page_content[:200].strip()
        })
    return citations

def _retrieve_scored_docs(user_input, selected_subject, selected_chapter, vectorstore, reranker, use_metadata_filter):
    scored_docs = []
    confidence = 0.0
    subj = selected_subject if selected_subject else "physics"
    retrieval_cfg = get_subject_retrieval_config(subj.lower())

    try:
        # Nếu chọn chế độ môn học và có chọn chương cụ thể
        if use_metadata_filter and selected_chapter and selected_chapter != "All":
            scored_docs, confidence, retrieval_cfg = retrieve_with_mmr_and_rerank(
                vectorstore=vectorstore,
                query=user_input,
                subject=selected_subject,
                chapter=selected_chapter,
                reranker=reranker,
            )
        else:
            # Chế độ tìm kiếm tự do (My Documents)
            retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 6, "fetch_k": 25, "lambda_mult": 0.5}
            )
            docs = retriever.invoke(user_input)
            if docs:
                scored_docs = rerank_documents(query=user_input, docs=docs, reranker=reranker, top_n=3)
                if scored_docs:
                    confidence = 1.0 / (1.0 + math.exp(-scored_docs[0][1]))
    except Exception as e:
        print(f"[LOG] Retrieval Error: {e}")
    
    return scored_docs, confidence, retrieval_cfg

def answer_from_sources(
    user_input, selected_subject, selected_chapter, chat_history, vectorstore, 
    llm, reranker, query_mode="Explain", output_language="Auto",
    use_metadata_filter=False, low_reliability_message=LOW_RELIABILITY_MESSAGE
):
    # 1. Lấy dữ liệu từ DB
    scored_docs, confidence, _ = _retrieve_scored_docs(
        user_input, selected_subject, selected_chapter, vectorstore, reranker, use_metadata_filter
    )

    # 2. Kiểm tra rác (Threshold 0.35 là mức trung bình an toàn)
    if not scored_docs or confidence < 0.35:
        return low_reliability_message, True, []

    # 3. Chuẩn bị Prompt linh hoạt
    context_text = format_context(scored_docs)
    citations = build_citations(scored_docs)
    lang_rule = _language_instruction()
    mode_inst = _mode_instruction(query_mode)

    prompt = f"""
You are an academic assistant.
{lang_rule}

RULES:
1. Use ONLY the Context below to answer.
2. If the context is missing info, state that you cannot find the answer in the provided language.
3. {mode_inst}

Context:
{context_text}

Question: {user_input}
"""
    response = llm.invoke(prompt)
    return response.content.strip(), False, citations

def generate_quiz_from_sources(
    selected_subject, selected_chapter, vectorstore, llm, 
    num_questions=5, output_language="Auto", use_metadata_filter=True
):
    """Hàm tạo câu hỏi trắc nghiệm đồng bộ với main.py"""
    search_query = "main concepts and definitions"
    docs = vectorstore.similarity_search(query=search_query, k=10)
    
    if not docs:
        return "No documents found to generate a quiz."

    context_text = format_context([(doc, 0.0) for doc in docs], limit=8)
    lang_rule = _language_instruction()
    
    prompt = f"""
Create an educational quiz with {int(num_questions)} questions based on the content below.
{lang_rule}
Each question must have 4 options, a correct answer, and an explanation.

Content:
{context_text}
"""
    response = llm.invoke(prompt)
    return response.content.strip()