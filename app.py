from dotenv import load_dotenv
load_dotenv()
import os
import streamlit as st
import wikipedia
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.1-8b-instant"
def fetch_context(query):
    try:
        results = wikipedia.search(query, results=3)
        if not results:
            return "No context found"
        for result in results:
            try:
                page = wikipedia.page(result, auto_suggest=False)
                return page.content[:1000]
            except Exception:
                continue
        return "Could not retrieve context."
    except Exception:
        return "Could not retrieve context."
def query_llm(question, context):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a hallucination detection assistant. Answer ONLY using facts present in the provided context. Do not use your own knowledge. If the context does not contain the answer, say 'I don't know based on available information.'"
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ],
        max_tokens=200,
        temperature=0.3
    )
    return response.choices[0].message.content
def check_hallucination(answer, context):
    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())
    
    stopwords = {"the", "a", "an", "is", "it", "in", "on", "at", "to",
                 "and", "or", "of", "for", "with", "that", "this", "was", "are",
                 "i", "don't", "know", "based", "available", "information"}
    answer_words -= stopwords
    context_words -= stopwords
    
    if not answer_words:
        return 0.5, "uncertain"
    
    overlap = answer_words.intersection(context_words)
    score = len(overlap) / len(answer_words)
    if score >= 0.4:
        return score, "reliable"
    elif score >= 0.2:
        return score, "uncertain"
    else:
        return score, "hallucinated"
st.set_page_config(page_title="LLM Hallucination Detector")
st.title("LLM Hallucination Detector")
st.divider()
question = st.text_input("Enter your question:")
if st.button("Analyse", type="primary") and question:
    with st.spinner("Fetching ground truth from Wikipedia..."):
        context = fetch_context(question)
        if context == "Could not retrieve relevant context.":
            short_query = " ".join(question.replace("?","").split()[-3:])
            context = fetch_context(short_query)
        with st.spinner("Querying LLM..."):
            answer = query_llm(question, context)

    score, verdict = check_hallucination(answer, context)
    st.subheader("Ground Truth (Wikipedia)")
    with st.expander("Show source context"):
        st.write(context)
    st.subheader("LLM Answer")
    st.write(answer)
    st.subheader("Hallucination Analysis")
    if verdict == "reliable":
        st.success(f"RELIABLE — Answer is well grounded in source (score: {score:.2f})")
    elif verdict == "uncertain":
        st.warning(f"UNCERTAIN — Partial grounding detected (score: {score:.2f})")
    else:
        st.error(f"LIKELY HALLUCINATED — Answer poorly supported by source (score: {score:.2f})")
    st.progress(score)
    st.caption("Score is the overlap between LLM answer and Wikipedia source content")