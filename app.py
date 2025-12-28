import streamlit as st
import json
import faiss
import numpy as np
import os
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# --- PAGE CONFIG ---
st.set_page_config(page_title="Grocery AI", page_icon="🛒", layout="centered")
st.title("🛒 Smart Grocery Assistant")

# --- 1. SECRETS & CLIENT ---
# Accessing secrets from the sidebar or st.secrets (recommended for deployment)
api_key = st.sidebar.text_input("OpenRouter API Key", 
                                value=st.secrets.get("OPENROUTER_API_KEY", ""), 
                                type="password")
MODEL_ID = "google/gemini-2.0-flash-001"

# --- 2. CACHED RESOURCES ---
@st.cache_resource
def get_resources():
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Load or Rebuild Index logic
    if not os.path.exists("data.json"):
        st.error("Missing 'data.json' file!")
        st.stop()
        
    with open('data.json', 'r') as f:
        products = json.load(f)
        
    if not os.path.exists("grocery_index.faiss"):
        st.warning("Index not found. Rebuilding from data.json...")
        texts = [f"{p['name']} {p['description']}" for p in products]
        embeddings = embed_model.encode(texts).astype('float32')
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, "grocery_index.faiss")
    else:
        index = faiss.read_index("grocery_index.faiss")
        
    return embed_model, products, index

if not api_key:
    st.info("Please enter your OpenRouter API Key in the sidebar to begin.")
    st.stop()

embed_model, products, index = get_resources()
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

# --- 3. RAG LOGIC ---
def retrieve_context(query, k=3):
    query_vec = embed_model.encode([query]).astype('float32')
    _, indices = index.search(query_vec, k)
    flat_indices = indices.flatten()
    
    context = []
    for idx in flat_indices:
        if 0 <= idx < len(products):
            p = products[idx]
            context.append(f"Item: {p['name']} ({p['category']})\nDescription: {p['description']}")
    return "\n\n".join(context)

# --- 4. CHAT HISTORY & UI ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I'm your grocery helper. How can I help you find things today?"}
    ]

# Display history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("I'm looking for high-protein snacks..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieval
    context = retrieve_context(prompt)
    
    # Generate Response with Streaming
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        # We pass the last 5 messages for memory + the current context
        messages_to_send = [
            {"role": "system", "content": f"You are a helpful Grocery Assistant. Use this context to help:\n{context}"},
            *st.session_state.messages[-5:] 
        ]

        try:
            stream = client.chat.completions.create(
                model=MODEL_ID,
                messages=messages_to_send,
                stream=True,
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    response_placeholder.markdown(full_response + "▌")
            
            response_placeholder.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            
            with st.expander("Search Details"):
                st.write("**Top items found in inventory:**")
                st.info(context)
                
        except Exception as e:
            st.error(f"API Error: {e}")