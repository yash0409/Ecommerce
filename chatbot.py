import json
import numpy as np
import faiss
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# --- 1. CONFIGURATION ---
# Get your key from https://openrouter.ai/settings/keys
OPENROUTER_API_KEY = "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"
# Model format is "provider/model-name"
MODEL_ID = "google/gemini-2.0-flash-001" 

# Initialize the OpenAI-compatible client for OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    default_headers={
        "HTTP-Referer": "http://localhost:3000", # Optional: Your site URL for rankings
        "X-Title": "Grocery RAG Bot",           # Optional: Your site title
    }
)

embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# --- 2. LOAD DATA & INDEX ---
with open('data.json', 'r') as f:
    products = json.load(f)
index = faiss.read_index("grocery_index.faiss")

# --- 3. RAG FUNCTIONS ---

def retrieve_context(query, k=3):
    query_vec = embed_model.encode([query]).astype('float32')
    distances, indices = index.search(query_vec, k)
    flat_indices = indices.flatten()
    
    context_chunks = []
    for idx in flat_indices:
        if idx != -1 and idx < len(products):
            p = products[idx]
            context_chunks.append(f"Product: {p['name']} | Category: {p['category']} | Description: {p['description']}")
    
    return "\n".join(context_chunks)

def grocery_chatbot(user_query):
    context = retrieve_context(user_query)
    
    # OpenRouter uses the standard OpenAI Chat Completion format
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {
                "role": "system", 
                "content": "You are a professional Grocery Store Assistant. Use the provided context to help the customer."
            },
            {
                "role": "user", 
                "content": f"CONTEXT:\n{context}\n\nUSER QUESTION: {user_query}"
            }
        ]
    )
    return response.choices[0].message.content

# --- 4. INTERACTIVE CHAT ---
print(f"--- OpenRouter RAG Bot ({MODEL_ID}) Active ---")
while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ['exit', 'quit']: break
    if not user_input: continue
        
    try:
        answer = grocery_chatbot(user_input)
        print(f"\nAssistant: {answer}\n")
    except Exception as e:
        print(f"\n Error: {e}\n")