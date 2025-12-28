import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# 1. Load the grocery data
with open('data.json', 'r') as f:
    products = json.load(f)

# 2. Initialize the Embedding Model
# This model converts text into 384-dimensional vectors
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Prepare the text for embedding
# We combine name and description to give the vector more context
texts = [f"{p['name']}: {p['description']}" for p in products]

# 4. Generate Embeddings
print("Generating embeddings... (this may take a moment)")
embeddings = model.encode(texts)
embeddings = np.array(embeddings).astype('float32')

# 5. Create the FAISS Index
dimension = embeddings.shape[1]  # 384 for this model
index = faiss.IndexFlatL2(dimension)  # L2 distance for similarity
index.add(embeddings)

# 6. Save the index for later use in your RAG model
faiss.write_index(index, "grocery_index.faiss")
print(f"Index created with {index.ntotal} items.")

# 7. Simple Search Function (The "Retrieval" part of RAG)
def search_grocery(query, k=3):
    query_vector = model.encode([query]).astype('float32')
    distances, indices = index.search(query_vector, k)
    
    print(f"\nResults for: '{query}'")
    for i, idx in enumerate(indices[0]):
        product = products[idx]
        print(f"{i+1}. {product['name']} (Dist: {distances[0][i]:.2f})")
        print(f"   Description: {product['description']}")

# Test the search
search_grocery("something healthy for breakfast with high protein")
search_grocery("refreshing citrus drinks")