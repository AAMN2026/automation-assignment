from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Sample text
texts = [
    "I am learning Gen AI Architect",
    "LangChain helps build AI applications",
    "Vector databases store embeddings"
]

# Load embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create vector database
vectorstore = Chroma.from_texts(
    texts=texts,
    embedding=embedding,
    persist_directory="./chroma_db"
)

# Similarity search
results = vectorstore.similarity_search("What am I learning?")
print(results[0].page_content)