import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# define the persistent directory
current_dir = os.path.dirname(os.path.abspath(__file__))
persistent_directory = os.path.join(current_dir,"db", "chroma_db") # this will be the directory where the vector database will be stored

#define the embedding model
embeddings = OpenAIEmbeddings(model="text-embedding-3-small") # this model should be the same as the one used to create the vector store

# Load the existing vector store with the embedding function
db = Chroma(persist_directory=persistent_directory,
            embedding_function=embeddings) #embedding_function=embeddings: Provides the embedding model that will be used to convert queries into vectors

# Define the user's question
query = "Where does Gandalf meet Frodo?"

# Retrieve relevant documents based on the query
retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 10, "score_threshold": 0.5}, # Adjust the threshold as needed the score_threshold is the minimum similarity score for a document to be considered relevant

    # k = 10 means find 10 most similar chunks of text to the query

)
relevant_docs = retriever.invoke(query)

# Display the relevant results with metadata
print("\n--- Relevant Documents ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")
    if doc.metadata:
        print(f"Source: {doc.metadata.get('source', 'Unknown')}\n")