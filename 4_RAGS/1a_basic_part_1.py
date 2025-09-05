import os
from langchain_text_splitters import CharacterTextSplitter  # Updated import
from langchain_community.document_loaders import TextLoader  # Updated import
from langchain_chroma import Chroma # this is required for the vector database and this allows the langchain to interact with the vector database
from langchain_openai import OpenAIEmbeddings


# Define the directory containing the text file and the persistent directory
current_dir = os.path.dirname(os.path.abspath(__file__))
#__file__ would be: 1a_basic_part_1.py
# os.path.abspath(__file__) ensures it's the full absolute path (though it already is in this case)
# os.path.dirname(os.path.abspath(__file__)) extracts just: 4_RAGS
# So current_dir will contain 4_RAGS - the directory where your script is located, without the filename.
file_path = os.path.join(current_dir, "documents", "lord_of_the_rings.txt")
persistent_directory = os.path.join(current_dir, "db", "chroma_db") # this will be the directory where the vector database will be stored

# Check if the Chroma vector store already exists
if not os.path.exists(persistent_directory):
    print("Persistent directory does not exist. Initializing vector store...")

    # Ensure the text file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    # Read the text content from the file:-
    loader = TextLoader(file_path)
    documents = loader.load() # this returns a list of Document objects

    # Split the document into chunks
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    docs = text_splitter.split_documents(documents) # the list of documents that were returned by the loader is being split into smaller chunks 

    # Display information about the split documents
    print("\n--- Document Chunks Information ---")
    print(f"Number of document chunks: {len(docs)}")
    print(f"Sample chunk:\n{docs[0].page_content}\n") # in the list of documents returned each document containd two attributes 1) page_content and 2) meta_data

    # Create embeddings (vectors) for the documents
    print("\n--- Creating embeddings ---")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small") # Update to a valid embedding model if needed
    print("\n--- Finished creating embeddings ---")

    # Create the vector store and persist it automatically
    print("\n--- Creating vector store ---")
    db = Chroma.from_documents(
        docs, embeddings, persist_directory=persistent_directory)
    print("\n--- Finished creating vector store ---")


else:
    print("Vector store already exists. No need to initialize.")

