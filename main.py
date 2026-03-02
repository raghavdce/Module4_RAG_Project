import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

# ===============================
# CONFIG
# ===============================
DATA_FOLDER = "data"
TRANSCRIPTION_FOLDER = "transcriptions"
PERSIST_DIRECTORY = "embeddings"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3"


# ===============================
# LOAD DOCUMENTS
# ===============================
def load_documents():
    documents = []

    # Load PDFs
    for file in os.listdir(DATA_FOLDER):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DATA_FOLDER, file))
            documents.extend(loader.load())

    # Load Transcriptions
    for file in os.listdir(TRANSCRIPTION_FOLDER):
        if file.endswith(".txt"):
            loader = TextLoader(os.path.join(TRANSCRIPTION_FOLDER, file))
            documents.extend(loader.load())

    return documents


# ===============================
# SPLIT DOCUMENTS
# ===============================
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_documents(documents)


# ===============================
# BUILD VECTOR STORE
# ===============================
def build_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )

    return vectorstore


# ===============================
# LOAD VECTOR STORE
# ===============================
def load_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    return Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )


# ===============================
# MAIN
# ===============================
def main():

    if not os.path.exists(PERSIST_DIRECTORY):
        print("Building vector database...")
        documents = load_documents()
        chunks = split_documents(documents)
        vectorstore = build_vector_store(chunks)
    else:
        print("Loading existing vector database...")
        vectorstore = load_vector_store()

    # Improved retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    llm = Ollama(model=LLM_MODEL)

    print("\nRAG System Ready! Ask questions (type 'exit' to quit)\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            break

        # ===============================
        # RETRIEVE DOCUMENTS
        # ===============================
        docs = retriever.invoke(query)

        print("\n--- Retrieved Chunks ---")
        for i, doc in enumerate(docs):
            print(f"\nChunk {i+1}:\n{doc.page_content[:300]}")

        # Combine context
        context = "\n\n".join([doc.page_content for doc in docs])

        # ===============================
        # BUILD STRONG PROMPT
        # ===============================
        prompt = f"""
You are an AI assistant answering questions based ONLY on the provided context.

If the answer is not clearly found in the context, say:
"I cannot find this information in the provided documents."

Do NOT guess.
Do NOT make assumptions.

Context:
{context}

Question:
{query}

Answer:
"""

        # ===============================
        # GET RESPONSE
        # ===============================
        response = llm.invoke(prompt)

        print("\nAnswer:\n", response, "\n")


if __name__ == "__main__":
    main()