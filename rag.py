from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# 1. Load healthcare document
loader = TextLoader(
    "knowledge_base/healthcare_information.txt",
    encoding="utf-8"
)

documents = loader.load()


# 2. Split document into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)


# 3. Convert text into embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 4. Create FAISS vector database
vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)


# 5. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# 6. Test retrieval
query = "What are the symptoms of dehydration?"

results = retriever.invoke(query)

print("\nRetrieved healthcare information:\n")

for result in results:
    print(result.page_content)
    print("-" * 50)