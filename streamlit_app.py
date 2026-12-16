import streamlit as st
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import LLMChain

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# 2. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Clinical Information & Patient Support",
    page_icon="🏥"
)

# Innomatics Research Labs logo
st.image("innomatics_logo.png", width=300)

# Chatbot title
st.title("🏥 Clinical Information & Patient Support Chatbot")

st.write(
    "Ask healthcare-related questions for general information."
)


# --------------------------------------------------
# 3. Load healthcare knowledge base
# --------------------------------------------------

@st.cache_resource
def create_retriever():

    loader = TextLoader(
        "knowledge_base/healthcare_information.txt",
        encoding="utf-8"
    )

    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    return retriever


retriever = create_retriever()


# --------------------------------------------------
# 4. Create AI model
# --------------------------------------------------

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# --------------------------------------------------
# 5. Create conversation memory
# --------------------------------------------------

if "memory" not in st.session_state:

    st.session_state.memory = ConversationBufferMemory(
        memory_key="history",
        input_key="query",
        return_messages=True
    )


# --------------------------------------------------
# 6. Healthcare system prompt
# --------------------------------------------------

SYSTEM_PROMPT = """
You are a Clinical Information & Patient Support Chatbot.

Your role is to provide general healthcare information only.

Use the healthcare context provided below to answer the user's question.

HEALTHCARE CONTEXT:
{context}

IMPORTANT SAFETY RULES:

- Do not diagnose diseases.
- Do not prescribe medicines.
- Do not provide personalized medication dosages.
- Do not claim to replace a doctor.
- For emergency symptoms, advise the user to seek immediate medical care.
- If the provided context does not contain enough information,
  clearly say that you do not have enough information.

DOMAIN RESTRICTION:

You must answer ONLY healthcare-related questions.

If the user asks about programming, movies, sports,
politics, shopping, entertainment, or other unrelated topics,
respond:

"I'm designed to assist with healthcare-related questions.
Please ask me a healthcare-related question."

Give clear and easy-to-understand answers.
"""


# --------------------------------------------------
# 7. Create prompt
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages([

    ("system", SYSTEM_PROMPT),

    MessagesPlaceholder(
        variable_name="history"
    ),

    ("human", "{query}")
])


# --------------------------------------------------
# 8. Create chatbot
# --------------------------------------------------

chatbot = LLMChain(
    llm=model,
    prompt=prompt,
    memory=st.session_state.memory
)


# --------------------------------------------------
# 9. User input
# --------------------------------------------------

question = st.chat_input(
    "Ask a healthcare question..."
)


# --------------------------------------------------
# 10. Process question
# --------------------------------------------------

if question:

    # Display user question
    with st.chat_message("user"):
        st.write(question)

    # ------------------------------------------
    # Search the healthcare knowledge base
    # ------------------------------------------

    results = retriever.invoke(question)

    # ------------------------------------------
    # Create context from retrieved documents
    # ------------------------------------------

    context = "\n\n".join(
        document.page_content
        for document in results
    )

    # ------------------------------------------
    # Generate chatbot response
    # ------------------------------------------

    response = chatbot.invoke({
        "query": question,
        "context": context
    })

    # ------------------------------------------
    # Display AI response
    # ------------------------------------------

    with st.chat_message("assistant"):
        st.write(response["text"])

        # Show retrieved information
        with st.expander("📚 View Retrieved Healthcare Information"):

            for i, document in enumerate(results, start=1):

                st.write(f"**Source {i}**")
                st.write(document.page_content)

                st.divider()
        