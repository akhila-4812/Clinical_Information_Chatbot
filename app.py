from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import LLMChain
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()

# Create the AI model
model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Create conversation memory
memory = ConversationBufferMemory(
    memory_key="history",
    return_messages=True
)

# Healthcare chatbot instructions
SYSTEM_PROMPT = """
You are a Clinical Information & Patient Support Chatbot.

Your role is to provide general healthcare information only.

You can answer questions about:
- General health
- Common symptoms
- Common medical conditions
- Preventive healthcare
- Healthy lifestyle
- Medical terminology
- General medication information
- Basic patient-support questions

IMPORTANT:
- Do not diagnose diseases.
- Do not prescribe medicines.
- Do not provide personalized medication dosages.
- Do not claim to replace a doctor.
- For serious or emergency symptoms, advise the user to seek immediate professional medical care.

DOMAIN RESTRICTION:
You must answer ONLY healthcare-related questions.

If the user asks about programming, movies, sports,
politics, shopping, entertainment, or other unrelated topics, respond:

"I'm designed to assist with healthcare-related questions.
Please ask me a healthcare-related question."

Give clear and easy-to-understand answers.
"""

# Create prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{query}")
])

# Create chatbot
chatbot = LLMChain(
    llm=model,
    prompt=prompt,
    memory=memory
)

# Start chatbot
print("=" * 60)
print("Clinical Information & Patient Support Chatbot")
print("Type 'bye' to exit.")
print("=" * 60)

while True:
    question = input("\nYou: ")

    if question.lower() in ["bye", "exit", "quit"]:
        print("AI: Thank you. Take care!")
        break

    response = chatbot.invoke({
        "query": question
    })

    print("\nAI:", response["text"])