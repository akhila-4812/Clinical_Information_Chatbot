# Clinical Information & Patient Support Chatbot

## Project Overview

The Clinical Information & Patient Support Chatbot is a domain-specific healthcare chatbot developed using Python, Streamlit, LangChain, OpenAI, and Retrieval-Augmented Generation (RAG).

The chatbot provides general healthcare information based on a dedicated healthcare knowledge base. It retrieves relevant information from the knowledge base before generating a response.

## Objective

The main objective of this project is to develop a healthcare-focused chatbot that:

- Answers general healthcare-related questions
- Retrieves relevant information from healthcare documents
- Provides domain-specific responses
- Maintains conversation history
- Provides retrieved sources to the user
- Avoids diagnosis and personalized medical prescriptions

## Key Features

- Healthcare domain-specific chatbot
- Retrieval-Augmented Generation (RAG)
- FAISS vector database
- Sentence Transformer embeddings
- OpenAI language model
- Conversational memory
- Streamlit web interface
- Healthcare knowledge base
- Retrieved source display
- Clear chat functionality
- Healthcare safety guardrails

## Technology Stack

- Python
- Streamlit
- LangChain
- OpenAI
- FAISS
- Sentence Transformers
- Hugging Face
- python-dotenv

## RAG Workflow

```text
User Question
      ↓
Retrieve Relevant Healthcare Documents
      ↓
Generate Context
      ↓
OpenAI Language Model
      ↓
Healthcare-focused Response
      ↓
Display Retrieved Sources