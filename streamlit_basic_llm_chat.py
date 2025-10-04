"""
Streamlit Basic LLM Chat Application

This module demonstrates a simple chat interface using Streamlit and OpenAI's GPT model
via LangChain. It provides a basic one-turn conversation without session state management.

Features:
    - Simple text-based chat interface
    - OpenAI GPT-4.1-nano model integration via LangChain
    - Response token limit of 100 for concise answers
    - Custom avatars for user and AI messages

Note:
    This is a stateless implementation - conversation history is not preserved
    between interactions. For persistent chat history, see streamlit_stateful_chat_app.py
"""

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


# Load environment variables from the specified .env file
# This file should contain OPENAI_API_KEY
load_dotenv(dotenv_path="/home/bipin/Documents/genai/g25-aug/genai_25_sept/.env")

# Initialize the OpenAI LLM with specific model and token limits
# model: gpt-4.1-nano is a lightweight model for faster responses
# max_completion_tokens: limits response length to 100 tokens
llm = ChatOpenAI(model="gpt-4.1-nano", max_completion_tokens=100)


# Set the page title
st.title("Chat AI")


# Create a chat input widget for user messages
prompt = st.chat_input(" Say Something")

# Process user input when a message is submitted
if prompt:
    # Display user message in a chat bubble with custom avatar
    with st.chat_message("user", avatar="🧑‍💻"):
        st.write(prompt)

    # Display AI response in a chat bubble with custom avatar
    with st.chat_message("ai", avatar="🦖"):
        # Invoke the LLM with the user's prompt and get response
        output = llm.invoke(prompt)
        # Display the AI's response content
        st.markdown(output.content)
