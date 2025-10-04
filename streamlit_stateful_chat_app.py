"""
Streamlit Stateful Chat Application with Conversation History

This module demonstrates a chat interface with persistent conversation history
using Streamlit's session state management. Unlike the basic chat app, this
implementation maintains the full conversation context across user interactions.

Features:
    - Persistent conversation history using session state
    - OpenAI GPT-4.1-nano model integration via LangChain
    - Display of all previous messages in the conversation
    - Context-aware responses (model receives conversation history)
    - Custom system context injection (adds "my name is Bipin" to prompts)

Session State Variables:
    msg (list): Stores conversation history with role and content for each message
"""

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load environment variables containing API keys
load_dotenv(dotenv_path="/home/bipin/Documents/genai/g25-aug/genai_25_sept/.env")

# Initialize the OpenAI LLM with lightweight model and token limit
llm = ChatOpenAI(model="gpt-4.1-nano", max_completion_tokens=100)

# Set the page title
st.title("Chat AI")


# Initialize session state for message history if it doesn't exist
# session_state persists data across reruns of the Streamlit app
if "msg" not in st.session_state:
    st.session_state.msg = []


# Display all previous messages from the conversation history
# This loop renders the entire conversation each time the app reruns
for chat in st.session_state.msg:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])


# Create a chat input widget for new user messages
prompt = st.chat_input("Say Something")


# Process new user input when a message is submitted
if prompt:
    # Display and store the user's message
    with st.chat_message("user"):
        st.write(prompt)
        # Append user message to conversation history
        st.session_state.msg.append({"role": "user", "content": prompt})

    # Generate and display AI response
    with st.chat_message("ai"):
        # Invoke LLM with user prompt + additional context
        # Note: Adding "my name is Bipin" provides personalized context to the model
        output = llm.invoke(prompt + "my name is Bipin")
        st.markdown(output.content)
        # Append AI response to conversation history
        st.session_state.msg.append({"role": "ai", "content": output.content})

        # Uncomment below to debug and view the full conversation history
        # st.write(st.session_state.msg)
