"""
Streamlit Multimedia Chat Input Demo

This module demonstrates how to create a Streamlit chat interface that accepts
multimedia file inputs including images, audio, documents, and CSV files.
The chat input component supports file uploads alongside text messages.

Supported file types:
    - Images: jpg, jpeg, png
    - Documents: pdf, csv
    - Audio: wav, mp3
"""

import streamlit as st


# Set the page title
st.title("Chat Input")


# Create a chat input widget that accepts both text and various file types
# The accept_file parameter enables file upload functionality
# file_type parameter restricts the allowed file formats
prompt = st.chat_input(
    " Say Something",
    accept_file=True,
    file_type=["jpg", "jpeg", "png", "csv", "wav", "mp3", "pdf"]
)

# Process the user input when a message or file is submitted
if prompt:
    # Display user message in a chat bubble with custom avatar
    with st.chat_message("user", avatar="🧑‍💻"):
        st.write(prompt.text)

    # Display AI response in a chat bubble with custom avatar
    with st.chat_message("ai", avatar="🦖"):
        st.markdown(" Welcome")
