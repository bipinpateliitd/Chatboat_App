# Chatboat_App
Chatbot applications using Streamlit and LangChain

## Overview
This repository contains multiple demonstration applications showcasing different chatbot implementations using Streamlit and LangChain with OpenAI's GPT models.

## Features
- **Basic Chat Interface**: Simple text-based chat with OpenAI LLM
- **Stateful Chat**: Conversation history management using session state
- **Multimedia Input**: Chat interface supporting images, audio, and documents
- **Vision Analysis**: Image analysis using GPT-4o vision capabilities
- **Dynamic Prompts**: Role-based chat templates with LangChain

## Setup Instructions

### 1. API Key Configuration

This project requires an OpenAI API key. Follow these steps:

1. **Get your OpenAI API key**:
   - Visit [OpenAI Platform](https://platform.openai.com/api-keys)
   - Sign in or create an account
   - Navigate to API Keys section
   - Create a new secret key and copy it

2. **Create environment file**:
   ```bash
   # Use the env.txt template as reference
   cp env.txt .env
   ```

3. **Add your API key to .env**:
   ```bash
   # Edit the .env file and add your actual API key
   OPENAI_API_KEY=sk-proj-your-actual-api-key-here
   ```

4. **Update file paths** (if needed):
   - Open each Python file
   - Update the `dotenv_path` in `load_dotenv()` to point to your `.env` file location
   - Default path: `/home/bipin/Documents/genai/g25-aug/genai_25_sept/.env`

5. **Secure your API key**:
   ```bash
   # Add .env to .gitignore to prevent committing secrets
   echo ".env" >> .gitignore
   ```

### 2. Installation

Install required dependencies:
```bash
pip install streamlit langchain langchain-openai python-dotenv
```

### 3. Running the Applications

Run any of the Streamlit applications:
```bash
# Basic LLM chat
streamlit run streamlit_basic_llm_chat.py

# Stateful chat with history
streamlit run streamlit_stateful_chat_app.py

# Multimedia input demo
streamlit run streamlit_multimedia_chat_input.py
```

Run Jupyter notebooks:
```bash
jupyter notebook langchain_chat_template_demo.ipynb
jupyter notebook langchain_image_analysis_demo.ipynb
```

## File Descriptions

### Python Applications
- `streamlit_basic_llm_chat.py` - Basic chat without conversation history
- `streamlit_stateful_chat_app.py` - Chat with persistent session state
- `streamlit_multimedia_chat_input.py` - Chat supporting file uploads

### Jupyter Notebooks
- `langchain_chat_template_demo.ipynb` - Dynamic prompt templates
- `langchain_image_analysis_demo.ipynb` - Vision model integration

## Security Notes
⚠️ **Never commit your .env file or API keys to version control!**
- Always use `.env` files for sensitive credentials
- Add `.env` to your `.gitignore`
- Use environment variables in production deployments
