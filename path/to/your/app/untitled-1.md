# Chroma RAG Demo with Ollama and LangChain

This demo showcases a Retrieval-Augmented Generation (RAG) system using:
- **Chroma**: An AI-native open-source embedding database
- **Ollama**: For running large language models locally
- **LangChain**: For orchestrating the RAG pipeline

## Prerequisites

1. **Ollama**: Install Ollama from [https://ollama.ai/](https://ollama.ai/)
2. **Required Models**: Pull the required models using:
   ```bash
   ollama pull qwen3:8b
   ollama pull nomic-embed-text
