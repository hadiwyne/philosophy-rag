# Philosophy RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about philosophy using a knowledge base of philosophical texts. Built with Streamlit, Sentence Transformers, ChromaDB, and OpenRouter API.

## Features

- **RAG Architecture**: Retrieves relevant passages from a knowledge base before generating answers
- **CPU Optimized**: Designed to run efficiently on CPU without GPU requirements
- **Interactive Web Interface**: User-friendly Streamlit interface for chatting
- **Persistent Storage**: ChromaDB stores embeddings on disk for faster subsequent runs
- **Configurable**: Easy configuration via environment variables

## Prerequisites

- Python 3.8 or higher
- OpenRouter API key (get one at [https://openrouter.ai/settings/keys](https://openrouter.ai/settings/keys))
- Philosophy dataset CSV file (download from [Kaggle](https://www.kaggle.com/datasets/kouroshalizadeh/history-of-philosophy))

## Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**:
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Edit `.env` and add your configuration:
     ```
     OPENROUTER_API_KEY=your-api-key-here
     CSV_FILE_PATH=./philosophy_data.csv
     CHROMA_DB_PATH=./chroma_db
     ```

4. **Download the dataset**:
   - Download `philosophy_data.csv` from [Kaggle](https://www.kaggle.com/datasets/kouroshalizadeh/history-of-philosophy)
   - Place it in the project directory (or update `CSV_FILE_PATH` in `.env`)

## Usage

1. **Run the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

2. **First Run**:
   - The application will automatically load the CSV file
   - Generate embeddings for all sentences (this may take 10-30 minutes depending on your CPU)
   - Store embeddings in ChromaDB
   - Subsequent runs will be much faster as the embeddings are cached

3. **Using the Chatbot**:
   - Enter your question in the chat input
   - The chatbot will retrieve relevant passages and generate an answer
   - Use the sidebar to adjust settings:
     - **top_k**: Number of context passages to retrieve (1-10)
     - **Show retrieved quotes**: Toggle to see the passages used for context

## Project Structure

```
philosophy_bot/
├── app.py                 # Streamlit main application
├── rag_chatbot.py         # Core RAG logic (retrieve + LLM)
├── data_loader.py         # Data loading and ChromaDB initialization
├── config.py              # Configuration management
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (create from .env.example)
├── .env.example           # Example env file
├── .gitignore             # Git ignore rules
└── README.md              # This file
```

## CPU Optimizations

This application is optimized for CPU usage:

- **Explicit CPU device**: SentenceTransformer explicitly uses CPU
- **Reduced batch sizes**: Smaller batches (16) for encoding
- **Model caching**: Model is cached to avoid reloading
- **Persistent storage**: ChromaDB saves to disk, avoiding re-indexing
- **Lightweight model**: Uses `all-MiniLM-L6-v2`, a fast and efficient model

## Configuration

All configuration is managed through `config.py` and environment variables:

- **OPENROUTER_API_KEY**: Required. Your OpenRouter API key
- **CSV_FILE_PATH**: Path to the philosophy dataset CSV file
- **CHROMA_DB_PATH**: Path where ChromaDB will store embeddings
- **MODEL_NAME**: Sentence transformer model (default: `all-MiniLM-L6-v2`)
- **LLM_MODEL**: LLM model via OpenRouter (default: `mistralai/mistral-7b-instruct`)

## Troubleshooting

### "CSV file not found"
- Ensure the CSV file exists at the path specified in `CSV_FILE_PATH`
- Download the dataset from Kaggle if you haven't already

### "OPENROUTER_API_KEY not set"
- Create a `.env` file from `.env.example`
- Add your OpenRouter API key

### Slow performance
- First run will be slow as it processes ~360k records
- Subsequent runs use cached embeddings and are much faster
- Consider reducing `ENCODING_BATCH_SIZE` in `config.py` if you have limited RAM

### Memory issues
- Reduce `ENCODING_BATCH_SIZE` in `config.py` (default: 16)
- Process data in smaller chunks if needed

## Acknowledgments

- Dataset: [History of Philosophy Dataset](https://www.kaggle.com/datasets/kouroshalizadeh/history-of-philosophy) by Kourosh Alizadeh
- Model: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) by sentence-transformers
- LLM: Mistral 7B via [OpenRouter](https://openrouter.ai/)
