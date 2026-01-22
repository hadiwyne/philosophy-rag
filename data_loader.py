"""Data loading and ChromaDB initialization with CPU optimizations."""
import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from pathlib import Path
import config


def load_and_process_data():
    """
    Load CSV data, create embeddings, and store in ChromaDB.
    Uses CPU-optimized settings and persistent storage.
    """
    # Initialize persistent ChromaDB client
    chroma_path = Path(config.CHROMA_DB_PATH)
    chroma_path.mkdir(parents=True, exist_ok=True)
    
    client = chromadb.Client(
        Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=str(chroma_path),
            anonymized_telemetry=False
        )
    )
    
    # Get or create collection
    collection_exists = False
    collection = None
    
    # Try to get the existing collection
    try:
        collection = client.get_collection("philosophy")
        print(f"Loaded existing ChromaDB collection from {config.CHROMA_DB_PATH}")
        
        # Check if collection has data
        try:
            existing_count = len(collection.get()['ids'])
            if existing_count > 0:
                print(f"Collection already contains {existing_count} records. Skipping data loading.")
                collection_exists = True
            else:
                print(f"Collection exists but is empty. Will load data.")
        except Exception as e:
            error_msg = str(e).lower()
            # Check for corruption errors
            if "too small" in error_msg or "parquet" in error_msg or "corrupt" in error_msg:
                print(f"Warning: Collection appears corrupted ({str(e)}). Will recreate...")
                try:
                    client.delete_collection("philosophy")
                except Exception:
                    pass
                collection = None  # Reset to None so it gets created below
            else:
                # To see what's wrong
                print(f"Error checking collection data: {str(e)}")
                raise
    except Exception as e:
        # Collection doesn't exist or couldn't be retrieved
        error_msg = str(e).lower()
        # Check if it's a "collection not found" type error
        if "not found" in error_msg or "does not exist" in error_msg:
            print(f"Collection 'philosophy' does not exist. Will create new collection.")
            collection = None 
        # Check for corruption errors
        elif "too small" in error_msg or "parquet" in error_msg or "corrupt" in error_msg:
            print(f"Warning: ChromaDB database appears corrupted. Attempting to reset...")
            try:
                client.delete_collection("philosophy")
            except Exception:
                pass
            collection = None 
        else:
            print(f"Unexpected error getting collection: {str(e)}")
            raise
    
    # Create collection only if it doesn't exist
    if collection is None:
        collection = client.create_collection("philosophy")
        print(f"Created new ChromaDB collection at {config.CHROMA_DB_PATH}")
    
    # Always load the model (needed for queries)
    print(f"Loading model {config.MODEL_NAME} on {config.DEVICE}...")
    model = SentenceTransformer(config.MODEL_NAME)
    
    if collection_exists:
        return collection, model
    
    # Load CSV file
    csv_path = Path(config.CSV_FILE_PATH)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found at {config.CSV_FILE_PATH}. "
            f"Please download it from https://www.kaggle.com/datasets/kouroshalizadeh/history-of-philosophy "
            f"and update CSV_FILE_PATH in your .env file."
        )
    
    print(f"Loading CSV from {config.CSV_FILE_PATH}...")
    df = pd.read_csv(config.CSV_FILE_PATH)
    print(f"Loaded {len(df)} records from CSV")
    
    # Fix data types
    if 'original_publication_date' in df.columns:
        df['original_publication_date'] = df['original_publication_date'].astype(int)
    
    # Prepare sentences
    sentences = df['sentence_lowered'].tolist()
    
    # Generate embeddings with CPU-optimized batch size
    print(f"Generating embeddings with batch size {config.ENCODING_BATCH_SIZE}...")
    vectors = model.encode(
        sentences,
        batch_size=config.ENCODING_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    print(f"Generated {len(vectors)} embeddings")
    
    # Add to ChromaDB in batches
    ids = [f"philo_{i}" for i in range(len(sentences))]
    metadatas = df[['author', 'school', 'original_publication_date']].to_dict(orient='records')
    
    print(f"Adding records to ChromaDB in batches of {config.CHROMA_BATCH_SIZE}...")
    for start in range(0, len(sentences), config.CHROMA_BATCH_SIZE):
        end = min(start + config.CHROMA_BATCH_SIZE, len(sentences))
        collection.add(
            documents=sentences[start:end],
            embeddings=vectors[start:end].tolist(),
            ids=ids[start:end],
            metadatas=metadatas[start:end]
        )
        print(f"Added records {start} to {end}")
    
    print(f"Successfully added {len(sentences)} records to ChromaDB")
    return collection, model


def get_collection():
    """Get existing ChromaDB collection without loading data."""
    chroma_path = Path(config.CHROMA_DB_PATH)
    if not chroma_path.exists():
        raise FileNotFoundError(
            f"ChromaDB not found at {config.CHROMA_DB_PATH}. "
            f"Please run data loading first."
        )
    
    client = chromadb.Client(
        Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=str(chroma_path),
            anonymized_telemetry=False
        )
    )
    collection = client.get_collection("philosophy")
    return collection
