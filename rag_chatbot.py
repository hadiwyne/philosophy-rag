"""RAG Chatbot class with CPU optimizations."""
import requests
import config
from sentence_transformers import SentenceTransformer


class RAGChatbot:
    """RAG Chatbot that retrieves relevant quotes and generates answers using LLM."""
    
    def __init__(self, model=None, collection=None):
        """
        Initialize the RAG chatbot.
        
        Args:
            model: Pre-loaded SentenceTransformer model (optional, will load if not provided)
            collection: ChromaDB collection (required)
        """
        self.collection = collection
        if model is None:
            print(f"Loading model {config.MODEL_NAME} on {config.DEVICE}...")
            self.model = SentenceTransformer(config.MODEL_NAME, device=config.DEVICE)
        else:
            self.model = model
    
    def retrieve_quotes(self, question: str, top_k: int = None):
        """
        Retrieve relevant quotes from the knowledge base.
        
        Args:
            question: User's question
            top_k: Number of results to retrieve (defaults to config.DEFAULT_TOP_K)
        
        Returns:
            List of tuples (document, metadata)
        """
        if top_k is None:
            top_k = config.DEFAULT_TOP_K
        
        # Encode the question
        q_vec = self.model.encode([question], convert_to_numpy=True).tolist()
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=q_vec,
            n_results=top_k,
            include=["documents", "metadatas"]
        )
        
        # Return as list of tuples
        return list(zip(results['documents'][0], results['metadatas'][0]))
    
    def ask_llm(self, question: str, top_k: int = None) -> str:
        """
        Retrieve relevant context and ask LLM to generate an answer.
        
        Args:
            question: User's question
            top_k: Number of context passages to retrieve
        
        Returns:
            LLM-generated answer string
        """
        if top_k is None:
            top_k = config.DEFAULT_TOP_K
        
        # Retrieve relevant quotes
        ctx = self.retrieve_quotes(question, top_k=top_k)
        
        # Format context
        quotes_text = "\n\n".join(
            f"{m['author']} ({m['school']}): \"{d}\"" for d, m in ctx
        )
        
        # Prepare messages
        messages = [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Here are some passages:\n\n{quotes_text}\n\nQUESTION: {question}\n\nAnswer based on those passages."
            }
        ]
        
        # Prepare API request
        headers = {
            "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": config.LLM_MODEL,
            "messages": messages
        }
        
        # Make API request
        try:
            response = requests.post(
                config.OPENROUTER_API_URL,
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            error_msg = f"Error contacting OpenRouter API: {str(e)}"
            if hasattr(e, 'response') and e.response is not None:
                error_msg += f"\nResponse: {e.response.text}"
            return f"Sorry, an error occurred: {error_msg}"
        except KeyError as e:
            return f"Sorry, unexpected response format from API: {str(e)}"
        except Exception as e:
            return f"Sorry, an unexpected error occurred: {str(e)}"
