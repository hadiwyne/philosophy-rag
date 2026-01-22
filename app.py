"""Streamlit web application for the RAG Philosophy Chatbot."""
import streamlit as st
import config
from data_loader import load_and_process_data, get_collection
from rag_chatbot import RAGChatbot


# Page configuration
st.set_page_config(
    page_title="Philosophy RAG Chatbot",
    layout="wide"
)

# Initialize session state
if "chatbot" not in st.session_state:
    st.session_state.chatbot = None
if "model" not in st.session_state:
    st.session_state.model = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "initialized" not in st.session_state:
    st.session_state.initialized = False


def initialize_chatbot():
    """Initialize the chatbot with data loading and model setup."""
    if st.session_state.initialized:
        return
    
    with st.spinner("Initializing chatbot... This may take a few minutes on first run."):
        try:
            # Load data and get collection
            collection, model = load_and_process_data()
            
            # Store model in session state
            st.session_state.model = model
            
            # Initialize chatbot
            st.session_state.chatbot = RAGChatbot(model=model, collection=collection)
            st.session_state.initialized = True
            st.success("Chatbot initialized successfully!")
        except Exception as e:
            st.error(f"Error initializing chatbot: {str(e)}")
            st.stop()


# Sidebar for settings
with st.sidebar:
    st.title("Settings")
    
    top_k = st.slider(
        "Number of context passages (top_k)",
        min_value=1,
        max_value=10,
        value=config.DEFAULT_TOP_K,
        help="Number of relevant passages to retrieve for context"
    )
    
    show_quotes = st.checkbox(
        "Show retrieved quotes",
        value=False,
        help="Display the retrieved quotes before the LLM response"
    )
    
    st.divider()
    
    st.markdown("### Chat Controls")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    with col2:
        if st.button("Reload Chatbot", use_container_width=True):
            st.session_state.initialized = False
            st.session_state.chatbot = None
            st.session_state.model = None
            st.rerun()
    
    st.markdown("### System Prompt")
    st.caption(
        """
        To change the system prompt, edit `SYSTEM_PROMPT` in `config.py` 
        and click **"Reload Chatbot"** above.
        """
    )
    
    st.divider()
    
    st.markdown("### About")
    st.markdown(
        """
        This is a RAG (Retrieval-Augmented Generation) chatbot 
        that answers questions about philosophy using a knowledge 
        base of philosophical texts.
        
        **Model:** all-MiniLM-L6-v2 (CPU-optimized)
        **LLM:** Mistral 7B via OpenRouter
        """
    )


# Main interface
st.title("Philosophy RAG Chatbot")
st.markdown("Ask questions about philosophy and get answers based on a curated knowledge base.")

# Initialize chatbot
initialize_chatbot()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show retrieved quotes
        if show_quotes and message["role"] == "assistant" and "quotes" in message:
            with st.expander("Retrieved Quotes"):
                for doc, meta in message["quotes"]:
                    st.markdown(f"**{meta['author']}** ({meta['school']}):")
                    st.markdown(f"> {doc}")
                    st.markdown("---")

# Chat input
if prompt := st.chat_input("Ask a question about philosophy..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Retrieve quotes
                quotes = st.session_state.chatbot.retrieve_quotes(prompt, top_k=top_k)
                
                # Generate LLM response
                response = st.session_state.chatbot.ask_llm(prompt, top_k=top_k)
                
                # Display response
                st.markdown(response)
                
                # Store in session state
                message_data = {
                    "role": "assistant",
                    "content": response,
                    "quotes": quotes
                }
                st.session_state.messages.append(message_data)
                
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })
