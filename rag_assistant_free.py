"""
RAG Document Analysis Assistant - FREE VERSION
Uses free LLMs (no API key needed!)
Answers questions strictly using provided document context.
"""

import os
from pathlib import Path
import json
from datetime import datetime
from typing import Optional

# Updated imports for LangChain 0.2+
from langchain_community.document_loaders import PDFPlumberLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# For free embedding - using sentence-transformers (no API key needed)
from langchain_community.embeddings import HuggingFaceEmbeddings

# For free LLM - using Ollama or HuggingFace local
try:
    from langchain_community.llms import Ollama
    OLLAMA_AVAILABLE = True
except:
    OLLAMA_AVAILABLE = False

# Fallback to a simpler approach if needed
from langchain.llms import LlamaCpp


class RAGDocumentAssistant:
    """Document analysis assistant using FREE models (no API key needed)."""
    
    def __init__(self, use_ollama: bool = True):
        """
        Initialize the RAG assistant with FREE models.
        
        Args:
            use_ollama: Use Ollama if available (fastest), else use local model
        """
        self.documents = []
        self.vector_store = None
        self.retriever = None
        self.qa_chain = None
        
        print("Initializing FREE RAG Assistant...")
        print("(No API keys needed!)\n")
        
        # Initialize embeddings (FREE - HuggingFace)
        print("Loading embedding model (this may take a moment first time)...")
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                # Use CPU (no GPU needed)
            )
            print("✓ Embedding model loaded\n")
        except Exception as e:
            print(f"Error loading embeddings: {e}")
            print("Install with: pip install sentence-transformers")
            raise
        
        # Initialize LLM (FREE - Ollama or local)
        self.llm = self._initialize_llm(use_ollama)
    
    def _initialize_llm(self, use_ollama: bool):
        """Initialize free LLM."""
        
        if use_ollama and OLLAMA_AVAILABLE:
            print("Using Ollama (fastest option)")
            print("Make sure Ollama is running: ollama serve")
            print("Pull model: ollama pull mistral\n")
            try:
                llm = Ollama(
                    model="mistral",  # Or: "neural-chat", "orca-mini"
                    temperature=0
                )
                # Test connection
                llm.invoke("test")
                return llm
            except Exception as e:
                print(f"Ollama not available: {e}")
                print("Falling back to local model...\n")
        
        print("Using local model (slower, but works offline)")
        print("Downloading model (500MB, one-time)...\n")
        
        # Use a quantized local model
        try:
            llm = Ollama(model="orca-mini", temperature=0)
            #llm = Ollama(model="mistral", temperature=0)
            return llm
        except:
            # If neither works, use a simple rule-based approach
            print("Warning: Could not load LLM. Using fallback mode.")
            return None
    
    def load_documents(self, file_paths: list) -> None:
        """
        Load documents from file paths (supports PDF and TXT).
        
        Args:
            file_paths: List of file paths to load
        """
        self.documents = []
        
        for file_path in file_paths:
            path = Path(file_path)
            
            if not path.exists():
                print(f"Warning: File not found: {file_path}")
                continue
            
            print(f"Loading: {path.name}...")
            
            try:
                if path.suffix.lower() == ".pdf":
                    loader = PDFPlumberLoader(str(path))
                    docs = loader.load()
                elif path.suffix.lower() == ".txt":
                    loader = TextLoader(str(path))
                    docs = loader.load()
                else:
                    print(f"Skipping unsupported file type: {path.suffix}")
                    continue
                
                # Add source metadata
                for doc in docs:
                    doc.metadata["source"] = path.name
                
                self.documents.extend(docs)
                print(f"  ✓ Loaded {len(docs)} pages/sections from {path.name}")
            
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
    
    def build_vector_store(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> None:
        """
        Split documents and build vector store.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks for context
        """
        if not self.documents:
            raise ValueError("No documents loaded. Call load_documents() first.")
        
        print("\nSplitting documents into chunks...")
        
        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        
        self.documents = splitter.split_documents(self.documents)
        print(f"Created {len(self.documents)} chunks")
        
        # Create vector store
        print("Creating embeddings and vector store...")
        print("(This may take a minute for large documents)\n")
        
        self.vector_store = FAISS.from_documents(
            self.documents,
            self.embeddings
        )
        
        # Create retriever
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}  # Retrieve top 4 most relevant chunks
        )
        
        print("✓ Vector store created successfully\n")
    
    def _create_qa_chain(self) -> None:
        """Create the QA chain with custom prompt."""
        
        # Custom prompt that enforces strict context usage
        prompt_template = """You are a reliable document analysis assistant.
You answer questions STRICTLY using ONLY the provided document context.
The context may contain formatting noise from OCR or processing.

IMPORTANT RULES:
- Use ONLY the information present in the context
- Do NOT use outside knowledge
- Do NOT guess or hallucinate
- If the answer is not explicitly stated in the context, respond with:
  "The information is not available in the provided documents."
- When answering, cite the source document and page/section if available

{context}

Question: {question}

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        if self.llm:
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": PROMPT}
            )
    
    def query(self, question: str, verbose: bool = True) -> dict:
        """
        Answer a question using document context.
        
        Args:
            question: Question to answer
            verbose: Whether to show retrieved documents
            
        Returns:
            Dictionary with answer and sources
        """
        if self.qa_chain is None:
            self._create_qa_chain()
        
        if not self.qa_chain:
            # Fallback: use basic retrieval
            return self._fallback_query(question)
        
        # Get answer with sources
        result = self.qa_chain({"query": question})
        
        response = {
            "question": question,
            "answer": result["result"],
            "sources": []
        }
        
        # Extract and format sources
        if "source_documents" in result:
            seen_sources = set()
            for doc in result["source_documents"]:
                source = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "N/A")
                
                source_key = (source, page)
                if source_key not in seen_sources:
                    response["sources"].append({
                        "document": source,
                        "page": page,
                        "content_preview": doc.page_content[:200] + "..."
                    })
                    seen_sources.add(source_key)
        
        if verbose:
            self._print_result(response)
        
        return response
    
    def _fallback_query(self, question: str) -> dict:
        """Fallback query using just retrieval (no LLM)."""
        # Retrieve relevant chunks
        docs = self.retriever.get_relevant_documents(question)
        
        response = {
            "question": question,
            "answer": "Retrieved relevant sections from your documents:\n\n" + 
                     "\n---\n".join([d.page_content[:500] for d in docs[:3]]),
            "sources": []
        }
        
        seen_sources = set()
        for doc in docs:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "N/A")
            
            source_key = (source, page)
            if source_key not in seen_sources:
                response["sources"].append({
                    "document": source,
                    "page": page,
                    "content_preview": doc.page_content[:200] + "..."
                })
                seen_sources.add(source_key)
        
        self._print_result(response)
        return response
    
    def _print_result(self, result: dict) -> None:
        """Pretty print query result."""
        print("\n" + "="*80)
        print(f"Q: {result['question']}")
        print("-"*80)
        print(f"A: {result['answer']}")
        
        if result['sources']:
            print("\nSources:")
            for source in result['sources']:
                print(f"  • {source['document']} (Page {source['page']})")
        print("="*80 + "\n")
    
    def save_vector_store(self, path: str) -> None:
        """Save vector store to disk."""
        if self.vector_store is None:
            raise ValueError("Vector store not built. Call build_vector_store() first.")
        
        self.vector_store.save_local(path)
        print(f"✓ Vector store saved to {path}")
    
    def load_vector_store(self, path: str) -> None:
        """Load vector store from disk."""
        self.vector_store = FAISS.load_local(
            path,
            self.embeddings
        )
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        print(f"✓ Vector store loaded from {path}")


def main():
    """Example usage of FREE RAG assistant."""
    
    print("\n" + "="*80)
    print("FREE RAG DOCUMENT ASSISTANT")
    print("(No API keys needed - uses free models)")
    print("="*80 + "\n")
    
    # Initialize assistant
    try:
        assistant = RAGDocumentAssistant(use_ollama=True)
    except Exception as e:
        print(f"Error initializing assistant: {e}")
        print("\nYou have two options:")
        print("1. Install Ollama: https://ollama.ai")
        print("2. Install required packages: pip install sentence-transformers")
        return
    
    # Look for documents in 'documents' folder
    docs_folder = Path("documents")
    
    if not docs_folder.exists():
        print("\nNo 'documents' folder found.")
        print("Please create a 'documents' folder and add PDF or TXT files to it.")
        print("\nExample:")
        print("  mkdir documents")
        print("  # Copy your PDF/TXT files into documents/ folder")
        print("  python rag_assistant_free.py")
        return
    
    # Find all PDF and TXT files
    pdf_files = list(docs_folder.glob("*.pdf"))
    txt_files = list(docs_folder.glob("*.txt"))
    all_files = pdf_files + txt_files
    
    if not all_files:
        print(f"\nNo PDF or TXT files found in {docs_folder}/")
        print("Add some documents and try again.")
        return
    
    # Load and process documents
    file_paths = [str(f) for f in all_files]
    assistant.load_documents(file_paths)
    assistant.build_vector_store()
    
    # Interactive mode
    print("="*80)
    print("RAG ASSISTANT READY")
    print("="*80)
    print("Type your questions below (or 'quit' to exit):\n")
    
    while True:
        try:
            user_question = input("Your question: ").strip()
            
            if user_question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_question:
                print("Please enter a question.\n")
                continue
            
            print("\nProcessing...")
            assistant.query(user_question)
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
