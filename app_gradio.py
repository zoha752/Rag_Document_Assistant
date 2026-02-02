"""
RAG Document Assistant - Beautiful Gradio Interface
A cute, professional web UI for document Q&A
"""

import gradio as gr
import os
from pathlib import Path
from typing import List, Tuple
import time

# Import the RAG assistant
from rag_assistant_free import RAGDocumentAssistant

# Global assistant instance
assistant = None
uploaded_files = []

def initialize_assistant():
    """Initialize the RAG assistant on startup."""
    global assistant
    try:
        assistant = RAGDocumentAssistant(use_ollama=True)
        return "✅ RAG Assistant Initialized Successfully!"
    except Exception as e:
        return f"❌ Error initializing assistant: {str(e)}\n\nMake sure Ollama is running: ollama serve"

def upload_documents(files: List) -> str:
    """Handle document uploads."""
    global assistant, uploaded_files
    
    if not files:
        return "❌ No files selected"
    
    try:
        # Create documents folder
        Path("documents").mkdir(exist_ok=True)
        
        # Save uploaded files
        file_paths = []
        for file in files:
            # Get file path
            file_path = file.name if hasattr(file, 'name') else str(file)
            
            # Copy to documents folder
            dest_path = f"documents/{Path(file_path).name}"
            
            # Read and save
            if hasattr(file, 'read'):
                with open(dest_path, 'wb') as f:
                    f.write(file.read())
            else:
                # If it's already a path
                import shutil
                shutil.copy(file_path, dest_path)
            
            file_paths.append(dest_path)
            uploaded_files.append(Path(dest_path).name)
        
        # Load documents
        if not assistant:
            assistant = RAGDocumentAssistant(use_ollama=True)
        
        assistant.load_documents(file_paths)
        assistant.build_vector_store()
        
        file_list = "\n".join([f"📄 {f}" for f in uploaded_files])
        return f"""✅ Successfully Processed {len(uploaded_files)} Document(s)!

Uploaded Files:
{file_list}

You can now ask questions about your documents!"""
    
    except Exception as e:
        return f"❌ Error processing documents:\n{str(e)}"

def answer_question(question: str, chat_history: List[Tuple[str, str]] = None) -> Tuple[str, List[Tuple[str, str]]]:
    """Answer a question using the RAG assistant."""
    global assistant
    
    if chat_history is None:
        chat_history = []
    
    if not question or not question.strip():
        return "", chat_history
    
    if not assistant or not assistant.vector_store:
        return "❌ Please upload documents first!", chat_history
    
    try:
        # Get answer
        result = assistant.query(question.strip(), verbose=False)
        
        # Format answer with sources
        answer = result['answer']
        
        if result['sources']:
            answer += "\n\n📚 **Sources:**\n"
            for source in result['sources']:
                answer += f"• {source['document']} (Page {source['page']})\n"
        
        # Add to chat history
        chat_history.append((question, answer))
        
        return "", chat_history  # Clear input, update history
    
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        chat_history.append((question, error_msg))
        return "", chat_history

def clear_all():
    """Clear all documents and reset."""
    global assistant, uploaded_files
    
    try:
        # Clear documents folder
        import shutil
        docs_path = Path("documents")
        if docs_path.exists():
            shutil.rmtree(docs_path)
        
        # Reset assistant
        uploaded_files = []
        assistant = None
        
        return "🗑️ All documents cleared! Ready for new uploads."
    except Exception as e:
        return f"Error clearing documents: {str(e)}"

# Custom CSS for beautiful UI
custom_css = """
.container {
    max-width: 1000px;
    margin: 0 auto;
}

.header {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 30px;
    border-radius: 10px;
    margin-bottom: 30px;
}

.header h1 {
    margin: 0;
    font-size: 32px;
}

.header p {
    margin: 10px 0 0 0;
    opacity: 0.9;
}

.upload-area {
    border: 2px dashed #667eea;
    border-radius: 10px;
    padding: 20px;
    background: #f8f9ff;
}

.chat-container {
    border-radius: 10px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
}

.chatbot-container {
    height: 500px;
}

.message-user {
    background: #667eea;
    color: white;
    padding: 12px 16px;
    border-radius: 10px;
    margin: 8px 0;
}

.message-assistant {
    background: #f0f2ff;
    color: #333;
    padding: 12px 16px;
    border-radius: 10px;
    margin: 8px 0;
    border-left: 4px solid #667eea;
}

.button-primary {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    padding: 10px 20px;
    border-radius: 8px;
    cursor: pointer;
    font-weight: 600;
}

.button-danger {
    background: #ef5350;
    color: white;
    border: none;
    padding: 10px 20px;
    border-radius: 8px;
    cursor: pointer;
    font-weight: 600;
}

.status-box {
    padding: 15px;
    border-radius: 8px;
    margin: 15px 0;
    font-weight: 500;
}

.status-success {
    background: #c8e6c9;
    color: #2e7d32;
    border: 1px solid #81c784;
}

.status-error {
    background: #ffcdd2;
    color: #c62828;
    border: 1px solid #ef5350;
}
"""

def create_demo():
    """Create the Gradio interface."""
    
    with gr.Blocks(title="RAG Document Assistant", css=custom_css, theme=gr.themes.Soft()) as demo:
        
        # Header
        with gr.Group(elem_classes="header"):
            gr.Markdown("# 📄 RAG Document Assistant")
            gr.Markdown("Ask questions about your documents. Powered by AI.")
        
        # Main content
        with gr.Group(elem_classes="container"):
            
            # Status
            status_output = gr.Markdown("🚀 Ready to process documents!", elem_classes="status-box status-success")
            
            # Tabs
            with gr.Tabs():
                
                # Upload Tab
                with gr.Tab("📤 Upload Documents", id="upload"):
                    with gr.Group(elem_classes="upload-area"):
                        gr.Markdown("### Upload your PDF or TXT files")
                        file_upload = gr.File(
                            label="Select Files",
                            file_count="multiple",
                            file_types=[".pdf", ".txt"],
                            type="filepath"
                        )
                    
                    upload_btn = gr.Button("🔄 Process Documents", variant="primary", size="lg", scale=2)
                    upload_output = gr.Markdown("")
                    
                    upload_btn.click(
                        fn=upload_documents,
                        inputs=file_upload,
                        outputs=upload_output
                    )
                
                # Chat Tab
                with gr.Tab("💬 Ask Questions", id="chat"):
                    gr.Markdown("### Chat with your documents")
                    
                    # Chatbot
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=500,
                        show_copy_button=True,
                        elem_classes="chat-container"
                    )
                    
                    # Input area
                    with gr.Row():
                        question_input = gr.Textbox(
                            placeholder="Ask a question about your documents...",
                            lines=2,
                            scale=4,
                            interactive=True
                        )
                        submit_btn = gr.Button("Ask", variant="primary", size="lg", scale=1)
                    
                    # Submit event
                    submit_btn.click(
                        fn=answer_question,
                        inputs=[question_input, chatbot],
                        outputs=[question_input, chatbot]
                    )
                    
                    # Enter key
                    question_input.submit(
                        fn=answer_question,
                        inputs=[question_input, chatbot],
                        outputs=[question_input, chatbot]
                    )
                
                # Settings Tab
                with gr.Tab("⚙️ Settings", id="settings"):
                    gr.Markdown("### Settings & Controls")
                    
                    with gr.Group():
                        gr.Markdown("#### Document Management")
                        clear_btn = gr.Button("🗑️ Clear All Documents", variant="stop", size="lg", scale=2)
                        clear_output = gr.Markdown("")
                        
                        clear_btn.click(
                            fn=clear_all,
                            outputs=clear_output
                        )
                    
                    with gr.Group():
                        gr.Markdown("#### System Info")
                        gr.Markdown("""
                        **Model:** Mistral (via Ollama)  
                        **Embeddings:** HuggingFace (sentence-transformers)  
                        **Vector DB:** FAISS  
                        **Framework:** LangChain + Gradio  
                        
                        **No API Keys Required** ✅  
                        **Works Offline** ✅  
                        **Completely Free** ✅
                        """)
                
                # Help Tab
                with gr.Tab("❓ Help", id="help"):
                    gr.Markdown("""
                    ## How to Use
                    
                    1. **Upload Documents**
                       - Go to the "Upload Documents" tab
                       - Click to select PDF or TXT files
                       - Click "Process Documents"
                       - Wait for confirmation
                    
                    2. **Ask Questions**
                       - Go to the "Ask Questions" tab
                       - Type your question
                       - Press Enter or click "Ask"
                       - Get answers with sources
                    
                    3. **Ask Anything**
                       - Questions about content
                       - Summaries
                       - Specific information lookup
                       - Multi-document queries
                    
                    ## Features
                    
                    ✅ **No API Keys** - Completely free  
                    ✅ **Source Attribution** - Know where answers come from  
                    ✅ **Fast** - Instant answers  
                    ✅ **Accurate** - Grounded in documents  
                    ✅ **No Hallucination** - Only uses document context  
                    
                    ## Supported Formats
                    
                    - **PDF** (.pdf)
                    - **Text** (.txt)
                    - **Large Documents** - Up to 100+ pages
                    
                    ## Support
                    
                    For issues or questions, check the system logs or restart the application.
                    """)
    
    return demo

# Create and launch
if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 RAG Document Assistant - Gradio Interface")
    print("="*80)
    print("\nInitializing...\n")
    
    # Initialize assistant
    init_msg = initialize_assistant()
    print(init_msg)
    
    # Create interface
    print("\nLaunching Gradio interface...\n")
    demo = create_demo()
    
    # Launch
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,  # Set to True to get a public link
        show_error=True
    )
