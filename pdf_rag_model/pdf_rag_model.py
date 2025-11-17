import os
from typing import List
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import tkinter as tk
from tkinter import filedialog
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

def select_pdf_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    file_path = filedialog.askopenfilename(
        title="Choose PDF file",
        filetypes=[
            ("PDF", "*.pdf"),
            ("All", "*.*")
        ],
        initialdir=os.getcwd()
    )

    root.destroy()
    return file_path if file_path else None

class PDFRAGSystem:
    def __init__(self, model_path: str = "Qwen/Qwen-7B-Chat"):
        print("Loading Model...")
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16 if self._device == "cuda" else torch.float32
        ).eval()

        print("Loading embedding Model...")

        self._embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
        )

        self._vectorstore = None
        print("Initialize complete")
    
    def load_pdf(self, pdf_path: str):
        print(f"Loading PDF: {pdf_path}")

        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        print(f"Total {len(documents)} Pages")

        splits = self._text_splitter.split_documents(documents)

        self._vectorstore = FAISS.from_documents(splits, self._embeddings)

    def save_vectorstore(self, save_path: str = "./vectorstore"):
        if self._vectorstore is None: raise ValueError("Vectorstore not found, please load PDF")
        self._vectorstore.save_local(save_path)

    def load_vectorstore(self, load_path: str = "./vectorstore"):
        self._vectorstore = FAISS.load_local(
            load_path,
            self._embeddings,
            allow_dangerous_deserialization=True
        )

    def retrieve_context(self, question: str, k: int = 3) -> List[Document]:
        if self._vectorstore is None: raise ValueError("Vectorstore not found, please load PDF")

        docs = self._vectorstore.similarity_search(question, k=k)
        return docs
    
    def generate_answer(self, question: str, context_docs: List[Document]) -> str:
        context = "\n\n".join([doc.page_content for doc in context_docs])

        # 構建 prompt
        prompt = f"""基於以下文檔內容，請回答問題。如果文檔中沒有相關資訊，請說明無法從文檔中找到答案。

文檔內容：
{context}

問題：{question}

答案："""
        
        response, _ = self._model.chat(
            self._tokenizer,
            prompt,
            history=None,
            max_length=2048,
            temperature=0.7,
            top_p=0.8,
        )

        return response
    
    def query(self, question: str, *, k: int = 3, verbose: bool = True) -> dict:
        if verbose:
            print(f"Question: {question}")
            print(f"Finding relative context")

        context_docs = self.retrieve_context(question, k=k)

        if verbose:
            print(f"Found {len(context_docs)} relative context")
            print("Generating Answer")

        answer = self.generate_answer(question, context_docs)

        if verbose:
            print(f"\nAnswer: {answer}\n")

        return {
            "question": question,
            "answer": answer,
            "context": [doc.page_content for doc in context_docs],
            "sources": [doc.metadata for doc in context_docs]
        }
    
def main():
    rag_system = PDFRAGSystem(model_path="Qwen/Qwen-7B-Chat")

    print("Choose PDF file")
    pdf_path = select_pdf_file()

    if not pdf_path:
        print("Path not selected")
        return
    
    print(f"Selected: {os.path.basename(pdf_path)}")

    rag_system.load_pdf(pdf_path)

    save_path = "./my_vectorstore"
    rag_system.save_vectorstore(save_path)

    print("RAG start")

    while True:
        question = input("Question: ").strip()

        if question.lower() == "exit":
            print("goodbye")
            break

        result = rag_system.query(question, k=3)

        

if __name__ == "__main__":
    main()