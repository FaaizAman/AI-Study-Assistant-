# 🤖 AI-Powered Study Assistant & Document Q&A

A web application that lets you chat with your documents. Upload your study materials, lecture notes, or any PDF, DOCX, or TXT file, and get instant AI-powered answers based on the content.

This project uses a Retrieval-Augmented Generation (RAG) pipeline to deliver accurate, context-aware responses, making it perfect for students, researchers, and professionals.

## ✨ Features

**📂 Chat with Multiple Documents** – Upload .pdf, .docx, and .txt files.

**🎯 Context-Aware Answers** – Uses RAG to ensure responses are grounded in your documents.

**✅ Source Verification** – Displays specific text chunks used for generating answers.

**⚡ Flexible LLM Support** – Works with Groq (Llama 3.1) for fast/free responses and OpenAI GPT-3.5 for advanced reasoning.

**🎨 Intuitive UI** – A clean, minimal web interface built with Streamlit.


## 🛠️ Tech Stack

**Backend:** Python

**AI Framework:** LangChain

**Web Framework:** Streamlit

**LLM Providers:** Groq (Llama 3.1), OpenAI (GPT-3.5)

**Embeddings:** Sentence-Transformers (all-MiniLM-L6-v2)

**Vector Store:** ChromaDB

## ⚙️ Setup & Installation

Follow these steps to set up and run the project locally.

**1️⃣ Clone the Repository**
git clone (https://github.com/FaaizAman/AI-Study-Assistant-.git)

cd your-repository-name

**2️⃣ Create a Virtual Environment**

It’s recommended to use a virtual environment.

**Windows:**

python -m venv venv
.\venv\Scripts\activate


**macOS / Linux:**

python3 -m venv venv
source venv/bin/activate

**3️⃣ Install Dependencies**
pip install -r requirements.txt

**4️⃣ Set Up API Keys**

Create a .env file in the root directory:

**The app will try OpenAI first, then Groq.**

OPENAI_API_KEY="-..."
GROQ_API_KEY="-..."

**5️⃣ Run the Application**
streamlit run main.py


## 📸 Screenshots

<img width="1920" height="1030" alt="1" src="https://github.com/user-attachments/assets/d11f52bf-7822-4ee2-9aed-cfe948f53524" />
<img width="1920" height="1030" alt="2" src="https://github.com/user-attachments/assets/2b0ebf3d-7c01-4bf0-9a17-d52f7620d281" />
<img width="1920" height="1030" alt="3" src="https://github.com/user-attachments/assets/18f77722-66b1-4423-a95e-e6c93739856b" />
<img width="1920" height="1030" alt="4" src="https://github.com/user-attachments/assets/5cd5cf62-6f82-4bd4-897a-c4c4b54a2c24" />
