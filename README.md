# PapyrusAI

A multimodal RAG chatbot for exploring ancient Egyptian history — ask questions in natural language or upload an image of a pharaoh, pyramid, or temple to get a historically grounded narrative response.

## Features

- **Conversational Q&A** — Ask anything about ancient Egypt and get narrative, context-grounded answers powered by a local LLM (Gemma 7B via Ollama)
- **Image Recognition** — Upload a photo and the app classifies it using a fine-tuned MobileNetV2 CNN, then automatically queries the knowledge base about the identified subject
- **RAG Pipeline** — Answers are grounded in a ChromaDB vector store built from Egyptian history documents, not just LLM prior knowledge
- **Conversation Memory** — Maintains chat history across turns for follow-up questions
- **Source Attribution** — Displays source documents used to generate each answer

## Supported Image Classes

The image classifier can identify 25 ancient Egyptian subjects:

| Pharaohs | Pyramids | Temples & Landmarks |
|----------|----------|---------------------|
| Akhenaten | Pyramid of Djoser | Sphinx of Giza |
| Cleopatra | Pyramid of Khafra | Temple of Abu Simbel |
| Djoser | Pyramid of Khufu | Temple of Edfu |
| Hatshepsut | Pyramid of Menkaure | Temple of Karnak |
| Khafra | | Temple of Kom Ombo |
| Khufu | | Temple of Luxor |
| Menkaure | | Temple of Philae |
| Nefertiti | | Valley of the Kings |
| Ramses II | | |
| Seti I | | |
| Thutmose III | | |
| Tiye | | |
| Tutankhamun | | |

## Tech Stack

- **Frontend** — Streamlit
- **LLM** — Gemma 7B via Ollama (local, offline)
- **Embeddings** — `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace)
- **Vector Store** — ChromaDB
- **RAG Framework** — LangChain
- **Image Classifier** — MobileNetV2 (fine-tuned, TensorFlow/Keras)

## Setup

### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.com) installed and running

### 1. Clone the repository

```bash
git clone https://github.com/ytAbdelrazik/PapyrusAI.git
cd PapyrusAI
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_google_api_key_here
```

> The Google API key is only needed as a fallback for embeddings. The app defaults to HuggingFace embeddings which require no key.

### 5. Pull the LLM model

```bash
ollama pull gemma:7b
```

### 6. Build the vector database

```bash
python rag_builder.py
```

### 7. Run the app

```bash
streamlit run appq.py
```

## Usage

- **Text Q&A** — Type your question in the chat input (e.g. *"Who was Ramses II?"*, *"What was the purpose of the Valley of the Kings?"*)
- **Image input** — Upload a `.jpg` or `.png` image using the file uploader, then click **Process Image**. The app will classify the image and generate a narrative response about the identified subject.
- **Reset** — Click **Start New Conversation** to clear the chat history and start fresh.

## Project Structure

```
PapyrusAI/
├── appq.py                  # Main Streamlit application
├── rag_builder.py           # Script to build the ChromaDB vector store
├── historic_mobilenetv2.h5  # Fine-tuned CNN model weights
├── .env                     # API keys (not committed)
└── README.md
```
