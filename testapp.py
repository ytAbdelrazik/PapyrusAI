import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate

# For image classification
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
import numpy as np
import streamlit as st # Import Streamlit
from PIL import Image # For handling image files in Streamlit

# --- Configuration ---
CHROMA_DB_PATH = "/Users/youssefabdelrazik/egyptian_rag_project/venv/chroma_db_egyptian_history"
collection_name = "egyptian_history_collection"

# --- CNN Model Configuration ---
CNN_MODEL_PATH = "/Users/youssefabdelrazik/egyptian_rag_project/historic_mobilenetv2.h5"

CNN_CLASS_NAMES = ['akhenaten', 'cleopatra', 'djoser', 'hatshepsut', 'khafra', 'khufu', 'menkaure', 'nefertiti', 'pyramid_djoser', 'pyramid_khafra', 'pyramid_khufu', 'pyramid_menkaure', 'ramses_ii', 'seti_i', 'sphinx_giza', 'temple_abu_simbel', 'temple_edfu', 'temple_karnak', 'temple_kom_ombo', 'temple_luxor', 'temple_philae', 'temple_valley_kings', 'thutmose_iii', 'tiye', 'tutankhamun']

CNN_TARGET_SIZE = (224, 224) # Match the input size your CNN expects

# --- Load Environment Variables ---
load_dotenv()
GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY")

# --- Global Instances (Load once for efficiency) ---
@st.cache_resource
def load_embedding_model():
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        st.success("Using HuggingFace 'all-MiniLM-L6-v2' for embeddings.")
        return embedding_model
    except ImportError:
        if GOOGLE_API_KEY:
            embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
            st.success("Using GoogleGenerativeAIEmbeddings for embeddings.")
            return embedding_model
        else:
            st.error("Error: GOOGLE_API_KEY not found. Cannot initialize GoogleGenerativeAIEmbeddings.")
            return None

@st.cache_resource
def load_chroma_vectorstore(): # <<< REMOVED 'embedding_model' as a parameter
    # Call the cached embedding model loader directly here
    embedding_model_instance = load_embedding_model() # <<< CALL IT INSIDE THIS FUNCTION
    if embedding_model_instance is None: # <<< Use the local variable
        return None
    try:
        vectorstore = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embedding_model_instance, # <<< Use the local variable
            collection_name=collection_name
        )
        st.success("ChromaDB loaded successfully.")
        return vectorstore
    except Exception as e:
        st.error(f"Error loading ChromaDB: {e}")
        st.error("Please ensure you have run rag_builder.py successfully to create the database.")
        return None

@st.cache_resource
def load_llm():
    try:
        if not GOOGLE_API_KEY:
            st.error("GOOGLE_API_KEY not found. Please set it in your .env file.")
            return None
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.7, google_api_key=GOOGLE_API_KEY)
        st.success("Gemini Flash LLM initialized.")
        return llm
    except Exception as e:
        st.error(f"Error initializing Gemini Flash LLM: {e}")
        st.error("Please ensure your GOOGLE_API_KEY is correctly set and the API is enabled.")
        return None

@st.cache_resource
def load_cnn_model():
    try:
        if os.path.exists(CNN_MODEL_PATH):
            model = load_model(CNN_MODEL_PATH)
            st.success(f"CNN model loaded from {CNN_MODEL_PATH}.")
            return model
        else:
            st.warning(f"CNN model not found at {CNN_MODEL_PATH}. Image classification will be unavailable.")
            return None
    except Exception as e:
        st.error(f"Error loading CNN model: {e}. Image classification will be unavailable.")
        return None

def classify_image(img_file, cnn_model_instance):
    """
    Classifies an image using the pre-loaded CNN model.
    Takes a Streamlit UploadedFile object.
    Returns the predicted class label and confidence.
    """
    if cnn_model_instance is None:
        return "Image Classifier Not Loaded", 0.0

    try:
        img = Image.open(img_file).convert("RGB") # Open with PIL
        img = img.resize(CNN_TARGET_SIZE)
        img_array = keras_image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = cnn_model_instance.predict(img_array)
        predicted_class_index = np.argmax(predictions)
        predicted_class = CNN_CLASS_NAMES[predicted_class_index]
        confidence = float(np.max(predictions))

        return predicted_class, confidence
    except Exception as e:
        st.error(f"Error during image classification: {e}")
        return "Classification Error", 0.0

def get_conversational_chain(llm_model, vector_store, memory_instance):
    # --- Define a custom prompt template for storytelling ---
    template = """You are a knowledgeable and engaging historical storyteller, providing information in a captivating narrative style. When answering questions, always weave the facts into a compelling story, making the history come alive. Keep the tone informative yet enchanting, use dates if you have it.

    If the question is a follow-up, seamlessly integrate it into the ongoing narrative, using conversational context.
    If you encounter a slight typo, try your best to infer the correct word based on context.

    Chat History:
    {chat_history}

    Context: {context}

    Question: {question}

    Storytelling Answer:"""
    
    QA_CHAIN_PROMPT = PromptTemplate(
        input_variables=["chat_history", "context", "question"],
        template=template
    )

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm_model,
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        memory=memory_instance,
        combine_docs_chain_kwargs={"prompt": QA_CHAIN_PROMPT},
        return_source_documents=True,
    )
    return qa_chain

# --- Streamlit UI ---
st.set_page_config(page_title="Historical Storyteller Chatbot", page_icon="📚")
st.title("📚 Historical Storyteller Chatbot")
st.subheader("Ask me anything about history, or upload an image!")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

# Load models and chain
embedding_model = load_embedding_model() # This still loads the embedding model
vectorstore = load_chroma_vectorstore() # <<< NOW CALL WITHOUT A PARAMETER
llm = load_llm()
cnn_model_instance = load_cnn_model()

if vectorstore and llm:
    qa_chain = get_conversational_chain(llm, vectorstore, st.session_state.memory)
else:
    st.error("Core components (VectorDB or LLM) failed to load. Please check configurations.")
    st.stop() # Stop the app if essential components are missing

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Image Upload ---
uploaded_file = st.file_uploader("Upload an image (optional)", type=["jpg", "jpeg", "png"], key="image_uploader")

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", width=150)
    if st.button("Process Image"):
        if cnn_model_instance:
            with st.spinner("Classifying image..."):
                label, conf = classify_image(uploaded_file, cnn_model_instance)
                if label != "Classification Error" and conf > 0.6:
                    st.success(f"Image classified as '{label}' with {conf:.2%} confidence.")
                    generated_query = f"Tell me about {label}."
                    st.session_state.messages.append({"role": "user", "content": f"_(Image: {uploaded_file.name}, classified as {label})_"})
                    st.session_state.messages.append({"role": "user", "content": generated_query})
                    with st.chat_message("user"):
                        st.markdown(f"_(Image: {uploaded_file.name}, classified as {label})_")
                        st.markdown(generated_query)
                    
                    with st.spinner("Generating story..."):
                        response = qa_chain.invoke({"question": generated_query})
                        st.session_state.messages.append({"role": "assistant", "content": response["answer"]})
                        with st.chat_message("assistant"):
                            st.markdown(response["answer"])
                            if response["source_documents"]:
                                st.markdown("**Sources Used:**")
                                for i, doc in enumerate(response["source_documents"]):
                                    st.markdown(f"- Source {i+1}: {doc.metadata.get('source', 'Unknown Source')}")
                else:
                    st.warning(f"Could not confidently classify image (predicted '{label}' with {conf:.2%}). Please ask a question related to the image.")
        else:
            st.warning("Image classifier not loaded. Cannot process image.")


# --- Chat Input ---
if prompt := st.chat_input("Ask a question about history..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get response from RAG chain
    with st.spinner("Generating story..."):
        try:
            response = qa_chain.invoke({"question": prompt})
            assistant_response = response["answer"]
            source_documents = response["source_documents"]

            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": assistant_response})

            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                st.markdown(assistant_response)
                if source_documents:
                    st.markdown("**Sources Used:**")
                    for i, doc in enumerate(source_documents):
                        st.markdown(f"- Source {i+1}: {doc.metadata.get('source', 'Unknown Source')}")
        except Exception as e:
            st.error(f"An error occurred: {e}")
            st.session_state.messages.append({"role": "assistant", "content": "I apologize, but an error occurred while processing your request."})


# --- Reset Conversation Button ---
if st.button("Start New Conversation"):
    st.session_state.messages = []
    st.session_state.memory.clear()
    st.rerun() # Rerun the app to clear the chat display