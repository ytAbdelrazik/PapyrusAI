import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langchain_community.chat_models import ChatOllama
# For image classification
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
import numpy as np
from st_audiorec import st_audiorec
import whisper
import tempfile
import streamlit as st # Import Streamlit
from PIL import Image # For handling image files in Streamlit
# Removed: import io # Not needed without speech_recognition/whisper
# Removed: import base64 # Not needed without speech_recognition/whisper

# --- Configuration ---
CHROMA_DB_PATH = "/Users/youssefabdelrazik/egyptian_rag_project/venv/chroma_db_egyptian_history"
collection_name = "egyptian_history_collection"

# --- CNN Model Configuration ---
CNN_MODEL_PATH = "/Users/youssefabdelrazik/egyptian_rag_project/historic_mobilenetv2.h5"
CNN_CLASS_NAMES = ['akhenaten', 'cleopatra', 'djoser', 'hatshepsut', 'khafra', 'khufu', 'menkaure', 'nefertiti', 'pyramid_djoser', 'pyramid_khafra', 'pyramid_khufu', 'pyramid_menkaure', 'ramses_ii', 'seti_i', 'sphinx_giza', 'temple_abu_simbel', 'temple_edfu', 'temple_karnak', 'temple_kom_ombo', 'temple_luxor', 'temple_philae', 'temple_valley_kings', 'thutmose_iii', 'tiye', 'tutankhamun']
CNN_TARGET_SIZE = (224, 224) # Match the input size your CNN expects

# --- Load Environment Variables ---
load_dotenv()
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY') # It's better to load from .env

# Removed: WHISPER_MODEL_NAME configuration


@st.cache_resource
def load_embedding_model():
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        return embedding_model
    except ImportError:
        if GOOGLE_API_KEY:
            embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
            return embedding_model
        else:
            st.error("Error: GOOGLE_API_KEY not found. Cannot initialize GoogleGenerativeAIEmbeddings.")
            return None

@st.cache_resource
def load_chroma_vectorstore():
    embedding_model_instance = load_embedding_model()
    if embedding_model_instance is None:
        return None
    try:
        vectorstore = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embedding_model_instance,
            collection_name=collection_name
        )
        return vectorstore
    except Exception as e:
        st.error(f"Error loading ChromaDB: {e}")
        st.error("Please ensure you have run rag_builder.py successfully to create the database.")
        return None

@st.cache_resource
def load_llm():
    try:
        llm = ChatOllama(model="gemma:7b", temperature=0.7)
        return llm
    except Exception as e:
        st.error(f"Error initializing Ollama LLM: {e}")
        st.error("Please ensure Ollama is running and the selected model (e.g., 'gemma:7b') is downloaded (run 'ollama run gemma:7b' in terminal).")
        return None

@st.cache_resource
def load_cnn_model():
    try:
        if os.path.exists(CNN_MODEL_PATH):
            model = load_model(CNN_MODEL_PATH)
            return model
        else:
            return None
    except Exception as e:
        st.error(f"Error loading CNN model: {e}. Image classification will be unavailable.")
        return None

# Removed: load_whisper_model function
# Removed: speech_to_text function


def classify_image(img_file, cnn_model_instance):
    """
    Classifies an image using the pre-loaded CNN model.
    Takes a Streamlit UploadedFile object.
    Returns the predicted class label and confidence.
    """
    if cnn_model_instance is None:
        return "Image Classifier Not Loaded", 0.0

    try:
        img = Image.open(img_file).convert("RGB")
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
@st.cache_resource
def load_whisper_model():
    try:
        return whisper.load_model("base")  # Use "small" or "medium" for higher quality
    except Exception as e:
        st.error(f"Error loading Whisper model: {e}")
        return None

def get_conversational_chain(llm_model, vector_store, memory_instance):
    template = """You are a knowledgeable historian and storyteller. Your role is to answer historical questions clearly and accurately using the information provided in the context below. Present the facts in a compelling and narrative style, but do not make up information that is not supported by the context.you can use dates provided,You must answer the question strictly based on the provided context.
    Do not use prior knowledge or assumptions.
    If the answer is not in the context, say "I don't know from the documents.

    If the user's question is a follow-up, use the chat history to provide continuity.

    Always base your answers on the given context. If the answer is not found in the context, admit it gracefully.

    Chat History:
    {chat_history}

    Context (retrieved documents):
    {context}

    User Question:
    {question}

    Answer (in narrative form):"""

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
st.set_page_config(page_title="Historical Storyteller", page_icon="📚")
st.title("📚 Historical Storyteller ")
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
embedding_model = load_embedding_model()
vectorstore = load_chroma_vectorstore()
llm = load_llm()
cnn_model_instance = load_cnn_model()
# Removed: whisper_model = load_whisper_model(WHISPER_MODEL_NAME) # Load Whisper

# Ensure all core components loaded
if vectorstore and llm: # Removed Whisper model check
    qa_chain = get_conversational_chain(llm, vectorstore, st.session_state.memory)
else:
    st.error("One or more core components (VectorDB, LLM) failed to load. Please check configurations and console for errors.")
    st.stop()


# Display chat messages from history on app rerun
for idx, message in enumerate(st.session_state.messages):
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
                if label != "Classification Error" and conf >0.2:
                    generated_query = f"Tell me about {label}."
                    st.session_state.messages.append({"role": "user", "content": f"_(Image: {uploaded_file.name}, classified as {label})_"})
                    st.session_state.messages.append({"role": "user", "content": generated_query})
                    with st.chat_message("user"):
                        st.markdown(f"_(Image uploaded, classified as {label})_")

                    with st.spinner("Generating story..."):
                        response = qa_chain.invoke({"question": generated_query})
                        assistant_response = response["answer"]

                        message_content = {"role": "assistant", "content": assistant_response}
                        st.session_state.messages.append(message_content)

                        with st.chat_message("assistant"):
                            st.markdown(assistant_response)
                            if response["source_documents"]:
                                st.markdown("**Sources Used:**")
                                for i, doc in enumerate(response["source_documents"]):
                                    st.markdown(f"- Source {i+1}: {doc.metadata.get('source', 'Unknown Source')}")
                else:
                    st.info("Image classification was not confident. Please provide a clear text query.")
                    if not st.session_state.messages or st.session_state.messages[-1]["role"] != "user":
                         st.session_state.messages.append({"role": "user", "content": f"_(Image uploaded)_"})
                         st.session_state.messages.append({"role": "assistant", "content": "I couldn't confidently identify the image. Please provide a text question."})
                         with st.chat_message("user"):
                             st.markdown(f"_(Image uploaded)_")
                         with st.chat_message("assistant"):
                             st.markdown("I couldn't confidently identify the image. Please provide a text question.")
        else:
            st.warning("Image classifier not loaded. Cannot process image.")



# --- Audio Recording + Whisper Transcription ---
from streamlit_webrtc import webrtc_streamer, AudioProcessorBase
import av
import queue

audio_queue = queue.Queue()

class AudioRecorder(AudioProcessorBase):
    def __init__(self) -> None:
        self.buffer = b""

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        audio = frame.to_ndarray().tobytes()
        audio_queue.put(audio)
        return frame

st.subheader("🎙️ Record Your Question")

ctx = webrtc_streamer(
    key="audio",
    mode="sendonly",
    in_audio=True,
    audio_processor_factory=AudioRecorder,
    media_stream_constraints={"audio": True, "video": False},
)

if ctx.state.playing:
    if st.button("🔴 Stop & Transcribe"):
        # Save audio to file
        import soundfile as sf
        import numpy as np
        import tempfile

        audio_data = b"".join(list(audio_queue.queue))
        if audio_data:
            tmp_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
            sf.write(tmp_path, np.frombuffer(audio_data, dtype=np.int16), 48000, subtype='PCM_16')


            whisper_model = load_whisper_model()
            with st.spinner("Transcribing..."):
                result = whisper_model.transcribe(tmp_path)
                transcribed_text = result["text"]

            st.success("📝 Transcribed Text:")
            st.write(transcribed_text)

            st.session_state.messages.append({"role": "user", "content": transcribed_text})
            with st.chat_message("user"):
                st.markdown(transcribed_text)

            with st.spinner("Generating answer..."):
                response = qa_chain.invoke({"question": transcribed_text})
                assistant_response = response["answer"]
                st.session_state.messages.append({"role": "assistant", "content": assistant_response})

                with st.chat_message("assistant"):
                    st.markdown(assistant_response)
        else:
            st.warning("No audio was captured.")

st.subheader("🎙️ Record Your Question")
from streamlit_webrtc import webrtc_streamer, AudioProcessorBase
import av
import queue

audio_queue = queue.Queue()

class AudioRecorder(AudioProcessorBase):
    def __init__(self) -> None:
        self.buffer = b""

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        audio = frame.to_ndarray().tobytes()
        audio_queue.put(audio)
        return frame
ctx = webrtc_streamer(
    key="audio",
    mode="sendonly",
    audio_processor_factory=AudioRecorder,
    media_stream_constraints={"audio": True, "video": False},
)

if ctx.state.playing:
    if st.button("🔴 Stop & Transcribe"):
        import soundfile as sf
        import numpy as np
        import tempfile

        audio_data = b"".join(list(audio_queue.queue))
        if audio_data:
            tmp_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
            sf.write(tmp_path, np.frombuffer(audio_data, dtype=np.int16), 48000, subtype='PCM_16')

            whisper_model = load_whisper_model()
            with st.spinner("Transcribing..."):
                result = whisper_model.transcribe(tmp_path)
                transcribed_text = result["text"]

            st.success("📝 Transcribed Text:")
            st.write(transcribed_text)

            st.session_state.messages.append({"role": "user", "content": transcribed_text})
            with st.chat_message("user"):
                st.markdown(transcribed_text)

            with st.spinner("Generating answer..."):
                response = qa_chain.invoke({"question": transcribed_text})
                assistant_response = response["answer"]
                st.session_state.messages.append({"role": "assistant", "content": assistant_response})

                with st.chat_message("assistant"):
                    st.markdown(assistant_response)
        else:
            st.warning("No audio was captured.")


# --- Chat Input (Text) ---
if prompt := st.chat_input("Ask a question about history..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.spinner("Generating ..."):
        try:
            response = qa_chain.invoke({"question": prompt})
            assistant_response = response["answer"]
            source_documents = response["source_documents"]

            message_content = {"role": "assistant", "content": assistant_response}
            st.session_state.messages.append(message_content)

            with st.chat_message("assistant"):
                st.markdown(assistant_response)
               # if source_documents: # This block was commented out, leaving it as is.
                   # st.markdown("**Sources Used:**")
                    #for i, doc in enumerate(source_documents):
                        #st.markdown(f"- Source {i+1}: {doc.metadata.get('source', 'Unknown Source')}")
        except Exception as e:
            st.error(f"An error occurred: {e}")
            st.session_state.messages.append({"role": "assistant", "content": "I apologize, but an error occurred while processing your request."})


# --- Reset Conversation Button ---
if st.button("Start New Conversation"):
    st.session_state.messages = []
    st.session_state.memory.clear()
    st.rerun()