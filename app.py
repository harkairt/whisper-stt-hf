import gradio as gr
import spaces
import torch
import os
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

# Model configuration
MODEL_ID = "openai/whisper-large-v3"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# API Key from HF Space secrets
API_KEY = os.environ.get("API_KEY", "")

# Lazy load model
pipe = None
model_loaded = False

def load_model():
    global pipe, model_loaded
    if pipe is None:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_ID,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True
        )
        model.to(device)
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=device,
        )
        model_loaded = True
    return pipe

def verify_api_key(api_key: str) -> bool:
    """Verify the provided API key."""
    if not API_KEY:
        return True  # No key configured = public access
    return api_key == API_KEY

@spaces.GPU(duration=120)  # Request GPU for up to 2 minutes
def transcribe(audio_path: str, language: str, api_key: str) -> dict:
    """Transcribe audio file to text."""
    # Verify API key
    if not verify_api_key(api_key):
        return {"error": "Invalid API key", "text": "", "success": False}

    if audio_path is None:
        return {"error": "No audio provided", "text": "", "success": False}

    try:
        pipe = load_model()
        result = pipe(
            audio_path,
            generate_kwargs={
                "language": language,
                "task": "transcribe",
            },
            return_timestamps=True,
        )
        return {
            "success": True,
            "text": result["text"],
            "chunks": result.get("chunks", []),
        }
    except Exception as e:
        return {"error": str(e), "text": "", "success": False}

def health_check(api_key: str) -> dict:
    """Health check endpoint for warm-up."""
    if not verify_api_key(api_key):
        return {"status": "error", "message": "Invalid API key"}

    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "model": MODEL_ID,
        "device": device,
    }

# Create Gradio Blocks for multiple endpoints
with gr.Blocks() as demo:
    gr.Markdown("# Vonno Transcription API")
    gr.Markdown("Hungarian speech-to-text using Whisper Large V3")

    with gr.Tab("Transcribe"):
        audio_input = gr.Audio(type="filepath", label="Audio File")
        language_input = gr.Dropdown(
            choices=["hungarian", "english", "german"],
            value="hungarian",
            label="Language"
        )
        api_key_input = gr.Textbox(label="API Key", type="password")
        transcribe_btn = gr.Button("Transcribe")
        output = gr.JSON(label="Result")

        transcribe_btn.click(
            fn=transcribe,
            inputs=[audio_input, language_input, api_key_input],
            outputs=output,
            api_name="transcribe"  # Creates /call/transcribe endpoint
        )

    with gr.Tab("Health"):
        health_api_key = gr.Textbox(label="API Key", type="password")
        health_btn = gr.Button("Check Health")
        health_output = gr.JSON(label="Status")

        health_btn.click(
            fn=health_check,
            inputs=[health_api_key],
            outputs=health_output,
            api_name="health"  # Creates /call/health endpoint
        )

if __name__ == "__main__":
    demo.launch()
