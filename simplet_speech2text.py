import torch
from transformers import pipeline
import gradio as gr


def transcript_audio(audio_file):
    pipe = pipeline(
        task="automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30,
    )
    #generate text transcript of whisped model output
    result = pipe(audio_file, batch_size=8)["text"]

    print(result)

    return result

audio_input = gr.Audio(sources="upload", type="filepath")
output_text = gr.Textbox()

iface = gr.Interface(
        fn=transcript_audio,
        inputs=audio_input,
        outputs=output_text,
        title="Audio Transcription App",
        description="Upload the audio file"
        )

iface.launch(server_name="0.0.0.0",server_port=7860)