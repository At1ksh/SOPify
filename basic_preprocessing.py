import whisperx 
import torch 
import json 
import subprocess 
import os 
from pathlib import Path 


BASE_DIR = Path(__file__).resolve().parent
PARENT_DIR = BASE_DIR.parent


AUDIO_FOLDER = PARENT_DIR / "extracted_audio"
AUDIO_FOLDER.mkdir(parents=True, exist_ok=True)

JSON_FOLDER = PARENT_DIR / "json_output"
JSON_FOLDER.mkdir(parents=True, exist_ok=True)


VIDEO_PATH = str(PARENT_DIR / "Input_Videos" / "Marathi_Jenga_blocks.mp4")
AUDIO_PATH = str(AUDIO_FOLDER / "extracted_audio.wav")
OUTPUT_JSON = str(JSON_FOLDER / "output.json")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {DEVICE}")

BATCH_SIZE = 16
MODEL_NAME = "medium"

def extract_audio(video_path, audio_path):
    command = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-ac", "1",
        "-ar", "16000",
        audio_path 
    ]
    subprocess.run(command, check=True)
    

# def transcribe_with_whisperx(audio_path, task="transcribe"):
#     model = whisperx.load_model(MODEL_NAME, device=DEVICE)
#     audio = whisperx.load_audio(audio_path)
#     result = model.transcribe(audio, batch_size=BATCH_SIZE, task=task)  
    
#     detected_language = result["language"]
    
#     model_a, metadata = whisperx.load_align_model(
#         language_code = detected_language, 
#         device = DEVICE 
#     )
    
#     result_aligned = whisperx.align(
#         result["segments"],
#         model_a,
#         metadata,
#         audio,
#         device = DEVICE
#     )
    
#     result_aligned["language"] = detected_language
#     return result_aligned

def transcribe_with_whisperx(audio_path, task="transcribe"):
    model = whisperx.load_model(MODEL_NAME, device=DEVICE)
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=BATCH_SIZE, task=task)
    
    detected_language = result["language"]
    
    try:
        # Try to load the alignment model
        model_a, metadata = whisperx.load_align_model(
            language_code=detected_language,
            device=DEVICE
        )
        
        # Try to align
        result_aligned = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,  
            device=DEVICE
        )
        # If successful, add language and return aligned version
        result_aligned["language"] = detected_language
        return result_aligned

    except ValueError:
        print(f"Warning: No alignment model found for '{detected_language}'. Returning unaligned transcription.")
        # Return the original result if alignment isn't supported for this language
        return result
    
def build_output_json(native_result, english_result, video_path):
    output ={
        "metadata":{
            "video_path": video_path,
            "language_detected": native_result["language"],
            "model_used": MODEL_NAME,
        },
        "native_transcription": native_result, 
        "english_transcription": english_result
    }
    
    return output 

def main(): 
    # 1. Check if the INPUT VIDEO exists
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video file not found at {VIDEO_PATH}. Check your 'Input_Videos' folder!")

    # 2. Extract the audio (This creates the file)
    print(f"Extracting audio from: {os.path.basename(VIDEO_PATH)}...")
    extract_audio(VIDEO_PATH, AUDIO_PATH)
    
    # 3. Double check extraction worked before AI starts
    if not os.path.exists(AUDIO_PATH):
        raise RuntimeError("FFmpeg failed to create the audio file.")

    print("Running native transcription...")
    native_result = transcribe_with_whisperx(AUDIO_PATH, task="transcribe") 
    
    print("Running English transcription...")
    english_result = transcribe_with_whisperx(AUDIO_PATH, task="translate") 
    
    print("Building output JSON...")
    output_json = build_output_json(native_result, english_result, VIDEO_PATH)  
    
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output_json, f, indent=4)
        
    print(f"Stage 1 Completed Successfully. Output saved to: {OUTPUT_JSON}")
    
if __name__ == "__main__":
    main()