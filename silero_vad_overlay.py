import torch 
import json 
import os 
from pathlib import Path 
from silero_vad import get_speech_timestamps, read_audio 

base_dir = Path(__file__).parent.parent
REGISTRY_PATH = base_dir/"File_IDs"/"file_registry.json"
def get_file_selection():
    with open(REGISTRY_PATH,"r") as f:
        registry = json.load(f)

    print("\n--- Available files ---" )
    for fid, fname in registry.items():
        print(f"[{fid}]:{fname}")

    choice = input("\n Enter file number:").strip()
    
    if choice not in registry:
        print("Invalid ID")
        exit()
    
    return registry[choice]

NAME = get_file_selection()
print(base_dir)
model_path = base_dir/"models"/"silero-vad"/"silero_vad.jit"
input_dir = base_dir/"extracted_audio"
output_dir = base_dir/"silero_output"
output_dir.mkdir(exist_ok=True)
model = torch.jit.load(model_path)
model.eval()

def process_audio(file_path):
    wav = read_audio(str(file_path), sampling_rate = 16000)

    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate= 16000,
        threshold = 0.8,
        return_seconds = True
    )
    
    return speech_timestamps

for audio_file in input_dir.glob(f"{NAME}_extracted_audio.wav"):
    print(f"Processing: {audio_file.name}")
    try:
        results = process_audio(audio_file)

        output_json = output_dir / f"{NAME}_extracted_silero.json"
        with open(output_json, 'w') as f:
            json.dump(results, f, indent = 2)
    
    except Exception as e:
        print(f"exceptioooon: {e}")

print("Fijiiish")