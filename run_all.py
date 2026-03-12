import subprocess
import json
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REGISTRY_PATH = BASE_DIR / "File_IDs" / "file_registry.json"

def run_pipeline():

    with open(REGISTRY_PATH, "r") as f:
        registry = json.load(f)

    print("\n--- Available Files ---")
    for fid, fname in registry.items():
        print(f"[{fid}]: {fname}")

    choice = input("\nEnter file number to run full pipeline: ").strip()
    
    if choice not in registry:
        print("Invalid ID. Exiting.")
        return

    scripts = [
        "basic_preprocessing.py",
        "silero_vad_overlay.py",
        "speech_chunk_word_alignment.py",
        "sentence_framgentation.py"
    ]

    print(f"\n🚀 Starting Pipeline for: {registry[choice]}")
    print("="*50)

    stats = []
    total_start_time = time.time()

    for script in scripts:
        print(f"\n▶️ EXECUTING: {script}")
        script_start = time.time()

        process = subprocess.Popen(
            ["python3", script],
            stdin=subprocess.PIPE,
            text=True
        )
        process.communicate(input=f"{choice}\n")

        duration = time.time() - script_start
        
        if process.returncode == 0:
            stats.append((script, duration, "Success"))
        else:
            stats.append((script, duration, "Failed"))
            print(f"\nTerminating pipeline due to error in {script}")
            break

    total_duration = time.time() - total_start_time

    print("\n" + "="*50)
    print(f"PIPELINE SUMMARY FOR: {registry[choice]}")
    print("="*50)
    print(f"{'Script Name':<30} | {'Time':<10} | {'Status'}")
    print("-" * 50)
    
    for name, duration, status in stats:
        print(f"{name:<30} | {duration:>7.2f}s | {status}")
    
    print("-" * 50)
    print(f"{'TOTAL EXECUTION TIME':<30} | {total_duration:>7.2f}s")
    print("="*50 + "\n")

if __name__ == "__main__":
    run_pipeline()