import json
import os
import re 
from pathlib import Path 


BASE_DIR = Path(__file__).resolve().parent
PARENT_DIR = BASE_DIR.parent 
REGISTRY_PATH = PARENT_DIR/"File_IDs"/"file_registry.json"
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

INPUT_JSON_PATH = PARENT_DIR/"json_output"/f"{NAME}_whisper_output.json"
SILERO_JSON_PATH = PARENT_DIR/"silero_output"/f"{NAME}_extracted_silero.json"

OUTPUT_DIR = PARENT_DIR/"timestamp_alignment"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_JSON_PATH = OUTPUT_DIR/f"{NAME}_aligned_timestamps.json"

def load_json(path):
    with open(path, "r", encoding = "utf-8")as f:
        return json.load(f)
    
def save_json(data, path):
    with open(path, "w", encoding = "utf-8")as f:
        json.dump(data,f,indent=4)

def tokenize_words(text):
    text=text.strip()
    words = re.findall(r"\b[\w']+\b",text)
    return words 

def split_setences(text):
    sentences = re.split(r'(?<=[.!>])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]

def get_speech_chunks_for_segment(segment, vad_intervals):
    seg_start = segment["start"]
    seg_end = segment['end']

    speech_chunks=[]
    
    for interval in vad_intervals:
        overlap_start = max(seg_start, interval['start'])
        overlap_end = min(seg_end, interval['end'])

        if overlap_start < overlap_end:
            speech_chunks.append({
                "start":overlap_start,
                "end":overlap_end
            })

    return speech_chunks


def distribute_words_over_chunks(words, speech_chunks):
    if not speech_chunks or not words:
        return []
    
    total_speech = sum(c["end"] - c["start"] for c in speech_chunks)
    total_words = len(words)

    if total_speech < 0:
        return []
    
    aligned_words = []
    word_index = 0

    for chunk in speech_chunks:
        chunk_duration = chunk["end"] - chunk["start"]
        chunk_word_count = round((chunk_duration / total_speech)*total_words)

        if word_index + chunk_word_count > total_words:
            chunk_word_count = total_words - word_index

        if chunk_word_count<=0:
            continue 

        word_duration = chunk_duration / chunk_word_count 

        current_time = chunk['start']

        for _ in range(chunk_word_count):
            if word_index >= total_words:
                break

            aligned_words.append({
                "word":words[word_index],
                "start":round(current_time, 3),
                "end": round(current_time+word_duration, 3)
            })
            current_time += word_duration
            word_index+=1

    while word_index < total_words:
        last_chunk = speech_chunks[-1]
        aligned_words.append({
            "word":words[word_index],
            "start":round(last_chunk["end"] - 0.5,3),
            "end":round(last_chunk["end"],3)
        })
        word_index+=1 

    return aligned_words

def build_sentence_timestamps(sentences, aligned_words):
    sentence_outputs = [] 
    word_pointer = 0

    for sentence in sentences:
        sentence_word_count = len(tokenize_words(sentence))

        if sentence_word_count == 0:
            continue 

        sentence_words = aligned_words[word_pointer: word_pointer + sentence_word_count]

        if not sentence_words:
            continue 

        sentence_outputs.append({
            "text": sentence, 
            "start": sentence_words[0]["start"],
            "end": sentence_words[-1]["end"]
        })
        word_pointer += sentence_word_count

    return sentence_outputs


def main():
    whisper_data = load_json(INPUT_JSON_PATH)
    vad_data = load_json(SILERO_JSON_PATH)
     
    english_segments = whisper_data["english_transcription"]["segments"]

    final_output = {
        "metadata": whisper_data["metadata"],
        "aligned_segments": []
    }

    for segment in english_segments:

        text = segment['text'].strip()
        words = tokenize_words(text)
        sentences = split_setences(text)

        speech_chunks = get_speech_chunks_for_segment(segment, vad_data)

        aligned_words = distribute_words_over_chunks(words, speech_chunks)

        aligned_sentences = build_sentence_timestamps(sentences, aligned_words)

        final_output["aligned_segments"].append({
            "segment_start":segment["start"],
            "segment_end": segment["end"],
            "text":text,
            "speech_chunks":speech_chunks,
            "words":aligned_words,
            "sentences":aligned_sentences
        })

    save_json(final_output, OUTPUT_JSON_PATH)
    print(f"SAVEEEDD")

if __name__ == "__main__":
    main() 