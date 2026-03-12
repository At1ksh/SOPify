import json 
import os 
from pathlib import Path
SILENCE_THRESHOLD = 1.0
MIN_FRAGMENT_DURATION = 0.8
CONJUNCTIONS = {"and","but","so","then","now"}

ACTION_VERBS = {
    "take", "place", "open", "pull", "apply",
    "stack", "repeat", "arrange", "install",
    "remove", "insert", "click", "press",
    "make", "put", "keep"
}

PRONOUNS = {"it", "you", "we", "they", "he", "she"}
AUXILIARY_VERBS = {"can", "will", "should", "would", "could", "may", "might"}

CLAUSE_CONTINUATION_WORDS = {
    "to", "the", "a", "an", "of", "in", "that",
    "and", "or", "but", "for", "with"
}
def ends_with_continuation_word(fragment_words):
    if not fragment_words:
        return False 
    
    last_word = fragment_words[-1]["word"].lower()
    return last_word in CLAUSE_CONTINUATION_WORDS or last_word in AUXILIARY_VERBS


parent_dir = Path(__file__).parent.parent
REGISTRY_PATH = parent_dir/"File_IDs"/"file_registry.json"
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

input_path = os.path.join(parent_dir, "timestamp_alignment",f"{NAME}_aligned_timestamps.json")

with open(input_path, "r", encoding = "utf-8") as f:
    data = json.load(f)

def should_split_on_silence(prev_word, current_word):
    gap = current_word["start"] - prev_word["end"]
    return gap > SILENCE_THRESHOLD

def should_split_on_conjunction(words,index):
    word = words[index]["word"].lower()

    if word not in CONJUNCTIONS:
        return False 
    
    if index+1 >= len(words):
        return False 
    
    next_word = words[index + 1]["word"].lower()

    prev_word = words[index-1]["word"].lower() if index >0 else ""

    if prev_word in ACTION_VERBS:
        return False

    if next_word in ACTION_VERBS:
        return True 
    
    if next_word in PRONOUNS and index +2 <len(words):
        next_next = words[index+2]["word"].lower()
        if next_next in ACTION_VERBS:
            return True 
        
    return False 

def finalize_fragment(fragment_words):
    if not fragment_words:
        return None 
    
    fragment_words = clean_leading_conjunction(fragment_words)

    if not fragment_words:
        return None 
    
    text = " ".join([w["word"] for w in fragment_words])
    start = fragment_words[0]["start"]
    end = fragment_words[-1]["end"]

    return {
        "text": text, 
        "start": start,
        "end": end, 
        "words": fragment_words 
    }

def clean_leading_conjunction(words):
    if words and words[0]["word"].lower() in CONJUNCTIONS:
        return words[1:]
    return words 

for segment in data["aligned_segments"]:
    words = segment["words"]
    new_sentences = [] 

    current_fragment = []

    for i in range(len(words)):
        word = words[i]

        if not current_fragment:
            current_fragment.append(word)
            continue 

        prev_word = current_fragment[-1]

        #SILENCE SPLIT 

        if should_split_on_silence(prev_word, word): 

            if ends_with_continuation_word(current_fragment):
                current_fragment.append(word)
                continue 

            fragment = finalize_fragment(current_fragment)
            if fragment:
                new_sentences.append(fragment)
            current_fragment = [word] 
            continue 

        #CONJUNCTION BOUNDARY SPLIT 

        if should_split_on_conjunction(words, i):
            fragment = finalize_fragment(current_fragment)
            if fragment:
                new_sentences.append(fragment)
            current_fragment = [word]
            continue 

        
        current_fragment.append(word)

    fragment = finalize_fragment(current_fragment)
    if fragment:
        new_sentences.append(fragment)

    #MERGE TOO SHORT FRAGMENTS
    merged = [] 
    for frag in new_sentences:
        duration = frag["end"] - frag["start"]

        if merged and duration < MIN_FRAGMENT_DURATION:
            prev = merged[-1]
            prev["text"]+= " " + frag["text"]
            prev["end"] = frag["end"]
            prev["words"].extend(frag["words"])
        else:
            merged.append(frag)

    segment["micro_sentences"] = merged 

output_path = os.path.join(parent_dir,"timestamp_aligned_sentences",f"{NAME}_aligned_micro_sentences.json")

output_dir = os.path.dirname(output_path)
os.makedirs(output_dir, exist_ok=True)

with open(output_path, "w",encoding="utf-8")as f:
    json.dump(data, f, indent =4, ensure_ascii=False)

print("Micro segmentation complete")
print("Saved to:",output_path)