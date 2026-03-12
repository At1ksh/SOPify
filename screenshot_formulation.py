import os 
import json 
import pandas as pd 
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

current_dir = os.getcwd() 
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))

input_dir = os.path.join(parent_dir, "timestamp_aligned_setences")
output_dir = os.path.join(parent_dir, "screenshot_score_output")

os.makedirs(output_dir,exist_ok=True)

REGISTRY_PATH = os.path.join(parent_dir,"File_IDs","file_registry.json")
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

input_dir = os.path.join(parent_dir,"timestamp_aligned_sentences",f"{NAME}_aligned_micro_sentences.json")

with open(input_dir, "r",encoding="utf-8")as f:
    data = json.load(f)

micro_setences = [] 

for segment in data['aligned_segments']:
    for ms in segment.get('micro_sentences', []):
        micro_setences.append(ms['text'].strip())

action_verbs = {
    "take", "place", "stack", "repeat", "apply",
    "open", "pull", "arrange", "install",
    "keep", "fit", "make"
}

state_keywords = {
    "ready", "complete", "empty", "finished",
    "installed", "base is", "layer is"
}

structure_keywords = {
    "next", "now", "step", "care point", "this is how"
}

print("loading mini lm")
model = SentenceTransformer(os.path.join(parent_dir,"models","all-MiniLM-L6-v2"))

print("Generating embeddings")
embeddings = model.encode(micro_setences)

results=[]
recent_sentences =[]
previous_embedding = None 

for idx, sentence in enumerate(micro_setences):
    lower_sentence  = sentence.lower() 

    #Rules 
    action_score = 2 if any(verb in lower_sentence for verb in action_verbs) else 0 
    state_score = 2 if any(keyword in lower_sentence for keyword in state_keywords) else 0
    structure_score = 2 if any(keyword in lower_sentence for keyword in structure_keywords) else 0

    novelty_score = 0
    similarity_penalty = 0
    repetition_penalty = 0 
    cosine_sim = None 

    current_embedding = embeddings[idx].reshape(1,-1)

    if previous_embedding is not None: 
        cosine_sim = cosine_similarity(current_embedding,previous_embedding)[0][0]
        
        if cosine_sim > 0.85:
            similarity_penalty = -2 
        elif cosine_sim < 0.6:
            novelty_score = 2

    if sentence in recent_sentences:
        repetition_penalty = -2 

    final_score = (
        action_score
        + state_score
        + structure_score
        + novelty_score
        + similarity_penalty
        + repetition_penalty
    )

    results.append({
        "sentence": sentence,
        "action score": action_score,
        "state_score": state_score,
        "structure_score": structure_score,
        "novelty_score": novelty_score,
        "similarity_penalty:": similarity_penalty,
        "repetition_penalty": repetition_penalty,
        "final_score": final_score
    })

    previous_embedding = current_embedding

    recent_sentences.append(sentence)

    if len(recent_sentences)>3:
        recent_sentences.pop(0)
    
df = pd.DataFrame(results)

output_csv_path = os.path.join(output_dir, f"{NAME}_Screenshot_scoring_output.csv")
df.to_csv(output_csv_path, index=False)

print("\nScoring complete")
print(f"CSV saved to: {output_csv_path}")

print("\nTop 10 Highest Scores:")
print(df.sort_values(by="final_score", ascending=False).head(10))