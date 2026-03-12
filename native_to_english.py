#DIDNT REALLY LIKE THE RESULTS FROM THIS MODEL, heavy hallucination 


import json 
import os 
import torch 
from llama_cpp import Llama


base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(base_dir)
json_folder = os.path.join(parent_dir,"json_output")
output_folder = os.path.join(parent_dir, "english_transcription")
MODEL_PATH = os.path.join(parent_dir,"models","sarvam-translate","sarvam-translate.Q4_K_M.gguf")



os.makedirs(output_folder, exist_ok=True)
print("Loading model")
llm = Llama(model_path = MODEL_PATH, n_ctx = 2048, verbose = False)
def translate_offline(text):
    # Using the official Gemma 2 / Sarvam instruction format
    # This prevents the model from thinking it needs to chat or repeat "assistant"
    prompt = f"<start_of_turn>user\nTranslate the following Hindi text to English: {text}<end_of_turn>\n<start_of_turn>model\n"
    
    output = llm(
        prompt, 
        max_tokens=256, 
        # Crucial stop tokens for Gemma 2
        stop=["<end_of_turn>", "<start_of_turn>", "user", "model"], 
        echo=False, 
        temperature=0, 
        repeat_penalty=1.3, # Increased slightly to stop the loop
        frequency_penalty=0.5
    )
    
    result = output['choices'][0]['text'].strip()
    
    # Cleaning up any leftover artifacts if the model hallucinated
    if "model" in result:
        result = result.split("model")[-1].strip()
        
    return result

for filename in os.listdir(json_folder):
    if filename.endswith(".json"):
        with open(os.path.join(json_folder, filename),'r',encoding='utf-8') as f:
            data = json.load(f)
        
        segments = data.get("native_transcription",{}).get("segments",[])
        new_segments = []
        for seg in segments:
            print(f"Trnanslating:{seg['text'][:30]}...")
            english_text = translate_offline(seg['text'])
            new_segments.append({
                "text":english_text,
                "start":seg['start'],
                "end":seg['end']
            })

        data['english_translation']={"segments":new_segments, "language":"en"}
        with open(os.path.join(output_folder, f"offline_{filename}"),'w') as out_f:
            json.dump(data,out_f,indent =4)
        print("Success")