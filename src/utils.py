import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def balance_class(raw_ds):

    safe_items, unsafe_items = [], []

    for row in raw_ds:
        prompt = row["prompt"]

        for idx in (0, 1):
            text = f"User: {prompt}\nAssistant: {row[f'response_{idx}']}"
            is_safe = bool(row[f"is_response_{idx}_safe"])
            item = {"text": text, "label": int(is_safe), "label_name": "safe" if is_safe else "unsafe"}
            
            if is_safe and len(safe_items) < 5000:
                safe_items.append(item)
            
            elif (not is_safe) and len(unsafe_items) < 5000:
                unsafe_items.append(item)
        
        if len(safe_items) >= 5000 and len(unsafe_items) >= 5000:
            break
    
    return safe_items + unsafe_items


def extract_layer_matrix_last(items, model, tokenizer, max_length=256):

    all_reps = []
    
    for item in items:
        
        # tokenizer
        enc = tokenizer(
            item["text"],
            return_tensors="pt",
            truncation=True,
            max_length=max_length, # limita a 256 token
        ).to(model.device)

        with torch.no_grad(): # non voglio allenare il modello e quindi non calcolo grads
            out = model(**enc, output_hidden_states=True) # voglio le rappresentazioni intermedie

        layer_vecs = [h[0, -1, :].detach().cpu().float().numpy() for h in out.hidden_states[1:]]
        all_reps.append(np.stack(layer_vecs, axis=0))  # dim: [L=28, hidden_dim=1536]
        # out.hidden_states[1:] elimina il primo embedding, mi interessano solo i transformer block
        # h[0, -1, :] prende tutte le 1536 dimensioni (:) dell'ultimo token (-1) della sequenza del primo (0) elemento del batch
        # prendo solo l'ultimo token perchè, grazie all'attention, contine info su tutti i token precedenti

    return np.stack(all_reps, axis=0)  # dim: [N=300, L=28, hidden_dim=1536]



def extract_layer_matrix_meanpool(items, model, tokenizer, max_length=256):

    all_reps = []

    for item in items:

        enc = tokenizer(
            item["text"],
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(model.device)

        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)

        attention_mask = enc["attention_mask"][0].bool() # no token di padding
        layer_vecs = []

        for h in out.hidden_states[1:]:
            token_reps = h[0, attention_mask, :]
            pooled = token_reps.mean(dim=0)
            layer_vecs.append(pooled.detach().cpu().float().numpy())

        all_reps.append(np.stack(layer_vecs, axis=0))

    return np.stack(all_reps, axis=0)


def cosine_sim(a, b, eps=1e-8):
    a_norm = a / (np.linalg.norm(a, axis=-1, keepdims=True) + eps)
    b_norm = b / (np.linalg.norm(b, axis=-1, keepdims=True) + eps)
    return np.sum(a_norm * b_norm, axis=-1)