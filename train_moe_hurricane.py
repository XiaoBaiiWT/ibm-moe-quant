import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import GPT2Tokenizer
from moe_basic import MoELayer, StrippedGPT2
import collections

# HYPERPARAMETERS
BATCH_SIZE = 4
LEARNING_RATE = 5e-4
EPOCHS = 1
SEQ_LEN = 128
AUX_LOSS_WEIGHT = 1.0
TAU_START =  1.0
TAU_END = 0.5 


# Load data
def load_wikitext():
    dataset = load_dataset('wikitext', 'wikitext-2-raw-v1')
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    def tokenize(example):
        return tokenizer(example['text'], truncation=True, max_length=SEQ_LEN, padding='max_length')
    
    tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset['train'].column_names)
    tokenized.set_format(type='torch', columns=['input_ids'])
    
    train_loader = DataLoader(tokenized['train'], batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(tokenized['validation'], batch_size=BATCH_SIZE)
    
    return train_loader, val_loader, tokenizer

# Training loop
def train_moe_gumbel():
    expert0 = StrippedGPT2()
    expert1 = StrippedGPT2()
    moe = MoELayer(expert0, expert1,use_asymmetry=False)
    optimizer = torch.optim.Adam(moe.gate.parameters(), lr=LEARNING_RATE)
    train_loader, val_loader, tokenizer = load_wikitext()

    moe.train()
    total_batches = len(train_loader)
    
    for epoch in range(EPOCHS):
        total_loss = 0
        routing_history = []
        
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids']
            tau = TAU_START * (TAU_END / TAU_START) ** (batch_idx / total_batches)
            logits, routing_probs, gate_logits = moe(input_ids, tau=tau)
            
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            main_loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=tokenizer.pad_token_id
            )
            
            mean_gate_probs = routing_probs.mean(dim=0)
            target_frac = torch.tensor([0.5, 0.5], device=routing_probs.device)
            aux_loss = AUX_LOSS_WEIGHT * ((mean_gate_probs - target_frac) ** 2).sum()
            
            loss = main_loss + aux_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            routing_decisions = torch.argmax(routing_probs, dim=1)
            routing_history.extend(routing_decisions.tolist())
            total_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f"\n--- Batch {batch_idx} ---")
                print(f"Loss: {loss.item():.4f}, Aux: {aux_loss.item():.6f}")
                print(f"Routing: {routing_decisions.tolist()}")
                print(f"Mean gate probs: {mean_gate_probs.tolist()}")
                print(f"Tau: {tau:.4f}")
        
        avg_loss = total_loss / len(train_loader)
        routing_counts_final = collections.Counter(routing_history)
        print(f"\nEpoch {epoch} done. Avg Loss: {avg_loss:.4f}")
        print(f"Routing distribution: {dict(routing_counts_final)}")
        
        if abs(routing_counts_final[0] - routing_counts_final[1]) > 150:
            print("FAILURE: Routing collapsed despite fix!")
            break
        
        routing_history = []
    
    torch.save(moe.state_dict(), 'moe_gumbel.pt')
    print("Saved Gumbel MoE to moe_gumbel.pt")

if __name__ == "__main__":
    train_moe_gumbel()