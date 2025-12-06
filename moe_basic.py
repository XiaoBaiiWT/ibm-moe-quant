import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Tokenizer

class StrippedGPT2(nn.Module):
    def __init__(self, state_dict_path='gpt2_stripped.pt'):
        super().__init__()
        from transformers import GPT2LMHeadModel
        
        model = GPT2LMHeadModel.from_pretrained('gpt2')
        model.transformer.h = nn.ModuleList(model.transformer.h[:2])
        torch.save(model.state_dict(), state_dict_path)  # Save once
        self.transformer = model.transformer
        self.lm_head = model.lm_head
        
    def forward(self, input_ids):
        hidden_states = self.transformer.wte(input_ids) + self.transformer.wpe.weight[:input_ids.size(1)]
        for block in self.transformer.h:
            hidden_states = block(hidden_states)[0]
        return self.lm_head(hidden_states)

class MoELayer(nn.Module):
    def __init__(self, expert1, expert2, use_asymmetry=True):
        super().__init__()
        self.experts = nn.ModuleList([expert1, expert2])
        self.gate = nn.Linear(768, 2)
        self.use_asymmetry = use_asymmetry  # Research flag

    def forward(self, input_ids, tau=1.0):
        # Get embeddings (identical for both experts)
        hidden_states = self.experts[0].transformer.wte(input_ids) + \
                       self.experts[0].transformer.wpe.weight[:input_ids.size(1)]
        
        # Gumbel-softmax routing (DIFFERENTIABLE!)
        pooled = hidden_states.mean(dim=1)  # [batch, 768]
        gate_logits = self.gate(pooled)      # [batch, 2]
        
        # CRITICAL: Replaces argmax with differentiable sampling
        routing_probs = F.gumbel_softmax(gate_logits, tau=tau, hard=True, dim=1)
        # routing_probs shape: [batch, 2] (one-hot, but gradient flows!)
        
        # Per-expert quantization (IBM's fix) with optional asymmetry
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            # Step 1: Compute per-expert quantization scale
            scale = float(expert.transformer.h[0].attn.c_attn.weight.abs().max() / 7.0)
            
            # Step 2: Save originals, quantize, inject asymmetry, forward pass, restore
            original_weights = {}
            for name, param in expert.named_parameters():
                if 'weight' in name:
                    original_weights[name] = param.data.clone()
                    
                    # Asymmetry: expert1 gets 2× worse quantization (simulates IBM problem)
                    noise_multiplier = 2.0 if (i == 1 and self.use_asymmetry) else 1.0
                    
                    q = torch.fake_quantize_per_tensor_affine(
                        param, scale=scale, zero_point=0, quant_min=-8, quant_max=7
                    )
                    error = (q - param) * noise_multiplier
                    param.data = q + error  # Temporarily corrupt weights
            
            # Step 3: Forward pass with (corrupted) quantized weights
            hs = expert.transformer.wte(input_ids) + expert.transformer.wpe.weight[:input_ids.size(1)]
            for block in expert.transformer.h:
                hs = block(hs)[0]
            logits = expert.lm_head(hs)
            expert_outputs.append(logits)
            
            # Step 4: Restore original weights (so corruption is fresh each batch)
            for name, param in expert.named_parameters():
                if 'weight' in name:
                    param.data = original_weights[name]
        
        # Combine expert outputs weighted by routing probabilities
        combined_logits = torch.zeros_like(expert_outputs[0])
        for i in range(len(self.experts)):
            weight = routing_probs[:, i].unsqueeze(-1).unsqueeze(-1)  # [batch, 1, 1]
            combined_logits += weight * expert_outputs[i]  # Weighted sum
        
        return combined_logits, routing_probs, gate_logits

# Test the MoE
if __name__ == "__main__":
    expert0 = StrippedGPT2()
    expert1 = StrippedGPT2()
    
    # Test with asymmetry=True (shows collapse)
    moe_problem = MoELayer(expert0, expert1, use_asymmetry=True)
    
    # Test with asymmetry=False (shows fix)
    # moe_solution = MoELayer(expert0, expert1, use_asymmetry=False)
    
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    texts = ["Hello world", "How are you"]
    inputs = tokenizer(texts, return_tensors='pt', padding=True)['input_ids']
    
    print(f"Testing asymmetry=True (problem demonstration):")
    logits, routing = moe_problem(inputs)
    print(f"Output shape: {logits.shape}")
    print(f"Initial routing: {torch.argmax(routing, dim=1).tolist()}")
    
    # Save both versions
    torch.save(moe_problem.state_dict(), 'moe_problem.pt')
    # torch.save(moe_solution.state_dict(), 'moe_solution.pt')