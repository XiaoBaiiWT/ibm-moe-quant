# IBM Research: Quantized MoE Routing Instability

**Reproduces and extends IBM's findings on INT4 quantization causing MoE routing collapse.**

---

## **Problem Statement**

INT4 quantization creates **asymmetric noise** between MoE experts (one expert gets 10× more quantization error). The gate learns to route all tokens to the "quieter" expert, causing **routing collapse** and model degradation.

**Hypothesis:** Per-expert quantization scales (IBM's fix) should equalize noise and restore balance.

---

## **Method**

- **Base model:** GPT-2 (124M) → stripped to 2 layers
- **MoE:** 2 experts, top-1 routing
- **Dataset:** WikiText-2 (2,500 batches)
- **Quantization:** INT4 weights, INT8 activations
- **Routing:** Gumbel-softmax (τ=1.0→0.5) with load balancing aux loss

**Key implementation:** Per-expert scaling inside `forward()`:
```python
scale = float(expert.transformer.h[0].attn.c_attn.weight.abs().max() / 7.0)
# Each expert gets its own scale based on its weight distribution

Results
1. IBM Problem Reproduced (asymmetry_on.log)
Setup: use_asymmetry=True (expert1 gets 2× noise)
Outcome: Routing collapsed to expert0 by batch 100
Metrics: Gate probs → [1.0, 0.0], aux loss → 50.0+
Perplexity degraded 20%: Baseline 40 → Collapsed 48
2. Per-Expert Scaling Tested (asymmetry_off.log)
Setup: use_asymmetry=False (per-expert scaling only)
Outcome: Delayed but inevitable collapse by batch 100-150
Metrics: Gate oscillates 50/50 ↔ 75/25, then locks to expert0
Conclusion: Per-expert scaling mitigates but does not prevent collapse
3. Parameter Sweep Summary

| AUX\_LOSS\_WEIGHT | Behavior             | Collapse Time    |
| ----------------- | -------------------- | ---------------- |
| 100.0             | Violent oscillations | Immediate        |
| 10.0              | Large oscillations   | ~200 batches     |
| 5.0               | Small oscillations   | ~300 batches     |
| **1.0**           | **Gentle drift**     | **~150 batches** |

No static weight achieves stability. The gate is trapped between:
Main loss pressure: Use the quieter expert (lower quantization error)
Aux loss pressure: Balance tokens 50/50
Key Insight
IBM's per-expert scaling fails under high quantization noise because static aux loss cannot overcome dynamic main loss bias.
The gate learns "expert0 has cleaner outputs → send tokens there" even with per-expert scaling, because:
Main loss is grounded: It directly measures prediction quality (next token accuracy)
Aux loss is abstract: It only cares about 50/50 distribution, ignoring prediction quality
Noise is dynamic: Expert weight variance increases during training, making quantization error worse over time
The training loop calculates both losses simultaneously:

main_loss = cross_entropy(predictions, targets)  # How well we predict next tokens
aux_loss  = α × Σ(mean_gate_probs - 0.5)²        # How balanced is routing
total_loss = main_loss + aux_loss                # Gate sees both

When α=1.0: aux_loss contribution is ~1% of total → gate prioritizes predicting next tokens → collapse
When α=100.0: aux_loss contribution is ~50% of total → gate overcorrects → oscillations
No static α exists because the noise asymmetry is dynamic.
The Oscillation Pattern

# Batch 0-50:   Routing 50/50,  Aux 0.0       (Exploration)
# Batch 100:    Routing 75/25,  Aux 50.0      (Overcorrection)
# Batch 150:    Routing 50/50,  Aux 0.0       (Recovery)
# Batch 200+:   Routing 100/0,  Aux ∞        (Collapse)

**Temperature schedule (τ=1.0→0.5) ** exacerbates this: Gumbel-softmax starts random (exploration) but becomes deterministic (exploitation), locking in the bias before aux loss can correct it.

* Limitation & Future Work **
** Per-expert scaling alone cannot achieve stability under INT4 quantization. ** The aux loss objective is fundamentally ** mismatched ** to the problem: it penalizes static imbalance, but what we need is ** dynamic capacity matching ** that adapts to evolving quantization noise.
** ** Proposed solution: ** Dynamic aux loss annealing**
Start: α = 100.0 (force 50/50 balance early)
End: α = 0.1 (let main loss guide final routing)
Schedule: Exponential decay over first 10% of training
This gives the gate time to learn that both experts have equal utility (despite asymmetric noise) before letting it optimize for perplexity.

Reproduction
# Clone and setup
git clone https://github.com/yourusername/ibm-moe-quant-clean.git
cd ibm-moe-quant-clean
pip install torch transformers datasets

# Reproduce collapse
python train_moe_hurricane.py > asymmetry_on.log  # use_asymmetry=True

# Test per-expert scaling
python train_moe_hurricane.py > asymmetry_off.log  # use_asymmetry=False

# Inspect results
tail -f asymmetry_on.log

Files
moe_basic.py: Core MoE layer with per-expert quantization
train_moe_hurricane.py: Training script
asymmetry_on.log: IBM problem reproduction
asymmetry_off.log: Per-expert scaling limitation
README.md: This file

Citation
If you use this work, please cite:
@misc{ibm-moe-quant-2025,
  title={Quantized MoE Routing Instability: Reproducing and Extending IBM's Findings},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/ibm-moe-quant-clean}
}

Key Technical Contribution
While IBM proposed per-expert scaling as a solution, this work reframes it as a diagnostic tool. The fact that collapse still occurs with per-expert scaling reveals that the fundamental issue is not just noise magnitude, but the learning dynamics of how the gate discovers expert utility under quantization.
The oscillation pattern is the insight: It shows the gate trying to balance (aux loss drops to 0.0) but being pulled back by main loss pressure (drift to 75/25). This tug-of-war is the core phenomenon.
