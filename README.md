# IBM Research: Quantized MoE Routing Instability

**Goal**: Diagnose why INT4 quantization causes MoE routing collapse.

**Method**: 
- Base: GPT-2 (124M) → 2 layers
- Experts: 2, top-1 routing
- Dataset: WikiText-2
- Quant: INT4 weights, INT8 activations

The gate is a tiny neural network (1536 parameters) that takes a 768-dim input and outputs 2 numbers. Those 2 numbers are scores for expert 0 and expert 1.

**Checkpoint**: Routing probabilities stable within 5% perplexity loss.

**Day 1** setting up venv, installing relevant libraries eg. torch, transformers. insights: sterile environment are important i always get stuck at this step in previous understanding, committing keep tracks of different code versions and libraries, if i ever were to make a mistake i could always just go back to previous safe points.

**Day 2**: MoE top-1 routing implemented. Verified routing sends different batches to different experts. insights: per batch looping is made intentionally slow for us to keep track of any mishaps that might happen during training, also comes with print statements. Vectorised moe is faster but hides collapse

**Day 3**: Training loop implemented. Routing **collapses to expert 1** within 1 batch and stays dead. Loss explodes (76→91). Per-batch loop **extremely slow** (~X minutes per 50 batches). insights : argmax = 0 hardwalled serves only as a means of routing, but improvements cant be made takes in scores, picks largest of the 2 assigns it to corresponding expert, tmr add a SoftMax so the gate gets a dial to adjust.

**Day 4**: Load balancing loss **prevents collapse** (aux=0.0000, routing 75/25 split). **Speed profiled**: 0.88 sec/batch. Expert 1 **alive** after being dead yesterday.
Insight: Today I learned that load balancing loss must use **soft probabilities** not **hard routing** because `argmax` has zero gradient and prevents the gate from learning. Making `moe_basic.py` return `gate_scores` let me pass them to aux loss and balance routing.

**Day 5 **: 8-bit quantization **did NOT cause routing collapse** (unexpected). Routing stayed 50/50, aux loss=0.0, loss decreased. **IBM's problem requires INT4 or stronger noise**—8-bit is insufficient.
Insights: We want to recreate IBM's problem: today we've 'quantized' experts with 8 bit fake quantization, while keeping the gate at FP32, and training with load balancing aux loss that I've developed on day 5, It didn't work as intended as the precision noise from a 8 bit quantization was not able to drown out the aux loss, and the gate was still able to learn throughout it all, gate did not collapse. Tomorrow we will try to quantized with 4 bit (INT 4) quantization, to enlarge the noise.

**Day 6 **: 8-bit quantization **did not cause routing collapse** (balanced routing survived). **INT4 API unavailable** in PyTorch 2.9.1. **Day 6-7 protocol adjusted**: Will simulate extreme noise via **per-expert scaling** instead of true INT4. Simulate INT4-level noise by amplifying weight variance in one expert (multiply weights by 10) and cranking aux loss to 5.0. This will break routing without needing the API.

Day 7 Insight:
Scaling ≠ Noise, 10× scaling gave expert1 higher capacity, not noise. Gate learned: "Route everything to expert1, loss drops to 30." Small gate score range [0.00, 0.30] means gate stopped exploring (std dropped from 0.08 → 0.05).Aux loss is satisfied but irrelevant (0.031 << main loss). This is expert exploitation, not quantization-induced collapse. 

--- Batch 0 Debug ---
Loss: 33.7455, Aux: 1.187198
Routing: [1, 1, 1, 1]
Gate scores range: [-0.79, 1.04]
Gate scores std per expert: [0.07979026436805725, 0.09204645454883575]
Mean gate probs: [0.15544255077838898, 0.8445574045181274]
--- End Debug ---

Gate score range: [0.06, 0.15]
Gate score std per expert: [0.04471989721059799, 0.01855875737965107]
Mean gate probs: [0.5046495795249939, 0.4953504204750061]

--- Batch 50 Debug ---
Loss: 260679.1875, Aux: 0.000216
Routing: [0, 0, 0, 1]
Gate scores range: [0.06, 0.15]
Gate scores std per expert: [0.04471989721059799, 0.01855875737965107]
Mean gate probs: [0.5046495795249939, 0.4953504204750061]
--- End Debug ---

Gate score range: [0.03, 0.29]
Gate score std per expert: [0.046029843389987946, 0.05610530823469162]
Mean gate probs: [0.5395022034645081, 0.46049779653549194]

--- Batch 100 Debug ---
Loss: 1338779.3750, Aux: 0.015604
Routing: [0, 0, 0, 0]
Gate scores range: [0.03, 0.29]
Gate scores std per expert: [0.046029843389987946, 0.05610530823469162]
Mean gate probs: [0.5395022034645081, 0.46049779653549194]
--- End Debug ---

Gate score range: [-0.00, 0.23]
Gate score std per expert: [0.07048109918832779, 0.08403203636407852]
Mean gate probs: [0.5023430585861206, 0.49765700101852417]

--- Batch 150 Debug ---
Loss: 895040.7500, Aux: 0.000055
Routing: [1, 1, 0, 1]
Gate scores range: [-0.00, 0.23]
Gate scores std per expert: [0.07048109918832779, 0.08403203636407852]
Mean gate probs: [0.5023430585861206, 0.49765700101852417]
--- End Debug ---

Gate score range: [0.00, 0.30]
Gate score std per expert: [0.05142020434141159, 0.03555496037006378]
Mean gate probs: [0.4443989098072052, 0.5556010603904724]

--- Batch 200 Debug ---
Loss: 30.1121, Aux: 0.030915
Routing: [1, 1, 1, 1]
Gate scores range: [0.00, 0.30]
Gate scores std per expert: [0.05142020434141159, 0.03555496037006378]
Mean gate probs: [0.4443989098072052, 0.5556010603904724]
--- End Debug ---

Day 8: Replace inject noise method with inject_int4_error to truly simulate quantization effect congruent with INT4, initially noise amp and auxlossweight were set at (5,10) intially but increased to (10, 100)  ----> (50,500)
inject_int4_error : weight_new = weight_original + (quantization_error × 5)
(5,10) : Degenerate Equilibrium, scores are very close effect of corrupted weight are not substantial, gate is satisfied low aux loss
--- Batch 0 Debug ---
Loss: 10001.4531, Aux: 0.025353
Routing: [0, 0, 0, 0]
Gate scores range: [-0.19, 0.20]
Gate scores std per expert: [0.0425577238202095, 0.10092269629240036]
Mean gate probs: [0.550351619720459, 0.449648380279541]
--- End Debug ---


--- Batch 50 Debug ---
Loss: 10133.6885, Aux: 0.000043
Routing: [0, 0, 0, 0]
Gate scores range: [-0.04, 0.11]
Gate scores std per expert: [0.07414432615041733, 0.060886405408382416]
Mean gate probs: [0.5020697116851807, 0.4979303479194641]
--- End Debug ---


--- Batch 100 Debug ---
Loss: 1044.4130, Aux: 0.003892
Routing: [0, 1, 0, 0]
Gate scores range: [-0.10, 0.08]
Gate scores std per expert: [0.020277978852391243, 0.09234355390071869]
Mean gate probs: [0.5197293758392334, 0.4802706241607666]
--- End Debug ---


--- Batch 150 Debug ---
Loss: 10132.3486, Aux: 0.045882
Routing: [0, 0, 0, 0]
Gate scores range: [-0.18, 0.09]
Gate scores std per expert: [0.003129548393189907, 0.0056060440838336945]
Mean gate probs: [0.5677361488342285, 0.4322638511657715]
--- End Debug ---

(10,100): Aux_Loss_Weight is increase to penalise any miss-balancing, noise amp is also increased to further degrade signals/scores
--- Batch 0 Debug ---
Loss: 35.8519, Aux: 0.002095
Routing: [1, 1, 1, 1]
Gate scores range: [-0.20, -0.03]
Gate scores std per expert: [0.0225334782153368, 0.08672987669706345]
Mean gate probs: [0.4855254888534546, 0.5144745111465454]
--- End Debug ---


--- Batch 50 Debug ---
Loss: 3457.1382, Aux: 0.000175
Routing: [0, 0, 0, 1]
Gate scores range: [-0.21, -0.09]
Gate scores std per expert: [0.04275279492139816, 0.05757227540016174]
Mean gate probs: [0.5041859745979309, 0.4958139657974243]
--- End Debug ---


--- Batch 100 Debug ---
Loss: 5885.2729, Aux: 0.000046
Routing: [0, 0, 0, 1]
Gate scores range: [-0.22, -0.06]
Gate scores std per expert: [0.036381449550390244, 0.06727415323257446]
Mean gate probs: [0.5021440982818604, 0.49785590171813965]
--- End Debug ---

(50,500) : Gate collapses due, every token is routed to expert 1 
--- Batch 0 Debug ---
Loss: 41581096.0000, Aux: 130.879227
Routing: [0, 0, 0, 0]
Gate scores range: [-0.96, -0.32]
Gate scores std per expert: [0.15985709428787231, 0.14658334851264954]
Mean gate probs: [0.6144024729728699, 0.3855975568294525]
--- End Debug ---


--- Batch 50 Debug ---
Loss: 37927860.0000, Aux: 137.428833
Routing: [0, 1, 1, 1]
Gate scores range: [-2.66, 1.41]
Gate scores std per expert: [1.4107588529586792, 1.4025137424468994]
Mean gate probs: [0.38276997208595276, 0.6172300577163696]
--- End Debug ---


--- Batch 100 Debug ---
Loss: 2577.5996, Aux: 2497.252441
Routing: [1, 1, 1, 1]
Gate scores range: [-5.01, 3.73]
Gate scores std per expert: [0.2788216471672058, 0.23780077695846558]
Mean gate probs: [0.0002748522092588246, 0.9997252225875854]
--- End Debug ---

Day9
--- Batch 0 Debug ---
Loss: 31.6340, Aux: 0.125000
Routing: [1, 0, 1, 1]
Gate logits range: [-0.12, -0.01]
Mean gate probs: [0.25, 0.75]
Tau: 5.0000
--- End Debug ---


--- Batch 50 Debug ---
Loss: 40.3336, Aux: 0.125000
Routing: [1, 1, 0, 1]
Gate logits range: [-0.14, 0.02]
Mean gate probs: [0.25, 0.75]
Tau: 4.8946
--- End Debug ---


--- Batch 100 Debug ---
Loss: 31.6345, Aux: 0.125000
Routing: [0, 1, 0, 0]
Gate logits range: [-0.15, 0.03]
Mean gate probs: [0.75, 0.25]
Tau: 4.7914
--- End Debug ---

Hyperparameter (tau = 0.5, alw = 100)
--- Batch 0 Debug ---
Loss: 36.9799, Aux: 0.000000
Routing: [1, 0, 0, 1]
Gate logits range: [-0.14, -0.00]
Mean gate probs: [0.5, 0.5]
Tau: 1.0000
--- End Debug ---


--- Batch 50 Debug ---
Loss: 35.1323, Aux: 1.250000
Routing: [0, 1, 1, 1]
Gate logits range: [-0.13, -0.03]
Mean gate probs: [0.25, 0.75]
Tau: 0.9875
--- End Debug ---


--- Batch 100 Debug ---
Loss: 36.7592, Aux: 1.250000
Routing: [1, 0, 0, 0]
Gate logits range: [-0.12, -0.03]
Mean gate probs: [0.75, 0.25]
Tau: 0.9752
--- End Debug ---


--- Batch 150 Debug ---
Loss: 48.8161, Aux: 1.250000
Routing: [1, 0, 1, 1]
Gate logits range: [-0.11, -0.07]
Mean gate probs: [0.25, 0.75]
Tau: 0.9631
--- End Debug ---


--- Batch 200 Debug ---
Loss: 34.2784, Aux: 1.250000
Routing: [1, 1, 0, 1]
Gate logits range: [-0.10, -0.03]
Mean gate probs: [0.25, 0.75]
Tau: 0.9511
--- End Debug ---
### Day 9: Diagnostic Success - Degenerate Equilibrium Isolated （Failure)

**Experiment**: Parameter sweep of AUX_WEIGHT, TAU, LR across 3 orders of magnitude.

**Result**: Gate remains in cheat zone `[-0.2, 0.2]` regardless of hyperparameters.

**Key Evidence**:
- Gate logits: **no growth** across 200 batches
- Aux loss: **oscillates** 0.0 ↔ 1.25 (cheat mechanism active)
- Routing: **oscillates** 50/50 ↔ 75/25
- Loss: **NaN** by batch 150 (numerical instability)

**Diagnosis**: Either:
1. **Gradient flow is blocked** (Gumbel-softmax bug in PyTorch version)
2. **Experts are too identical** (same init + symmetric noise → no learning signal)

**Tomorrow**: Test manual straight-through gradient. If works, proceed. If fails, add per-layer noise asymmetry (expert1 gets 2× quantization error).

**Implication**: IBM's routing collapse requires **asymmetric noise** (one expert naturally worse). Symmetric noise doesn't reproduce the problem

Day 10 
Gumbel-softmax (hard=True) restores gradient flow. 
Test: 
--- Gradient Check Batch 0 ---
Gate weight grad norm: 195.098206
--- End Gradient Check ---
1. **Gradient flow is blocked** (Gumbel-softmax bug in PyTorch version) : Diagnosis is wrong
2. **Experts are too identical** (same init + symmetric noise → no learning signal) : This is most likely the case
def quantize_expert(expert, expert_idx):
    Apply INT4 quantization with **asymmetric noise**.
    Expert 1 gets 2× worse quantization (simulates IBM's variance issue).
                # Add EXTRA corruption to expert1
                error = (q - param) * noise_multiplier
                param.data = q + error  # Expert1 gets 2× noise (This Reproduces Ibm Collapse)

Day 11:
1. asymmetry_on.log (IBM problem reproduced)
use_asymmetry=True
Expert1 gets 2× noise vs Expert0
Result: Routing collapsed to expert0 by batch 100
Loss: 50.0 → 100% expert0 routing
2. asymmetry_off.log (IBM fix attempted)
2.Parameter Tuning Journey:
AUX_LOSS_WEIGHT = 100.0: Immediate oscillation and collapse
AUX_LOSS_WEIGHT = 10.0: Large oscillations (75/25 ↔ 50/50)
AUX_LOSS_WEIGHT = 5.0: Smaller oscillations, still unstable
AUX_LOSS_WEIGHT = 1.0: Gentle drift but still collapses by batch 100

**Per-expert scaling mitigates noise asymmetry but doesn't eliminate it ** - the "quieter" expert still gets 80% of tokens eventually
** Static aux loss is fundamentally unstable ** - there's no sweet spot:
Too high (100.0): Oscillations
Too low (1.0): Collapse
The gate is trapped between main loss pressure (use quieter expert) and aux loss pressure (use noisy expert)
** Temperature schedule matters ** - initial bug (τ_start=0.5, τ_end=1.0) caused backwards annealing, fixed to τ_start=1.0→τ_end=0.5
** Final Conclusion: **
** Per-expert scaling alone is insufficient to prevent routing collapse under INT4 quantization. ** While it slows the collapse from 50→100 batches, the inherent bias toward lower-noise experts eventually dominates even gentle load balancing.
** The IBM problem requires dynamic load balancing ** - annealing aux loss from high (100.0) to low (0.1) over training, giving the gate time to learn equal expert utility before letting main loss guide final routing.
