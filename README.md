# Knowledge-Preference-Priority (KPP) Agent Architecture

**Agency Calculus Research Program**
K.C.M. Robbins — 2026

A computational agent framework implementing the **Knowledge-Preference-Priority (KPP) Architecture**, a unified model of human decision-making, behavioral change, and agent reasoning derived from the **Agency Calculus framework**.

The KPP architecture models behavior as the deterministic output of an agent’s **operative belief state**, composed of Knowledge, Preferences, Priorities, and a Trust meta-layer.

This repository provides the **first complete operational implementation** of the KPP system, including:

* Dual-channel knowledge and trust updating
* Priority-based attention filtering
* Emotion-driven priority reordering
* Internal trust calibration
* Deterministic action selection
* A simulation environment demonstrating **epistemic trust collapse (Liar’s Dividend)**

---

# Core Idea

Traditional models assume humans behave irrationally.

The **KPP architecture rejects that assumption**.

Instead, it proposes the **Rational Output Principle**:

> Every behavior is the correct logical output of the agent’s current belief state.

Unexpected behavior does not indicate irrationality — it indicates **incomplete visibility into the belief state that produced it**.

---

# Belief State Model

Each agent maintains a belief state:

```
B_t = (K_t, P_t, Pr_t, T_t)

where

K_t   = Knowledge network
P_t   = Preference vector
Pr_t  = Priority ordering of preferences
T_t   = Trust meta-layer
        ├─ T_ext  (external source trust)
        └─ T_int  (internal self-trust)
```

Behavior is selected by maximizing expected preference satisfaction given the belief state.

```
a_t = argmax_a [ Σ_i (p'_i * ExpectedValue_i(a | K_t))
                 + λ * T_int(context) * StabilityValue ]
```

---

# Architecture Components

## Knowledge (K)

A confidence-weighted belief network representing the agent’s working model of reality.

Knowledge updates continuously via trust-weighted evidence:

```
K_{t+1} = K_t + T_ext(source) * α(P,Pr) * (Evidence − K_t) * (1 − w_k)
```

Where:

* `T_ext` = trust in the information source
* `α(P,Pr)` = attention filter based on preferences and priorities
* `w_k` = belief confidence weight

---

## Preferences (P)

A vector representing what the agent values.

Preferences shape:

* attention
* evaluation of outcomes
* behavioral objectives

---

## Priorities (Pr)

A dynamic ranking of preferences determining which preference dominates behavior.

Priorities modify preferences using a softmax weighting:

```
p'_i = p_i * exp(β * inverted_rank_i)
```

This allows rapid behavioral shifts **without changing underlying preferences**.

---

## Trust Meta-Layer (T)

Trust governs how knowledge updates and how agents model themselves.

### External Trust (T_ext)

A reliability weight for each information source.

Updated independently of knowledge incorporation:

```
T_ext_{t+1} = T_ext_t + β * ValidationSignal
```

Even **rejected information updates the trust model**.

---

### Internal Trust (T_int)

A self-model predicting whether an agent’s priorities will remain stable in a given context.

```
T_int(context) = P(priority stability | context)
```

Low internal trust triggers **pre-commitment behavior**, where agents avoid contexts likely to cause unwanted priority shifts.

Example: addiction recovery.

---

# Emotion as Priority Reordering

Emotions are modeled as **fast priority modifiers**.

```
Pr_{t+1} = Pr_t + γ * E_t
```

This allows rapid behavioral change without modifying knowledge or preferences.

---

# Dual-Channel Learning

Incoming information triggers **two independent updates**.

### Channel 1 — Knowledge Update

Updates belief content.

### Channel 2 — Trust Calibration

Updates source reliability.

This separation allows agents to **learn which sources are reliable even while rejecting their claims**.

---

# Simulation Environment

The repository includes a simulation environment for testing KPP agents.

```
KPPEnvironment
```

Capabilities:

* multi-agent simulations
* evidence streams from multiple sources
* trust calibration feedback
* contextual action environments

---

# Liar’s Dividend Simulation

The included experiment demonstrates **epistemic saturation**.

When environmental truth becomes indistinguishable from noise:

```
ValidationSignal → random
```

External trust loses discriminative power:

```
T_ext → ~0.5 for all sources
```

Result:

* agents cannot distinguish signal from noise
* knowledge updates stall
* epistemic systems collapse

This models the **Liar’s Dividend**, where synthetic media and information warfare undermine trust calibration.

---

# Repository Structure

```
kpp-agent/
│
├─ kpp_agent.py
│  Core KPPAgent implementation
│
├─ environment.py
│  Multi-agent simulation environment
│
├─ simulations/
│  Experimental scenarios
│
├─ docs/
│  Research papers and validation reports
│
└─ README.md
```

---

# Example Usage

```python
from kpp_agent import KPPAgent

agent = KPPAgent(
    agent_id="test_agent",
    num_beliefs=20,
    num_preferences=5,
    num_sources=3,
    rng_seed=42
)

summary = agent.belief_state_summary()

print(summary)
```

---

# Research Context

The KPP architecture was derived within the **Agency Calculus research program**, a framework studying how agency emerges, degrades, and can be structurally protected.

The architecture synthesizes concepts from:

* Belief-Desire-Intention agent models
* Bayesian belief updating
* Reinforcement learning
* Social epistemology
* behavioral psychology
* organizational innovation research

However, it was derived independently from first principles.

Structural similarities are treated as **convergent validation**.

---

# Current Limitations

Open research questions include:

* Trust recovery after epistemic collapse
* Cognitive bandwidth limits on dual-channel processing
* Breaking misspecified trust initialization loops
* Community-level trust networks

These problems are active areas of investigation.

---

# Potential Applications

The KPP architecture can be applied to:

* human decision-making modeling
* AI alignment research
* multi-agent coordination systems
* addiction and behavioral recovery modeling
* organizational innovation dynamics
* epistemic security and information warfare
* policy design and social systems analysis

---

# License

This repository is released for **research and academic use**.

Please cite the framework if used in derivative work.

---

# Author

**KC M. Robbins**
Agency Calculus Research Program
2026
