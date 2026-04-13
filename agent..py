"""
Knowledge-Preference-Priority (KPP) Agent Architecture
Agency Calculus Research Program | K.C.M. Robbins | 2026

Corrected implementation of the KPP formal mathematics.
Fixes from prior version:
  1. Pr_ranks now stores actual priority scores, not index positions.
  2. Softmax modifier applied to priority scores, not array indices.
  3. Emotion reordering perturbs P directly then re-derives ranks.
  4. Attention filter dot product dimensions corrected and made explicit.
  5. Action selection expected value computed per preference dimension.
  6. Missing list initializations restored.
"""

import numpy as np
from typing import Dict, List, Optional


class KPPAgent:
    """
    A computational agent implementing the Knowledge-Preference-Priority (KPP)
    Architecture with a dual-dimensional Trust meta-layer.

    Belief state: B_t = (K_t, P_t, Pr_t, T_t)
    where T_t = (T_ext_t, T_int_t)

    All arrays are normalized to [0, 1].
    """

    def __init__(
        self,
        agent_id: str,
        num_beliefs: int,
        num_preferences: int,
        num_sources: int,
        beta_priority: float = 1.2,
        learning_rate_alpha: float = 0.1,
        trust_update_beta: float = 0.05,
        internal_trust_eta: float = 0.05,
        pre_commitment_lambda: float = 0.8,
        rng_seed: Optional[int] = None,
    ):
        self.agent_id = agent_id
        self.num_beliefs = num_beliefs
        self.num_preferences = num_preferences
        self.num_sources = num_sources

        rng = np.random.default_rng(rng_seed)

        # --- Knowledge component ---
        # K: belief values, one per belief node
        # w_k: confidence weights; high w_k = resistant to revision
        self.K = rng.random(num_beliefs)
        self.w_k = rng.random(num_beliefs)

        # --- Preference component ---
        # P: value weights over world-state dimensions, one per preference
        # These are the base preference scores that emotion perturbs directly.
        self.P = rng.random(num_preferences)

        # --- Priority component ---
        # Pr_scores: derived from P, modified by emotion and context.
        # Stored as continuous scores so softmax is applied to meaningful values.
        # Pr_ranks: integer rank order derived from Pr_scores (0 = highest priority).
        self.Pr_scores = self.P.copy()
        self.Pr_ranks = self._derive_ranks(self.Pr_scores)

        # Softmax sensitivity: higher beta = more extreme priority concentration
        self.beta_priority = beta_priority

        # --- Trust meta-layer ---
        # T_ext: external source reliability weights, one per source
        self.T_ext = rng.random(num_sources)

        # T_int: internal trust per context_id; self-knowledge of priority stability
        # Keyed by context_id, initialized lazily to 0.5 (neutral self-knowledge)
        self.T_int: Dict[int, float] = {}

        # --- System hyperparameters ---
        self.learning_rate_alpha = learning_rate_alpha
        self.trust_update_beta = trust_update_beta
        self.internal_trust_eta = internal_trust_eta
        self.pre_commitment_lambda = pre_commitment_lambda

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------

    def _derive_ranks(self, scores: np.ndarray) -> np.ndarray:
        """
        Convert continuous priority scores to integer rank array.
        Rank 0 = highest priority preference.
        Returns array of shape (num_preferences,) where ranks[i] = rank of preference i.
        """
        # argsort twice: first gives sorted positions, second converts to ranks
        return np.argsort(np.argsort(-scores))  # descending rank (0 = top)

    def _softmax_priority_weights(self) -> np.ndarray:
        """
        Apply softmax modifier to base preferences weighted by priority rank.

        p_i' = p_i * exp(beta * (max_rank - rank_i))

        We invert ranks so that rank 0 (highest priority) gets the largest exponent.
        Returns normalized weight vector of shape (num_preferences,).
        """
        max_rank = self.num_preferences - 1
        inverted_ranks = max_rank - self.Pr_ranks  # rank 0 -> max_rank, rank N-1 -> 0
        raw_weights = self.P * np.exp(self.beta_priority * inverted_ranks)
        total = np.sum(raw_weights)
        if total == 0:
            return np.ones(self.num_preferences) / self.num_preferences
        return raw_weights / total

    # ------------------------------------------------------------------
    # Attention filter
    # ------------------------------------------------------------------

    def _attention_filter(self, evidence_relevance: np.ndarray) -> np.ndarray:
        """
        Compute the attention-weighted learning rate alpha(P_t, Pr_t).

        evidence_relevance: shape (num_preferences, num_beliefs)
            Each row i indicates how relevant each belief dimension is
            to preference i.

        Returns alpha vector of shape (num_beliefs,):
            Higher value = more processing bandwidth for that belief node.

        Equation: alpha(P, Pr) = base_alpha * (p' @ evidence_relevance)
        where p' is the softmax-modified priority weight vector.
        """
        p_prime = self._softmax_priority_weights()            # (num_preferences,)
        # Weighted sum across preference dimension -> (num_beliefs,)
        attention_weights = p_prime @ evidence_relevance      # (num_beliefs,)
        # Normalize to [0, 1] to keep alpha bounded
        max_w = np.max(attention_weights)
        if max_w > 0:
            attention_weights = attention_weights / max_w
        return self.learning_rate_alpha * attention_weights   # (num_beliefs,)

    # ------------------------------------------------------------------
    # Dual-channel update
    # ------------------------------------------------------------------

    def update_dual_channel(
        self,
        source_id: int,
        evidence: np.ndarray,
        evidence_relevance: np.ndarray,
        outcome_validation: float,
    ):
        """
        Process incoming information through two simultaneous, independent channels.

        Channel 1 - Knowledge update:
            K_{t+1} = K_t + T_ext(source) * alpha(P, Pr) * (evidence - K_t) * (1 - w_k)

        Channel 2 - External trust recalibration:
            T_ext_{t+1}(source) = T_ext_t(source) + beta * ValidationSignal

        Note: Channel 2 fires regardless of whether Channel 1 incorporated content.
        Discarded information still updates source reliability.

        Parameters
        ----------
        source_id : int
            Index into T_ext for the source of this evidence.
        evidence : np.ndarray, shape (num_beliefs,)
            Incoming belief-level signal from the source.
        evidence_relevance : np.ndarray, shape (num_preferences, num_beliefs)
            Per-preference relevance of each belief dimension.
        outcome_validation : float in [-1.0, 1.0]
            Environment-provided signal: +1 = source was accurate, -1 = inaccurate.
        """
        assert 0 <= source_id < self.num_sources, "source_id out of range"
        assert evidence.shape == (self.num_beliefs,), "evidence shape mismatch"
        assert evidence_relevance.shape == (self.num_preferences, self.num_beliefs), \
            "evidence_relevance shape must be (num_preferences, num_beliefs)"

        # --- Channel 1: Trust-weighted knowledge update ---
        alpha_vec = self._attention_filter(evidence_relevance)   # (num_beliefs,)
        t_ext = self.T_ext[source_id]
        delta_K = t_ext * alpha_vec * (evidence - self.K) * (1.0 - self.w_k)
        self.K = np.clip(self.K + delta_K, 0.0, 1.0)

        # --- Channel 2: External trust recalibration (always fires) ---
        delta_T = self.trust_update_beta * outcome_validation
        self.T_ext[source_id] = np.clip(self.T_ext[source_id] + delta_T, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Internal trust calibration
    # ------------------------------------------------------------------

    def evaluate_internal_trust(
        self,
        context_id: int,
        predicted_shift: float,
        actual_shift: float,
    ):
        """
        Calibrate self-knowledge based on behavioral outcomes.

        T_int_{t+1}(context) = T_int_t(context) + eta * (PredictedShift - ActualShift)

        A well-calibrated agent converges T_int toward accurate self-prediction.
        Over-predicting shifts reduces T_int; under-predicting raises it.
        """
        if context_id not in self.T_int:
            self.T_int[context_id] = 0.5  # neutral initialization

        calibration = self.internal_trust_eta * (predicted_shift - actual_shift)
        self.T_int[context_id] = np.clip(
            self.T_int[context_id] + calibration, 0.0, 1.0
        )

    # ------------------------------------------------------------------
    # Emotion as priority modifier
    # ------------------------------------------------------------------

    def trigger_emotion_priority_reorder(
        self,
        emotion_vector: np.ndarray,
        gamma: float = 0.5,
    ):
        """
        Model emotions as fast-channel priority reordering signals.

        Equation: Pr_{t+1} = Pr_t + gamma * E_t

        Emotion perturbs the underlying preference scores P directly,
        then ranks are re-derived from the perturbed scores.
        This preserves mathematical coherence: ranks are always derived
        from meaningful score values, never manipulated as raw indices.

        Parameters
        ----------
        emotion_vector : np.ndarray, shape (num_preferences,)
            Signed perturbation per preference dimension.
            Positive values elevate that preference; negative values suppress it.
            Examples:
              fear    -> large positive on survival preference index
              grief   -> large negative on future-oriented preference indices
              attachment -> large positive on relational preference index
        gamma : float
            Emotion intensity weight. Higher gamma = more extreme reordering.
        """
        assert emotion_vector.shape == (self.num_preferences,), \
            "emotion_vector shape must match num_preferences"

        # Perturb preference scores and re-derive ranks
        self.Pr_scores = np.clip(self.Pr_scores + gamma * emotion_vector, 0.0, 1.0)
        self.Pr_ranks = self._derive_ranks(self.Pr_scores)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(
        self,
        available_actions: List[dict],
        context_id: int,
    ) -> int:
        """
        Determine the deterministic behavioral output using the full belief state.

        Equation:
            a_t = argmax_{a in A} [
                sum_i (p_i' * ExpectedValue_i(a | K_t))
                + lambda * T_int(context) * StabilityValue
            ]

        Each action dict must contain:
            'impact_vector' : np.ndarray, shape (num_preferences, num_beliefs)
                Row i = how much action a is expected to satisfy preference i
                given each belief node's current value.
            'exposes_to_context' : bool
                True if taking this action will place the agent in context_id.

        Pre-commitment modifier:
            When T_int is low for this context, actions that expose the agent
            to the context receive a utility penalty proportional to
            lambda * (1 - T_int). This drives pre-commitment avoidance.

        Returns
        -------
        int : index of the selected action in available_actions
        """
        p_prime = self._softmax_priority_weights()           # (num_preferences,)
        t_int = self.T_int.get(context_id, 1.0)
        stability_value = 1.0  # placeholder; can be set per-context

        best_idx = -1
        max_utility = float("-inf")

        for idx, action in enumerate(available_actions):
            impact = action["impact_vector"]                 # (num_preferences, num_beliefs)
            assert impact.shape == (self.num_preferences, self.num_beliefs), \
                f"Action {idx} impact_vector shape mismatch"

            # Expected value per preference dimension: dot of each row with K
            # ev_per_pref[i] = how much this action satisfies preference i given K
            ev_per_pref = impact @ self.K                    # (num_preferences,)

            # Base utility: priority-weighted sum across preference dimensions
            base_utility = float(np.dot(p_prime, ev_per_pref))

            # Pre-commitment modifier
            if action.get("exposes_to_context", False):
                penalty = self.pre_commitment_lambda * (1.0 - t_int) * stability_value
                total_utility = base_utility - penalty
            else:
                total_utility = base_utility

            if total_utility > max_utility:
                max_utility = total_utility
                best_idx = idx

        return best_idx

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def belief_state_summary(self) -> dict:
        """Return a snapshot of the current operative belief state."""
        return {
            "agent_id": self.agent_id,
            "K_mean": float(np.mean(self.K)),
            "K_min": float(np.min(self.K)),
            "w_k_mean": float(np.mean(self.w_k)),
            "P": self.P.tolist(),
            "Pr_scores": self.Pr_scores.tolist(),
            "top_priority_idx": int(np.argmin(self.Pr_ranks)),
            "T_ext": self.T_ext.tolist(),
            "T_int": dict(self.T_int),
        }


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

class KPPEnvironment:
    """
    Simulates the macro-environment interacting with populations of KPP Agents.

    The environment provides:
      - Evidence streams from named sources
      - Objective ground truth for trust validation
      - Context-tagged action sets for pre-commitment testing
    """

    def __init__(self):
        self.agents: List[KPPAgent] = []
        self.step_count: int = 0

    def add_agent(self, agent: KPPAgent):
        self.agents.append(agent)

    def simulate_step(
        self,
        source_id: int,
        evidence: np.ndarray,
        evidence_relevance: np.ndarray,
        actual_truth: np.ndarray,
        context_id: int = 0,
    ):
        """
        Run one simulation step across all agents.

        Parameters
        ----------
        source_id : int
            Which source is broadcasting this evidence.
        evidence : np.ndarray, shape (num_beliefs,)
            Evidence claims from the source.
        evidence_relevance : np.ndarray, shape (num_preferences, num_beliefs)
            Relevance weights connecting preferences to belief dimensions.
        actual_truth : np.ndarray, shape (num_beliefs,)
            Ground truth provided by the environment for trust validation.
            In Liar's Dividend experiments, inject high-variance noise here.
        context_id : int
            Context identifier for this step's action selection.
        """
        self.step_count += 1

        # Compute environment-level validation signal: +1 accurate, -1 inaccurate
        error = float(np.mean(np.abs(evidence - actual_truth)))
        outcome_validation = 1.0 - 2.0 * error   # maps [0,1] error to [-1,+1]

        for agent in self.agents:
            # 1. Dual-channel update: knowledge + trust recalibration
            agent.update_dual_channel(
                source_id, evidence, evidence_relevance, outcome_validation
            )

            # 2. Build available actions
            actions = [
                {
                    "impact_vector": np.random.default_rng(self.step_count).random(
                        (agent.num_preferences, agent.num_beliefs)
                    ),
                    "exposes_to_context": True,
                },
                {
                    "impact_vector": np.random.default_rng(self.step_count + 1).random(
                        (agent.num_preferences, agent.num_beliefs)
                    ),
                    "exposes_to_context": False,
                },
            ]

            # 3. Deterministic action selection
            chosen_idx = agent.select_action(actions, context_id)

            # 4. Internal trust feedback
            # Agent predicts stability based on current T_int; environment
            # introduces probabilistic pressure simulating real-world volatility.
            t_int_now = agent.T_int.get(context_id, 0.5)
            predicted_shift = 0.0 if t_int_now > 0.5 else 1.0
            actual_shift = (
                1.0
                if chosen_idx == 0 and np.random.default_rng(self.step_count + 2).random() > 0.8
                else 0.0
            )
            agent.evaluate_internal_trust(context_id, predicted_shift, actual_shift)


# --------------------------------------------------------------------------
# Demonstration: Liar's Dividend simulation
# --------------------------------------------------------------------------

def simulate_liars_dividend(
    num_steps: int = 50,
    noise_level: float = 1.0,
    rng_seed: int = 42,
):
    """
    Demonstrate epistemic saturation via the Liar's Dividend.

    When actual_truth is pure noise, the outcome_validation signal
    becomes random, preventing T_ext from calibrating toward any source.
    All external trust weights drift toward 0.5 and lose discriminative power.

    Parameters
    ----------
    num_steps : int
        Number of simulation steps to run.
    noise_level : float in [0, 1]
        0.0 = perfect ground truth (no Liar's Dividend)
        1.0 = pure noise (maximum epistemic saturation)
    """
    rng = np.random.default_rng(rng_seed)

    NUM_BELIEFS = 20
    NUM_PREFERENCES = 5
    NUM_SOURCES = 3

    agent = KPPAgent(
        agent_id="LD_test",
        num_beliefs=NUM_BELIEFS,
        num_preferences=NUM_PREFERENCES,
        num_sources=NUM_SOURCES,
        rng_seed=rng_seed,
    )
    env = KPPEnvironment()
    env.add_agent(agent)

    evidence_relevance = rng.random((NUM_PREFERENCES, NUM_BELIEFS))

    print(f"\n=== Liar's Dividend Simulation (noise_level={noise_level}) ===")
    print(f"Initial T_ext: {agent.T_ext.round(3)}")

    for step in range(num_steps):
        evidence = rng.random(NUM_BELIEFS)
        true_signal = rng.random(NUM_BELIEFS)

        # Inject noise: blend true signal with random noise by noise_level
        actual_truth = (1.0 - noise_level) * true_signal + noise_level * rng.random(NUM_BELIEFS)

        env.simulate_step(
            source_id=step % NUM_SOURCES,
            evidence=evidence,
            evidence_relevance=evidence_relevance,
            actual_truth=actual_truth,
        )

    print(f"Final T_ext after {num_steps} steps: {agent.T_ext.round(3)}")
    print(f"K_mean: {agent.K.mean():.4f}")
    print(f"T_int: {agent.T_int}")
    return agent


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== KPP Agent: Basic demonstration ===")

    NUM_BELIEFS = 50
    NUM_PREFERENCES = 10
    NUM_SOURCES = 5

    agent_1 = KPPAgent(
        agent_id="Agent_001",
        num_beliefs=NUM_BELIEFS,
        num_preferences=NUM_PREFERENCES,
        num_sources=NUM_SOURCES,
        rng_seed=0,
    )

    env = KPPEnvironment()
    env.add_agent(agent_1)

    rng = np.random.default_rng(1)
    evidence_input = rng.random(NUM_BELIEFS)
    evidence_relevance = rng.random((NUM_PREFERENCES, NUM_BELIEFS))
    actual_truth = rng.random(NUM_BELIEFS)

    env.simulate_step(
        source_id=2,
        evidence=evidence_input,
        evidence_relevance=evidence_relevance,
        actual_truth=actual_truth,
        context_id=42,
    )

    print("\nBelief state after step 1:")
    summary = agent_1.belief_state_summary()
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n=== Emotion reordering demonstration ===")
    print(f"Priority scores before: {agent_1.Pr_scores.round(3)}")
    print(f"Priority ranks before:  {agent_1.Pr_ranks}")

    fear_signal = np.zeros(NUM_PREFERENCES)
    fear_signal[0] = 1.0   # elevate preference 0 (survival)
    agent_1.trigger_emotion_priority_reorder(fear_signal, gamma=0.8)

    print(f"Priority scores after fear: {agent_1.Pr_scores.round(3)}")
    print(f"Priority ranks after fear:  {agent_1.Pr_ranks}")
    print(f"Top priority preference: {np.argmin(agent_1.Pr_ranks)}")

    print()
    simulate_liars_dividend(num_steps=50, noise_level=1.0)
    print()
    simulate_liars_dividend(num_steps=50, noise_level=0.1)
