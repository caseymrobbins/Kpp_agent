"""
Knowledge-Preference-Priority (KPP) Agent Architecture
Agency Calculus Research Program | K.C.M. Robbins | 2026

Version 4 additions (from validation report insights):

  1. Community trust floor: T_ext cannot collapse to zero while the
     community network retains health. The floor is dynamic, computed
     as a function of the community mean trust and network density,
     so it degrades when the community itself fragments.

     T_ext_floor = community_trust_mean * community_network_density

  2. Cognitive bandwidth constraint: dual-channel processing collapses
     under survival priority dominance. Alpha is now multiplied by a
     CognitiveBandwidth term that drops toward zero as survival priority
     pressure rises.

     alpha_effective = alpha(P, Pr) * cognitive_bandwidth(Pr_scores)

  3. Community trust network: agents can be registered to a community.
     KPPCommunity tracks aggregate T_ext health and network density,
     providing the dynamic floor for individual agents.

  4. Misspecified initialization detection: belief_state_summary flags
     agents whose T_int is systematically miscalibrated across contexts,
     surfacing the misspecified Bayesianism risk.

Prior version fixes retained:
  1. Pr_ranks stores actual priority scores, not index positions.
  2. Softmax modifier applied to priority scores, not array indices.
  3. Emotion reordering perturbs P directly then re-derives ranks.
  4. Attention filter dot product dimensions corrected and made explicit.
  5. Action utility computed per preference dimension, not as scalar.
  6. Missing list initializations restored.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Community Trust Network
# ---------------------------------------------------------------------------

class KPPCommunity:
    """
    Tracks aggregate external trust health across a population of agents,
    providing a dynamic community trust floor for individual T_ext values.

    Floor equation:
        T_ext_floor = community_trust_mean * community_network_density

    A static floor is too optimistic. When the community network itself
    fragments under sustained epistemic stress, the floor degrades with it.
    This models the empirical reality that community epistemology is itself
    vulnerable to extraction: destroying trust in community knowledge sources
    attacks the T_ext network, not just individual content beliefs.
    """

    def __init__(
        self,
        community_id: str,
        initial_network_density: float = 0.8,
        density_decay_rate: float = 0.005,
        density_recovery_rate: float = 0.002,
    ):
        self.community_id = community_id
        self.agents: List["KPPAgent"] = []
        self.network_density = initial_network_density
        self.density_decay_rate = density_decay_rate
        self.density_recovery_rate = density_recovery_rate

    def register_agent(self, agent: "KPPAgent"):
        self.agents.append(agent)
        agent.community = self

    def community_trust_mean(self) -> float:
        if not self.agents:
            return 0.5
        all_trust = np.concatenate([a.T_ext for a in self.agents])
        return float(np.mean(all_trust))

    def trust_floor(self) -> float:
        """
        Dynamic community trust floor.
        Floor = community_trust_mean * network_density
        Both terms bounded [0, 1].
        """
        return self.community_trust_mean() * self.network_density

    def update_network_density(self, epistemic_stress: float):
        """
        Update network density based on environmental epistemic stress.
        epistemic_stress in [0, 1]: 0 = clean signal, 1 = pure noise.
        High stress degrades density; low stress allows gradual recovery.
        """
        if epistemic_stress > 0.5:
            self.network_density = max(
                0.01,
                self.network_density - self.density_decay_rate * epistemic_stress
            )
        else:
            self.network_density = min(
                1.0,
                self.network_density + self.density_recovery_rate * (1.0 - epistemic_stress)
            )

    def summary(self) -> dict:
        return {
            "community_id": self.community_id,
            "num_agents": len(self.agents),
            "network_density": round(self.network_density, 4),
            "community_trust_mean": round(self.community_trust_mean(), 4),
            "trust_floor": round(self.trust_floor(), 4),
        }


# ---------------------------------------------------------------------------
# KPP Agent
# ---------------------------------------------------------------------------

class KPPAgent:
    """
    A computational agent implementing the KPP Architecture with trust meta-layer.
    Belief state: B_t = (K_t, P_t, Pr_t, T_t) where T_t = (T_ext_t, T_int_t)
    """

    def __init__(
        self,
        agent_id: str,
        num_beliefs: int,
        num_preferences: int,
        num_sources: int,
        survival_preference_idx: int = 0,
        beta_priority: float = 1.2,
        learning_rate_alpha: float = 0.1,
        trust_update_beta: float = 0.05,
        internal_trust_eta: float = 0.05,
        pre_commitment_lambda: float = 0.8,
        cognitive_bandwidth_steepness: float = 8.0,
        rng_seed: Optional[int] = None,
    ):
        self.agent_id = agent_id
        self.num_beliefs = num_beliefs
        self.num_preferences = num_preferences
        self.num_sources = num_sources
        self.survival_preference_idx = survival_preference_idx

        rng = np.random.default_rng(rng_seed)

        self.K = rng.random(num_beliefs)
        self.w_k = rng.random(num_beliefs)
        self.P = rng.random(num_preferences)
        self.Pr_scores = self.P.copy()
        self.Pr_ranks = self._derive_ranks(self.Pr_scores)

        self.beta_priority = beta_priority
        self.T_ext = rng.random(num_sources)
        self.T_int: Dict[int, float] = {}
        self._calibration_errors: Dict[int, List[float]] = {}
        self.community: Optional[KPPCommunity] = None

        self.learning_rate_alpha = learning_rate_alpha
        self.trust_update_beta = trust_update_beta
        self.internal_trust_eta = internal_trust_eta
        self.pre_commitment_lambda = pre_commitment_lambda
        self.cognitive_bandwidth_steepness = cognitive_bandwidth_steepness

    def _derive_ranks(self, scores: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(-scores))

    def _softmax_priority_weights(self) -> np.ndarray:
        max_rank = self.num_preferences - 1
        inverted_ranks = max_rank - self.Pr_ranks
        raw_weights = self.P * np.exp(self.beta_priority * inverted_ranks)
        total = np.sum(raw_weights)
        if total == 0:
            return np.ones(self.num_preferences) / self.num_preferences
        return raw_weights / total

    def _cognitive_bandwidth(self) -> float:
        """
        Cognitive bandwidth as a sigmoid function of survival priority pressure.

        CognitiveBandwidth = 1 / (1 + exp(k * (pressure - 0.5)))

        pressure = 1 - (survival_rank / max_rank)
        pressure = 1.0 when survival is top priority -> bandwidth ~ 0.12
        pressure = 0.0 when survival is bottom priority -> bandwidth ~ 0.88

        This formalizes the cognitive load constraint: survival-dominant
        priority stacks collapse dual-channel processing. The threshold
        effect is at pressure = 0.5 (survival in the middle of the stack),
        meaning mild stress does not collapse processing but acute survival
        pressure does.
        """
        survival_rank = int(self.Pr_ranks[self.survival_preference_idx])
        normalized_pressure = 1.0 - (survival_rank / max(self.num_preferences - 1, 1))
        return float(1.0 / (1.0 + np.exp(
            self.cognitive_bandwidth_steepness * (normalized_pressure - 0.5)
        )))

    def _community_trust_floor(self) -> float:
        if self.community is not None:
            return self.community.trust_floor()
        return 0.0

    def _attention_filter(self, evidence_relevance: np.ndarray) -> np.ndarray:
        """
        Attention-weighted, bandwidth-constrained learning rate.

        alpha_eff(P, Pr) = base_alpha * (p' @ evidence_relevance) * CognitiveBandwidth

        evidence_relevance: (num_preferences, num_beliefs)
        Returns: (num_beliefs,) alpha vector
        """
        p_prime = self._softmax_priority_weights()
        attention_weights = p_prime @ evidence_relevance
        max_w = np.max(attention_weights)
        if max_w > 0:
            attention_weights = attention_weights / max_w
        bandwidth = self._cognitive_bandwidth()
        return self.learning_rate_alpha * attention_weights * bandwidth

    def update_dual_channel(
        self,
        source_id: int,
        evidence: np.ndarray,
        evidence_relevance: np.ndarray,
        outcome_validation: float,
    ):
        """
        Dual-channel update: knowledge content and trust calibration.

        Channel 1 (bandwidth-constrained):
            K_{t+1} = K_t + T_ext(source) * alpha_eff * (evidence - K_t) * (1 - w_k)

        Channel 2 (always fires, floor-bounded):
            T_ext_{t+1}(source) = max(floor, T_ext_t(source) + beta * ValidationSignal)

        Channel 2 fires even when Channel 1 is suppressed by low bandwidth
        because source reliability evaluation is a faster, lower-bandwidth
        cognitive operation than full belief updating.

        Under Liar's Dividend conditions, outcome_validation approaches random
        noise, causing T_ext to drift toward 0.5 and lose discriminative power.
        The community floor prevents full collapse while community cohesion persists.
        """
        assert 0 <= source_id < self.num_sources
        assert evidence.shape == (self.num_beliefs,)
        assert evidence_relevance.shape == (self.num_preferences, self.num_beliefs)

        # Channel 1: knowledge update
        alpha_vec = self._attention_filter(evidence_relevance)
        t_ext = self.T_ext[source_id]
        delta_K = t_ext * alpha_vec * (evidence - self.K) * (1.0 - self.w_k)
        self.K = np.clip(self.K + delta_K, 0.0, 1.0)

        # Channel 2: trust recalibration with community floor
        floor = self._community_trust_floor()
        new_trust = self.T_ext[source_id] + self.trust_update_beta * outcome_validation
        self.T_ext[source_id] = np.clip(max(floor, new_trust), 0.0, 1.0)

    def evaluate_internal_trust(
        self,
        context_id: int,
        predicted_shift: float,
        actual_shift: float,
    ):
        """
        Calibrate self-knowledge. Track errors for miscalibration detection.

        T_int_{t+1}(context) = T_int_t(context) + eta * (PredictedShift - ActualShift)
        """
        if context_id not in self.T_int:
            self.T_int[context_id] = 0.5

        error = predicted_shift - actual_shift
        self.T_int[context_id] = np.clip(
            self.T_int[context_id] + self.internal_trust_eta * error, 0.0, 1.0
        )

        if context_id not in self._calibration_errors:
            self._calibration_errors[context_id] = []
        self._calibration_errors[context_id].append(abs(error))
        self._calibration_errors[context_id] = self._calibration_errors[context_id][-20:]

    def miscalibration_risk(self) -> float:
        """
        Aggregate misspecified Bayesianism risk score across all contexts.
        Returns [0, 1]: 0 = well-calibrated, 1 = systematically wrong.
        High score flags potential closed internally-coherent but
        externally-misspecified belief loop.
        """
        if not self._calibration_errors:
            return 0.0
        all_errors = []
        for errors in self._calibration_errors.values():
            all_errors.extend(errors)
        return float(np.mean(all_errors)) if all_errors else 0.0

    def trigger_emotion_priority_reorder(
        self,
        emotion_vector: np.ndarray,
        gamma: float = 0.5,
    ):
        """
        Emotion as fast-channel priority reordering signal.

        Pr_{t+1} = Pr_t + gamma * E_t

        Perturbs Pr_scores directly then re-derives ranks.
        Note: a fear signal elevating survival to rank 0 simultaneously
        collapses cognitive_bandwidth on the next update cycle, modeling
        the documented effect of acute stress on deliberative cognition.
        """
        assert emotion_vector.shape == (self.num_preferences,)
        self.Pr_scores = np.clip(self.Pr_scores + gamma * emotion_vector, 0.0, 1.0)
        self.Pr_ranks = self._derive_ranks(self.Pr_scores)

    def select_action(self, available_actions: List[dict], context_id: int) -> int:
        """
        Deterministic action selection over full belief state.

        a_t = argmax_{a in A} [
            sum_i (p_i' * ExpectedValue_i(a | K_t))
            + lambda * T_int(context) * StabilityValue
        ]
        """
        p_prime = self._softmax_priority_weights()
        t_int = self.T_int.get(context_id, 1.0)

        best_idx, max_utility = -1, float("-inf")
        for idx, action in enumerate(available_actions):
            impact = action["impact_vector"]
            assert impact.shape == (self.num_preferences, self.num_beliefs)
            ev_per_pref = impact @ self.K
            base_utility = float(np.dot(p_prime, ev_per_pref))
            if action.get("exposes_to_context", False):
                penalty = self.pre_commitment_lambda * (1.0 - t_int)
                total_utility = base_utility - penalty
            else:
                total_utility = base_utility
            if total_utility > max_utility:
                max_utility = total_utility
                best_idx = idx
        return best_idx

    def belief_state_summary(self) -> dict:
        bandwidth = self._cognitive_bandwidth()
        survival_rank = int(self.Pr_ranks[self.survival_preference_idx])
        miscal = self.miscalibration_risk()
        return {
            "agent_id": self.agent_id,
            "K_mean": round(float(np.mean(self.K)), 4),
            "K_min": round(float(np.min(self.K)), 4),
            "top_priority_idx": int(np.argmin(self.Pr_ranks)),
            "survival_priority_rank": survival_rank,
            "cognitive_bandwidth": round(bandwidth, 4),
            "T_ext_mean": round(float(np.mean(self.T_ext)), 4),
            "T_ext_spread": round(float(self.T_ext.max() - self.T_ext.min()), 4),
            "community_trust_floor": round(self._community_trust_floor(), 4),
            "T_int": {k: round(v, 4) for k, v in self.T_int.items()},
            "miscalibration_risk": round(miscal, 4),
            "misspecification_flag": miscal > 0.4,
        }


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class KPPEnvironment:
    """
    Simulates macro-environment interacting with KPP Agent populations.
    Tracks epistemic stress and propagates it to community network density.
    """

    def __init__(self):
        self.agents: List[KPPAgent] = []
        self.communities: List[KPPCommunity] = []
        self.step_count: int = 0
        self._stress_history: List[float] = []

    def add_agent(self, agent: KPPAgent):
        self.agents.append(agent)

    def add_community(self, community: KPPCommunity):
        self.communities.append(community)

    def simulate_step(
        self,
        source_id: int,
        evidence: np.ndarray,
        evidence_relevance: np.ndarray,
        actual_truth: np.ndarray,
        context_id: int = 0,
    ):
        self.step_count += 1
        error = float(np.mean(np.abs(evidence - actual_truth)))
        outcome_validation = 1.0 - 2.0 * error
        epistemic_stress = error
        self._stress_history.append(epistemic_stress)

        for community in self.communities:
            community.update_network_density(epistemic_stress)

        for agent in self.agents:
            agent.update_dual_channel(
                source_id, evidence, evidence_relevance, outcome_validation
            )
            rng = np.random.default_rng(self.step_count)
            actions = [
                {"impact_vector": rng.random((agent.num_preferences, agent.num_beliefs)), "exposes_to_context": True},
                {"impact_vector": np.random.default_rng(self.step_count+1).random((agent.num_preferences, agent.num_beliefs)), "exposes_to_context": False},
            ]
            chosen_idx = agent.select_action(actions, context_id)
            t_int_now = agent.T_int.get(context_id, 0.5)
            predicted_shift = 0.0 if t_int_now > 0.5 else 1.0
            actual_shift = (1.0 if chosen_idx == 0 and
                np.random.default_rng(self.step_count+2).random() > 0.8 else 0.0)
            agent.evaluate_internal_trust(context_id, predicted_shift, actual_shift)

    def environment_summary(self) -> dict:
        recent = self._stress_history[-10:] if self._stress_history else [0]
        return {
            "step_count": self.step_count,
            "recent_epistemic_stress_mean": round(float(np.mean(recent)), 4),
            "communities": [c.summary() for c in self.communities],
        }


# ---------------------------------------------------------------------------
# Simulation functions
# ---------------------------------------------------------------------------

def simulate_liars_dividend(
    num_steps: int = 80,
    noise_level: float = 1.0,
    with_community: bool = True,
    rng_seed: int = 42,
) -> Tuple[KPPAgent, KPPEnvironment]:
    """
    Demonstrate Liar's Dividend epistemic saturation with and without
    a dynamic community trust floor.

    Key comparison:
    - WITHOUT community: T_ext loses all discriminative power under pure noise.
    - WITH community: floor prevents full collapse while network density persists,
      but density itself degrades under sustained stress, so the floor is not static.
    """
    rng = np.random.default_rng(rng_seed)
    NB, NP, NS = 20, 5, 3

    agent = KPPAgent("LD_test", NB, NP, NS, survival_preference_idx=0, rng_seed=rng_seed)
    community = KPPCommunity("test_community", initial_network_density=0.8)
    if with_community:
        community.register_agent(agent)

    env = KPPEnvironment()
    env.add_agent(agent)
    if with_community:
        env.add_community(community)

    ev_rel = rng.random((NP, NB))
    tag = "WITH floor" if with_community else "WITHOUT floor"
    print(f"\n=== Liar's Dividend (noise={noise_level}, {tag}) ===")
    print(f"Initial T_ext: {agent.T_ext.round(3)}")
    if with_community:
        print(f"Initial community floor: {community.trust_floor():.3f}")

    for step in range(num_steps):
        evidence = rng.random(NB)
        true_signal = rng.random(NB)
        actual_truth = (1.0 - noise_level)*true_signal + noise_level*rng.random(NB)
        env.simulate_step(step % NS, evidence, ev_rel, actual_truth)

    print(f"Final T_ext:    {agent.T_ext.round(3)}")
    print(f"Discriminative spread: {agent.T_ext.max()-agent.T_ext.min():.3f}")
    if with_community:
        print(f"Final community floor: {community.trust_floor():.3f}")
        print(f"Final network density: {community.network_density:.3f}")
    print(f"Miscalibration risk: {agent.miscalibration_risk():.3f}")
    return agent, env


def simulate_survival_stress(num_steps: int = 60, rng_seed: int = 7) -> KPPAgent:
    """
    Demonstrate cognitive bandwidth collapse under survival priority dominance.

    A fear signal elevates survival to rank 0, collapsing alpha toward zero.
    High-quality evidence fails to update knowledge because bandwidth is
    consumed by survival-relevant processing. This operationalizes the
    cognitive load constraint from the validation report.
    """
    rng = np.random.default_rng(rng_seed)
    NB, NP, NS = 30, 6, 4

    agent = KPPAgent("stress_test", NB, NP, NS, survival_preference_idx=0, rng_seed=rng_seed)
    env = KPPEnvironment()
    env.add_agent(agent)
    ev_rel = rng.random((NP, NB))

    print("\n=== Cognitive Bandwidth: Survival Stress Test ===")
    print(f"Initial bandwidth: {agent._cognitive_bandwidth():.3f}")

    for step in range(20):
        evidence = rng.random(NB)
        truth = np.clip(evidence + rng.normal(0, 0.05, NB), 0, 1)
        env.simulate_step(step % NS, evidence, ev_rel, truth)
    k_after_normal = agent.K.mean()
    bw_normal = agent._cognitive_bandwidth()
    print(f"After 20 normal steps - K_mean: {k_after_normal:.4f}  bandwidth: {bw_normal:.3f}")

    fear = np.zeros(NP)
    fear[agent.survival_preference_idx] = 1.0
    agent.trigger_emotion_priority_reorder(fear, gamma=0.9)
    print(f"\nFear applied. Survival rank: {agent.Pr_ranks[agent.survival_preference_idx]}")
    print(f"Bandwidth after fear: {agent._cognitive_bandwidth():.3f}")

    for step in range(40):
        evidence = rng.random(NB)
        truth = np.clip(evidence + rng.normal(0, 0.02, NB), 0, 1)
        env.simulate_step(step % NS, evidence, ev_rel, truth)
    k_after_stress = agent.K.mean()
    print(f"After 40 stress steps - K_mean: {k_after_stress:.4f}  bandwidth: {agent._cognitive_bandwidth():.3f}")
    print(f"Knowledge delta during stress: {k_after_stress - k_after_normal:+.4f}")
    print(f"(Near 0: high-quality evidence rejected due to bandwidth collapse)")
    return agent


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 62)
    print("KPP Agent v4: Community Trust Floor + Cognitive Bandwidth")
    print("=" * 62)

    NB, NP, NS = 50, 10, 5
    community = KPPCommunity("main_community", initial_network_density=0.75)
    agent_1 = KPPAgent("Agent_001", NB, NP, NS, survival_preference_idx=0, rng_seed=0)
    community.register_agent(agent_1)

    env = KPPEnvironment()
    env.add_agent(agent_1)
    env.add_community(community)

    rng = np.random.default_rng(1)
    env.simulate_step(2, rng.random(NB), rng.random((NP, NB)), rng.random(NB), context_id=42)

    print("\nBelief state after step 1:")
    for k, v in agent_1.belief_state_summary().items():
        print(f"  {k}: {v}")

    print("\nEnvironment summary:")
    for k, v in env.environment_summary().items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 62)
    simulate_liars_dividend(80, noise_level=1.0, with_community=True)
    simulate_liars_dividend(80, noise_level=1.0, with_community=False)
    simulate_liars_dividend(80, noise_level=0.1, with_community=True)

    print("\n" + "=" * 62)
    simulate_survival_stress()

    print("\n=== Emotion Reorder ===")
    da = KPPAgent("emo_demo", 10, 5, 3, survival_preference_idx=0, rng_seed=99)
    print(f"Bandwidth before: {da._cognitive_bandwidth():.3f}")
    fear = np.zeros(5); fear[0] = 1.0
    da.trigger_emotion_priority_reorder(fear, gamma=0.9)
    print(f"Bandwidth after fear: {da._cognitive_bandwidth():.3f}")
    print(f"(Near 0 = survival dominates = dual-channel collapses)")
