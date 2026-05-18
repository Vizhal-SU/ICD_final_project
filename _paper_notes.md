# EE6417 ICD — Project Paper Notes

> Your goal: pick a paper where you can **attach working code** to the report and get the majority of marks from the simulation/implementation rather than pure math exposition.

## Coding Potential Tiers

| Tier | Meaning |
|------|---------|
| 🟢 **S-Tier** | Paper is *built* for code. Algorithm is explicit, results are reproducible via simulation. Code IS the report. |
| 🟡 **A-Tier** | Strong coding component possible; you can simulate key results, but some theory writeup is still needed. |
| 🟠 **B-Tier** | Code can supplement, but the paper's core contribution is theoretical. You'll need to write more math. |
| 🔴 **C-Tier** | Mostly proof-based / conceptual. Code would be cosmetic at best. |

---

## 🟢 S-Tier (Code-First Projects)

---

### 1. Robinson (1951) — Fictitious Play
**What it is:** An iterative algorithm for two-player zero-sum games. Each player repeatedly best-responds to the empirical frequency of the opponent's past moves. Robinson proved this converges to the minimax value.

**What you can do:**
- Implement fictitious play from scratch for arbitrary 2-player matrix games
- Show convergence to Nash equilibrium for zero-sum games (plot empirical frequencies vs. rounds)
- Reproduce Shapley's 1964 counter-example (3×3 non-zero-sum game where it *doesn't* converge)
- Vary game size, compare convergence rates, visualize strategy trajectories
- Extend to smoothed/generalized fictitious play

**Coding potential:** 🟢 **S-Tier** — The entire paper is one algorithm. Code *is* the proof.

---

### 2. Auer et al. (1998) — Adversarial Multi-Armed Bandits (EXP3)
**What it is:** The EXP3 algorithm for the non-stochastic (adversarial) bandit setting. The learner picks arms, observes only the chosen arm's reward, and an adversary sets rewards. EXP3 achieves O(√(Tn log n)) regret.

**What you can do:**
- Implement EXP3 and EXP3.P (with high-probability bounds)
- Simulate against various adversary types: oblivious, adaptive, stochastic
- Plot cumulative regret vs. T, vary number of arms
- Compare with UCB (stochastic baseline) to show when adversarial algorithms are needed
- Reproduce the theoretical regret bound empirically

**Coding potential:** 🟢 **S-Tier** — Algorithm is fully specified. Entire report can be driven by experiments.

---

### 3. Hart & Mas-Colell (2000) — Regret Matching → Correlated Equilibrium
**What it is:** A simple adaptive procedure (regret-matching) where players switch strategies proportionally to regret. If all players do this, the empirical play converges to the set of correlated equilibria.

**What you can do:**
- Implement regret-matching for 2-player and n-player normal-form games
- Show convergence to correlated equilibrium in classic games (Prisoner's Dilemma, Battle of the Sexes, Chicken)
- Compare the resulting correlated equilibrium to Nash equilibria of the same game
- Visualize the simplex trajectory of mixed strategies converging
- Vary learning rates / exploration and measure convergence speed

**Coding potential:** 🟢 **S-Tier** — Algorithm is 10 lines of pseudocode. Rich simulation possibilities.

---

### 4. Roughgarden (2001) — Price of Anarchy in Selfish Routing
**What it is:** Quantifies inefficiency of selfish routing in networks. Proves PoA ≤ 4/3 for linear latency functions. Uses Pigou's example and Braess's paradox.

**What you can do:**
- Build a network flow simulator with selfish routing (Wardrop equilibrium via Frank-Wolfe)
- Compute social optimum vs. Nash flow, measure PoA across random networks
- Reproduce Braess's paradox: show adding an edge *increases* total latency
- Sweep over latency function families (linear, polynomial) and plot PoA bounds
- Generate random graphs, compute PoA distribution

**Coding potential:** 🟢 **S-Tier** — Network simulation is very visual and code-heavy.

---

## 🟡 A-Tier (Strong Coding + Some Theory)

---

### 5. Blackwell (1954) — Approachability
**What it is:** Generalizes minimax to vector-valued payoffs. Defines when a target convex set is "approachable" in repeated play. The approachability strategy projects the running average payoff onto the target set and plays a halfspace strategy.

**What you can do:**
- Implement Blackwell's approachability algorithm for 2D/3D vector payoff games
- Visualize the average payoff vector converging to the target set over rounds
- Show connection to regret minimization (derive Regret Matching from approachability)
- Demonstrate in a concrete example (e.g., calibration as approachability)

**Coding potential:** 🟡 **A-Tier** — Good simulation, but you need to understand and explain the geometry.

---

### 6. Foster & Vohra (1997) — Calibrated Learning → Correlated Equilibrium
**What it is:** If all players use calibrated forecasting and best-respond, empirical play converges to correlated equilibria.

**What you can do:**
- Implement a calibrated forecasting algorithm
- Simulate a repeated game where players use calibrated learning
- Show convergence to correlated equilibrium empirically
- Compare with regret-matching (Hart & Mas-Colell) on the same games

**Coding potential:** 🟡 **A-Tier** — Calibration algorithm is implementable but conceptually heavier than regret-matching.

---

### 7. Foster & Vohra (1998) — Asymptotic Calibration
**What it is:** Proves randomized forecasters can achieve calibration against adversarial Nature ($\epsilon$-calibration as T → ∞). No deterministic strategy can.

**What you can do:**
- Implement the randomized calibration algorithm
- Plot calibration error vs. T for various discretizations
- Show that deterministic strategies fail (adversary exploits them)
- Demonstrate the game-theoretic minimax construction

**Coding potential:** 🟡 **A-Tier** — Nice simulation paper but the proof machinery is nontrivial.

---

### 8. Kakade & Foster (2008) — Deterministic Calibration → Nash Equilibrium
**What it is:** Shows deterministic *weakly* calibrated forecasts exist. If all players best-respond to a public deterministic forecast, empirical play converges to convex hull of Nash equilibria.

**What you can do:**
- Implement deterministic weak calibration algorithm
- Simulate the learning process with public forecast
- Show convergence to Nash equilibrium (vs. correlated equilibrium in Foster-Vohra)
- Compare randomized calibration vs. deterministic weak calibration

**Coding potential:** 🟡 **A-Tier** — Good coding opportunity, but dense theoretical backdrop.

---

### 9. Goldberg et al. (2001) — Competitive Auctions for Digital Goods
**What it is:** Designs truthful auctions for unlimited-supply goods. Benchmark: optimal single fixed-price revenue. No deterministic auction is competitive; randomized ones are.

**What you can do:**
- Implement the random sampling auction (RSOP: Random Sampling Optimal Price)
- Simulate with various bid distributions, measure competitive ratio
- Compare deterministic vs. randomized mechanisms
- Show that no deterministic truthful auction achieves constant competitive ratio

**Coding potential:** 🟡 **A-Tier** — Auction simulation is very doable, but you need to explain the truthfulness proofs.

---

### 10. Blum & Hartline (2005) — Near-Optimal Online Auctions for Digital Goods
**What it is:** Online posted-price auction achieving constant competitive ratio of optimal offline revenue for digital goods, without knowing bid range.

**What you can do:**
- Implement the online pricing algorithm
- Simulate with adversarial and stochastic bid sequences
- Plot revenue ratio vs. offline optimum as function of T
- Compare with Goldberg et al. (offline) and Wu et al. (online)

**Coding potential:** 🟡 **A-Tier** — Algorithm is clean and simulatable.

---

### 11. Wu et al. (2002) — Incentive-Compatible Online Auctions for Digital Goods
**What it is:** Online auction for digital goods where bidders arrive sequentially. Randomized mechanism achieving competitive ratio as function of bid range h.

**What you can do:**
- Implement the online mechanism
- Simulate competitive ratio vs. number of bidders and bid range
- Compare with Goldberg (offline) and Blum (improved online)

**Coding potential:** 🟡 **A-Tier** — Similar implementation flavor to Goldberg/Blum papers.

---

### 12. Muthirayan et al. (2020) — Mechanism Design for Demand Response
**What it is:** Self-Reported Baseline Mechanism (SRBM) for demand response. Agents report baseline consumption and marginal utility; mechanism makes truthful reporting dominant strategy.

**What you can do:**
- Simulate the SRBM with heterogeneous agents (different baselines, utility functions)
- Show that truthful reporting dominates inflation strategies
- Compare SRBM vs. naive baseline-estimation approaches
- Sweep over population sizes, load reduction targets, penalty prices

**Coding potential:** 🟡 **A-Tier** — Applied mechanism design, very simulatable. Good if you like energy systems.

---

### 13. Hajek (2006) — VCG-Kelly Mechanism
**What it is:** Combines Kelly's simple 1D bids with VCG payments for network resource allocation. Achieves efficient allocation under strategic behavior.

**What you can do:**
- Simulate network with strategic users submitting 1D bids
- Compare Kelly mechanism (price-anticipating) vs. VCG-Kelly (truthful)
- Show efficiency loss under Kelly vs. near-optimality under VCG-Kelly
- Vary number of users, network topology

**Coding potential:** 🟡 **A-Tier** — Network simulation + mechanism comparison.

---

## 🟠 B-Tier (Theory-Heavy, Code Supplements)

---

### 14. Blum et al. (2005) — Mechanism Design via Machine Learning
**What it is:** Formal reduction from mechanism design to algorithm design via sample complexity. If you can solve the pricing problem, you can build a near-optimal truthful mechanism (given enough bidders).

**What you can do:**
- Implement the reduction for digital goods / attribute auctions
- Show empirically how sample complexity scales
- But the core contribution is the *theorem* (the reduction itself)

**Coding potential:** 🟠 **B-Tier** — You can simulate, but the paper's value is the theoretical reduction.

---

### 15. Hartline (2006) — Knapsack Auctions
**What it is:** Truthful mechanism for knapsack-constrained allocation (e.g., ad slots). Achieves constant approximation to optimal pricing.

**What you can do:**
- Implement knapsack auction and compare revenue to optimal pricing
- Simulate with random object sizes and valuations
- But the mechanism design proof is the core

**Coding potential:** 🟠 **B-Tier** — Implementable but the paper is mostly about the approximation guarantee proof.

---

### 16. Groves (1973) — Incentives in Teams
**What it is:** Foundational mechanism design. Shows how to design compensation rules so self-interested subunit managers make globally optimal decisions. Basis for VCG mechanisms.

**What you can do:**
- Simulate a multi-agent resource allocation with Groves mechanism
- Show truthful reporting is dominant strategy
- Compare with naive reporting schemes

**Coding potential:** 🟠 **B-Tier** — Simple mechanism, so code is straightforward but thin. Report would lean on theory.

---

### 17. Low (2017) — Mechanism Design for Electricity Markets
**What you can do:**
- Simulate the proposed mechanism for electricity market pricing
- Compare with standard market clearing mechanisms

**Coding potential:** 🟠 **B-Tier** — Domain-specific, moderate coding.

---

### 18. Low (2021) — Pricing Flexibility
**What you can do:**
- Simulate flexible pricing models for distributed energy resources
- Compare pricing strategies

**Coding potential:** 🟠 **B-Tier** — Applied, some simulation possible.

---

## 🔴 C-Tier (Pure Theory)

---

### 19. Gibbard (1973) — Manipulation of Voting Schemes
**What it is:** Impossibility theorem: any non-dictatorial voting rule with ≥3 outcomes is manipulable. The Gibbard-Satterthwaite theorem.

**What you can do:**
- Enumerate small voting games and show manipulation opportunities
- But the paper is a *proof* of impossibility — there's no algorithm to implement

**Coding potential:** 🔴 **C-Tier** — Fundamentally a proof-based paper. Code would just verify small cases.

---

### 20. Harsanyi (1995) — Games with Incomplete Information
**What it is:** The Harsanyi transformation: models incomplete information as imperfect information via Nature's move. Introduces Bayesian Nash Equilibrium.

**What you can do:**
- Solve small Bayesian games numerically
- But the paper is a conceptual *framework*, not an algorithm

**Coding potential:** 🔴 **C-Tier** — Foundational theory. Very little to code.

---

### 21. Jackson & Sonnenschein (2007) — Overcoming Incentive Constraints
**What it is:** Shows that linking K independent decisions together eliminates incentive constraints as K → ∞. Agents must "budget" their reported preferences.

**What you can do:**
- Simulate linking mechanism for small K
- Show incentive to lie vanishes as K grows
- But the paper's contribution is the limiting theorem

**Coding potential:** 🔴 **C-Tier** — The simulation would be thin; the report would be mostly proof exposition.

---

## My Top Picks For You

| Rank | Paper | Why |
|------|-------|-----|
| **1** | 🟢 **Auer — EXP3 (Adversarial Bandits)** | Algorithm is fully specified, experiments are rich, very visual plots. You can fill 6-8 pages with regret curves, adversary comparisons, and ablations. Ties into your ML/online learning background. |
| **2** | 🟢 **Hart & Mas-Colell — Regret Matching** | Dead-simple algorithm, beautiful convergence plots on the strategy simplex. Extend to 3+ player games for bonus points. |
| **3** | 🟢 **Robinson — Fictitious Play** | Classic, elegant, great for visualizations. Convergence + failure cases (Shapley) make a complete narrative. |
| **4** | 🟢 **Roughgarden — Price of Anarchy** | Network simulations are visually impressive. Braess's paradox is a showstopper demo. |
| **5** | 🟡 **Muthirayan — Demand Response** | Applied, modern, very simulatable. Good if you want something with real-world framing. |
