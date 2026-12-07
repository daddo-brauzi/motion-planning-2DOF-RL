# Motion Planning for a Planar 2-DOF Arm with Reinforcement Learning

<p align="center">
  <img src="media/animation_Qp.gif" width="440" alt="Greedy policy learned by Dyna-Q+: the arm reaches the goal (star) avoiding the green obstacles">
</p>

A planar two-link arm must bring its end effector to a goal position **in the minimum number of
steps, without touching circular obstacles**, learning only from interaction with the environment
(no inverse kinematics, no explicit planner). The problem is solved in two ways:

1. **Tabular methods** on a discretized joint space: SARSA(λ), Dyna-Q+ and Double Q-learning.
2. **Function approximation** on the continuous joint space: semi-gradient SARSA(λ) with a linear
   approximator and tile-coding features.

## Highlights

- **Three tabular algorithms compared on the same environment**: on-policy with eligibility
  traces (SARSA(λ), dutch traces), model-based planning with an exploration bonus (Dyna-Q+),
  and bias-reduced off-policy learning (Double Q-learning).
- **Continuous state space** handled with tile coding (36 offset tilings) and state–action
  features built with a Kronecker product, stored as sparse vectors.
- **Fast collision checking**: a first symbolic version (`solve` on the circle–segment
  intersection) was the training bottleneck; it was replaced by a closed-form point-to-segment
  distance using vector operations only.

## Problem formulation

<p align="center">
  <img src="media/robot_sketch.png" width="220" alt="2-DOF arm: links L1, L2 and joint angles q1, q2">
</p>

**Kinematics** (link lengths $`L_1 = 3`$, $`L_2 = 5`$):

```math
x_1 = L_1 \cos q_1, \quad y_1 = L_1 \sin q_1, \qquad
x_2 = x_1 + L_2 \cos(q_1 + q_2), \quad y_2 = y_1 + L_2 \sin(q_1 + q_2)
```

- **State**: joint angles $`s = (q_1, q_2) \in [0, 2\pi)^2`$.
- **Actions**: each joint moves by one step $`\tau = 2\pi/32`$ backward, forward, or stays:
  $`q_{i,k+1} = q_{i,k} + \tau\, a_{i,k}`$ with $`a_{i,k} \in \{-1, 0, 1\}`$, i.e. 3 × 3 = 9 actions.
- **Reward**: −1 per step (minimum-time task, episodic). Hitting an obstacle gives a large
  negative reward and resets the arm to the initial configuration.
- **Goal**: a collision-free configuration chosen on the grid, so that it is reachable.

## Collision checking

Obstacles are circles $`(c_i, r_i)`$. A link with end points $`p_a, p_b`$ collides with an
obstacle if the distance between the center $`c`$ and the segment is smaller than the radius.
The closest point of the segment is obtained by minimizing a convex quadratic in $`t`$:

<p align="center">
  <img src="media/distance_point_segment.png" width="300" alt="Point-to-segment distance">
</p>

```math
t^* = \mathrm{clamp}_{[0,1]}\!\left(\frac{(c - p_a)^\top v}{v^\top v}\right), \qquad v = p_b - p_a, \qquad
d = \lVert c - (p_a + t^* v) \rVert
```

## 1. Tabular methods

Joint space discretized in a 32 × 32 grid (1024 states, 9 actions). All three algorithms use
ε-greedy exploration with ε decaying at every step from 0.4 to 0.05 (β = 0.99999), γ = 1,
5000 episodes, a fixed random seed for each algorithm.

| Algorithm | Type | Key parameters |
|---|---|---|
| SARSA(λ) | on-policy TD, dutch eligibility traces | α = 0.1, λ = 0.1 |
| Dyna-Q+ | Q-learning + planning on a learned model, bonus κ√τ for long-untried actions | α = 0.01, κ = 0.01, 20 planning updates per step |
| Double Q-learning | two estimates to reduce maximization bias | α = 0.01 |

<p align="center">
  <img src="media/tabular_rewards_first100.png" width="49%" alt="Returns in the first 100 episodes">
  <img src="media/tabular_values.png" width="49%" alt="Learned value functions">
</p>

- **Learning speed**: the first episodes are extremely long, because without any knowledge of the
  obstacles the agent collides and restarts many times. Mean return over episodes 90–100:
  −3.2·10² for Dyna-Q+ (every real step is followed by 20 simulated updates on the learned model),
  −1.0·10³ for SARSA(λ), −1.5·10⁴ for Double Q-learning. Over the last 100 episodes SARSA(λ) and
  Dyna-Q+ both settle around −125 (exploration with ε = 0.05 included).
- **Learned values**: with reward −1 per step and γ = 1, the value of a state is minus the number
  of steps to the goal. For Dyna-Q+ the value of the start state is −26.3, and its greedy policy
  indeed reaches the goal in 27 steps (animation above). States never visited during training
  keep their initial value 0.
- **On-policy vs off-policy**: SARSA(λ) gives a lower value at the start state (−45.4) and a
  slightly longer greedy path (31 steps). Being on-policy, it learns the value of the ε-greedy
  policy it actually follows, random moves and the collisions they cause included, while Q-learning
  methods estimate the value of the greedy policy.
- **Double Q-learning did not converge in 5000 episodes**: its greedy policy does not reach the
  goal, and the value of the start state (−21.1) is better than any path actually found (the best
  episode of all three algorithms takes 27 steps). The Q-tables are still biased toward their
  initial value 0: with α = 0.01 split between two tables, no eligibility traces and no planning,
  Double Q propagates information much more slowly than the other two methods.

## 2. Function approximation

Linear approximator $`\hat q(s, a, \mathbf w) = \mathbf w^\top \mathbf x(s, a)`$, updated with
semi-gradient SARSA(λ) and accumulating traces:

```math
\delta_t = R_{t+1} + \gamma\, \hat q(S_{t+1}, A_{t+1}, \mathbf w_t) - \hat q(S_t, A_t, \mathbf w_t), \qquad
\mathbf z_t = \gamma \lambda\, \mathbf z_{t-1} + \mathbf x(S_t, A_t), \qquad
\mathbf w_{t+1} = \mathbf w_t + \alpha\, \delta_t\, \mathbf z_t
```

- **Tile coding**: 36 tilings of 7 × 7 cells over $`[0, 2\pi)^2`$ → binary state features
  $`\bar{\mathbf x}(s)`$ with 1764 entries (one active per tiling).
- **State–action features**: $`\mathbf x(s, a) = \big(I_{|A|} \otimes \bar{\mathbf x}(s)\big)_{:,a}`$,
  i.e. the state features placed in the block of action $`a`$ → 15 876 weights in total.
- α = 10⁻³, λ = 0.1, ε from 0.2 to 0.01, 5000 episodes.

<p align="center">
  <img src="media/fa_rewards_first300.png" width="49%" alt="Returns in the first 300 episodes">
  <img src="media/fa_trajectory_cos_sin.png" width="49%" alt="Joint trajectory of the greedy policy">
</p>

<p align="center">
  <img src="media/fa_q_and_policy.png" width="90%" alt="Approximated Q for two actions and greedy policy over the joint space">
</p>

- The greedy policy reaches the goal in about 30 steps (joint trajectory, top right, shown as
  cosine and sine to avoid the artificial jump at 2π).
- The approximated Q (bottom) is piecewise constant, a direct consequence of binary tile-coding
  features; smoother features (e.g. Gaussian radial basis functions) would be needed for
  gradient-based policy methods.

## How to run

**Requirements:** MATLAB R2021a or newer (no toolboxes needed).

- **Tabular methods**: run `scripts/tabular/train_tabular.m` section by section (environment,
  SARSA(λ), Dyna-Q+, Double Q, greedy roll-out). Results are saved in `results/`.
  `scripts/tabular/compare_tabular.m` plots the comparison and `scripts/tabular/animate_policy.m`
  animates a learned greedy policy (optionally exporting a GIF), both from the saved results,
  without retraining.
- **Function approximation**: run `scripts/function_approx/train_sarsa_tile_coding.m`.

Each algorithm section sets its own random seed, so results are reproducible and each section can be re-run on its own.

## Repository structure

```
motion-planning-2DOF-RL/
├── scripts/
│   ├── common/             # environment definition, collision checking, robot drawing
│   ├── tabular/            # discretized joint space: 3 algorithms, comparison, animation
│   └── function_approx/    # continuous joint space: tile coding, SARSA(λ)
├── results/                # learned Q-tables of the tabular methods (.mat)
├── media/                  # figures used in this README
└── docs/
    └── slides.pdf          # project presentation
```

## References

- R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018
  (SARSA(λ), Dyna-Q+, Double Q-learning, tile coding).
- Project presentation: [`docs/slides.pdf`](docs/slides.pdf).
