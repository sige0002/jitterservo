# Timing and controller equations

JitterServo analyzes deviations around a fixed equilibrium. It requires full state measurements at sample instants, a known held input, and a linear time-invariant plant

$$
\dot{x}(t)=A x(t)+B u(t).
$$

The continuous matrices have shapes `A[n,n]` and `B[n,m]`. A row in a timing trace represents a complete control cycle. Python accepts seconds and the CLI reads milliseconds.

## 1. Match the clock

### One outstanding command

`Loop(plant, delays_s)` models this sequence.

1. At time $t_k$, measure $x_k$. The plant is holding $u_{k-1}$.
2. Compute $u_k$ from $x_k$ and $u_{k-1}$. The current delay realization is unknown to the controller.
3. The plant continues to apply $u_{k-1}$ until $t_{k+1}=t_k+h_k$.
4. At arrival, apply $u_k$ and take the next state sample.

The duration $h_k>0$ includes both transport directions and processing. This is the synchronous sampler/hold structure in [Kameoka and Hosoe, 2022, Eqs. 3–13](https://www.jstage.jst.go.jp/article/sicetr/58/9/58_420/_pdf/-char/ja).

### Fixed sampling period

`Loop(plant, delays_s, period_s=T)` models a sample every $T$ seconds. At sample $k$, the plant holds $u_{k-1}$ for $\tau_k$ seconds, then $u_k$ for $T-\tau_k$. Require $0\le\tau_k\le T$. At an exact deadline, the delivery becomes the held command at the following sample. The implementation rejects out-of-period delays.

Neither model describes a generic network stack with packet reordering, dropped commands, multiple requests in flight or inference overlapping an action queue. A policy predicting a sequence of future actions may need a separate queue model. Check which command actually affects the plant during each interval before choosing a clock.

## 2. Build an exact zero-order hold

The matrix exponential gives the sampled state map even when $A$ is singular.

$$
\exp\left(h
\begin{bmatrix} A & B \\ 0 & 0 \end{bmatrix}\right)
=\begin{bmatrix} \Phi(h) & \Gamma(h) \\ 0 & I \end{bmatrix}.
$$

Append the previously applied command to the physical state. Define $z_k=[x_k^T,u_{k-1}^T]^T$. For each distinct observed duration $i$, $z_{k+1}=D_i[z_k^T,u_k^T]^T$.

In the one-request case,

$$
D_i=\begin{bmatrix}
\Phi(h_i) & \Gamma(h_i) & 0 \\
0 & 0 & I
\end{bmatrix}.
$$

In the fixed-period case,

$$
D_i=\begin{bmatrix}
\Phi(T) & \Gamma(T)-\Gamma(T-\tau_i) & \Gamma(T-\tau_i)\\
0 & 0 & I
\end{bmatrix}.
$$

A finite distribution $p_i$ comes from frequencies or normalized positive weights. Identical delays are combined. No histogram bins, upper clipping or tail fitting are applied. Representativeness and sampling error remain the caller's responsibility.

## 3. Synthesize feedback

The nominal model assumes the mode is independent of the current augmented state and identically distributed over steps. The infinite-horizon objective sums expected per-sample costs. It gives each sample equal weight regardless of wall-clock duration.

$$
\ell_k=x_k^T Q x_k+u_k^T R u_k+(u_k-u_{k-1})^T S (u_k-u_{k-1}).
$$

Use positive definite $Q,R$ and positive semidefinite $S$. $S=0$ by default. Large weights discourage a motion but do not enforce a hard limit. In the order `[x, held, next]` the cost matrix is

$$
C=\begin{bmatrix}
Q & 0 & 0\\
0 & S & -S\\
0 & -S & R+S
\end{bmatrix}.
$$

Start with $P_0=0$. If the next-step value is $z^T P z$, the Bellman minimand is a quadratic form in $(z,u)$.

$$
H=C+\sum_i p_i D_i^T P D_i
=\begin{bmatrix}H_{zz}&H_{zu}\\H_{uz}&H_{uu}\end{bmatrix}.
$$

Minimizing over the new input gives

$$
K=H_{uu}^{-1}H_{uz},\qquad u_k=-K z_k,\qquad
P_{\mathrm{next}}=H_{zz}-H_{zu}K.
$$

The implementation solves linear systems and checks the positive definiteness of $H_{uu}$. The expected product retains the correlations between the new-input and held-input matrices. Replacing each matrix by its mean would lose these terms.

Iteration stops at a relative Frobenius change of $10^{-11}$ by default. A failed iteration or failed independent closed-loop check raises `DesignError`. Failure of this numerical solver does not establish impossibility of control.

## 4. Check a fixed gain

Let $G=[I,-K^T]^T$ and $F_i=D_iG$. The mean transition is $\sum_i p_iF_i$. The uncentered second moment $X_k=E[z_k z_k^T]$ propagates under

$$
X_{k+1}=\sum_i p_iF_i X_k F_i^T.
$$

The spectral radius of the corresponding matrix $\sum_i p_i(F_i\otimes F_i)$ is denoted by ρ₂ in the report. It must be below one for exponential mean-square stability at the sample instants. The spectral radius of the mean transition can be below one even when ρ₂ exceeds one. See [Hosoe's aperiodic control model](https://arxiv.org/abs/2203.03207).

The fixed-policy value satisfies a stochastic Lyapunov equation.

$$
L=G^T C G+\sum_i p_iF_i^T L F_i.
$$

For a discrete impulse entering the physical state through $W$ and zero direct feedthrough, the report computes

$$
\Vert\mathcal{G}\Vert_2^2=\operatorname{tr}(W^T L_{xx}W).
$$

$W=I$ by default. This is the summed expected weighted output energy for unit impulses in each disturbance channel. It depends on units, costs and the disturbance map. Compare H₂ across policies on the same plant and timing law. This specialization follows the stochastic H₂ framework of [Hosoe, Okamoto and Hagiwara](https://arxiv.org/abs/2209.03606).

For small augmented models the program uses a dense matrix lift. Above dimension 12 it uses matrix-free eigenvalue and Lyapunov iterations. All modes share one diagonal similarity transformation to reduce numerical scaling problems. An estimate within $10^{-8}$ of one is marked `boundary`. An ill-conditioned computation can still be unreliable, particularly near that threshold. The solver checks numerical residuals and compares $P$ against $L$. No floating-point check is a formal certificate.

## 5. Stress a fixed gain with repeated delays

The stress model redraws an independent delay with probability $1-r$ and repeats the previous value with probability $r$. Its transition matrix is

$$
T_{ij}=r\,\mathbf{1}_{i=j}+(1-r)p_j.
$$

Initialize the delay mode from $p$. The marginal delay law stays $p$ at every step, even at $r=1$, where each run stays at its first delay. At intermediate values the total probability of seeing the same delay twice includes coincidental redraws. The slider is a scenario parameter. A measured lag-one correlation alone does not identify a Markov model.

For $X_i(k)=E[z_kz_k^T\mathbf{1}_{\mathrm{mode}=i}]$,

$$
X_j(k+1)=\sum_i T_{ij} F_i X_i(k) F_i^T.
$$

`burst_radius` computes the spectral radius of this block map. The report uses dense or matrix-free calculations depending on the number of modes. For more than 4,096 lifted coordinates, the default untuned report omits the extra correlated radii. Use `--full-stress` to include them. The finite-horizon energy curves still use every observed delay.

`forecast` computes $E[x_k^T Q x_k]$. The HTML divides by the initial energy, plots samples 0 through 30 and floors the vertical log scale at $10^{-15}$. A finite-time curve can fall before a slowly unstable mode dominates. Read ρ₂ for asymptotic behavior. Ordered replay instead propagates the actual held-out delay sequence once.

## 6. Optional fixed-gain search

`--persistence 0.8` tests a finite family of gains. For synthesis only, mix the training histogram with a point mass at the largest observed training delay. The default mixture fractions are 0, 0.05, …, 1. Compute each candidate's H₂ on the original training histogram. In ascending order of that cost, screen candidates on the original distribution at persistence values 0, 0.1, … through the requested setting, including the exact endpoint. Return the first passing gain. The held-out trace is evaluated after selection.

This search is a heuristic added by JitterServo. Some plants favor different delay patterns. The result applies to the evaluated grid, with no bound on intermediate settings, future timing laws, actuator constraints or continuous motion between samples.
