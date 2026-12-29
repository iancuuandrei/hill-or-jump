# Mathematical Model — `hill-or-jump`

> **How to read this document:** Start with the **Quick Symbol Cheat Sheet** below if you want the physical meaning of every variable before reading the theorems. **34 core results** below are **machine-checked in Lean 4** ([`lean/HillOrJump/`](../lean/HillOrJump/) — `0 sorry`, standard axioms only, audited via [`VerifyAxioms.lean`](../lean/HillOrJump/VerifyAxioms.lean)), and every analytical formula is numerically verified in FP64 in [`tests/test_theory.py`](../tests/test_theory.py).

## Machine-Checked Lean 4 Certificate

| Lean 4 Module | Formalized Theorems (`0 sorry`) | Math Reference |
| :--- | :--- | :--- |
| [`EscapeThreshold.lean`](../lean/HillOrJump/EscapeThreshold.lean) | 3-jet indistinguishability, local instability, exact derivative factorization, Lambert threshold equivalence, exact escape iff, spurious interior minimum, no uniform Gaussian rule, Golden-Ratio global optimality, decay lifetime window (11 theorems) | Theorem 1.1, Corollaries 1.2–1.3 |
| [`AnisotropicHill.lean`](../lean/HillOrJump/AnisotropicHill.lean) | Cauchy–Schwarz critical curvature & exact eigenvector equality, rank-1 exact onset, general rank $r$ Morse-index bound, localized low-rank corollary, zero transverse force, transverse leakage equation, separable nonlocal probe decidability (7 theorems) | Theorem 1.4, Proposition 3.2(3) |
| [`PersistenceAndEqM.lean`](../lean/HillOrJump/PersistenceAndEqM.lean) | Memoryless 2-cycle impossibility, retention threshold bounds, narrow-passage corridor threshold & equilibrium existence, EqM target & reversed $\gamma$ identity, contrastive margin bound, exact SE(2) invariance of all 4 canonical features, exponential-tilt covariance identity, Fisher information identity $`I(\lambda) = \beta^2 \mathrm{Var}_{p_\lambda}[B] \ge 0`$ (9 theorems) | Theorem 2(ii)/(iii.3)/(v), Propositions 4.2(1), 4.3 (margin), 4.4, 4.5(1), 4.6 |
| [`AdaptiveForgetting.lean`](../lean/HillOrJump/AdaptiveForgetting.lean) | Pathwise dominance of the sign gate $\lambda^* = \mathbf{1}[\langle f_j, \hat t \rangle \ge 0]$ along a 1D monotone route coordinate, success-before-return inclusion, constant-retention failure under forward re-intersection, macrostate reachability iff, adaptive forgetting dominance over all constants, separation non-emptiness, predetermined exponential-lifetime iff (7 theorems) | Theorem 2.5 (H3) |

> **Formalization scope note:** Continuum PDE/SDE, implicit-function-theorem, and nonparametric asymptotic results (`Theorem 1.5`, `Proposition 1.6`, `Theorem 2(i)/(iv)`, `Proposition 3.1`, `Proposition 3.2(1)–(2)`, `Proposition 4.1`, `Proposition 4.2(2)–(3)`, `Proposition 4.3(1)–(2)`, `Proposition 4.5(2)–(4)`) are proved analytically below and numerically verified in FP64 in [`tests/test_theory.py`](../tests/test_theory.py); they are **not** claimed as Lean-formalized theorems.

---

## Quick Symbol Cheat Sheet

| Symbol | Plain-English Meaning |
| :--- | :--- |
| $E(z)$ or $E_\theta(x, z)$ | Frozen scalar energy landscape (low = valid smooth path, high = collision/bad path) |
| $u$ | 1D displacement along an escape direction away from a stuck minimum ($u = 0$) |
| $b$ | Distance from the stuck minimum ($u = 0$) to the barrier ridge peak |
| $\kappa$ | Local curvature (stiffness) of the trap bottom, $E''(0) = \kappa > 0$ |
| $V(u)$ or $V_t(z)$ | Deposited repulsive Gaussian hill (metadynamics memory) added to the energy |
| $F = E + V$ | Modified effective energy landscape after adding the memory hill |
| $\sigma$ | Width of the Gaussian hill (must exceed $\rho_c(\alpha) b$ to cross the barrier) |
| $\alpha > 1$ | Curvature multiplier: how strongly the hill flips the bottom from minimum to unstable ($F''(0) = (1 - \alpha)\kappa < 0$) |
| $H = \nabla^2 E$ | Local Hessian matrix; $n_{-}(H)$ is the Morse index (number of unstable / downward directions) |
| $L \in \mathbb{R}^{d \times r}$ | Low-rank precision factor defining a directional rank $r$ ridge $\Lambda = L L^\top$ |

---

## 1. Nonlocal barrier geometry

**Setup.** $E_b(u)=\frac{\kappa}{2}u^2e^{-u^2/b^2}$, $V(u)=\alpha\kappa\sigma^2e^{-u^2/(2\sigma^2)}$, $F=E_b+V$, with $\kappa,b,\sigma>0$ and $\alpha>1$. Let $D=\frac{b^2}{2\sigma^2}-1$ and $x=u^2/b^2$. Dynamics are the exact flow $\dot u=-F'(u)$.

### Theorem 1.1 (Indistinguishability and exact escape width)

**(i)** Every $E_b$ has the same 3-jet $(0,0,\kappa,0)$ at $0$; the first difference is $E_b''''(0)=-12\kappa/b^2$. Also $F''(0)=(1-\alpha)\kappa<0$ for all $\sigma,b$.

**(ii)** $`F' < 0`$ on $`(0,b]`$ (equivalently on $`(0,\infty)`$) iff

```math
\frac{\sigma}{b}>\rho_c(\alpha):=\Big[2\big(1+D_\alpha\big)\Big]^{-1/2},\qquad D_\alpha=-W_{-1}\Big(-\frac{1}{e\alpha}\Big)
```

$\rho_c$ decreases strictly from $1/2$ ($\alpha\to1^+$) to $0$, and $\rho_c(1.5)=0.3959761556$.

**(iii)** If $\sigma/b<\rho_c(\alpha)$, then $F$ has exactly two critical points in $(0,\infty)$, both in $(0,b)$: a nondegenerate **local minimum** $u_1=b\sqrt{x_1}$ and a local maximum $u_2=b\sqrt{x_2}$, where

```math
x_1=1+\tfrac1D W_{-1}\big(-\alpha De^{-D}\big),\quad x_2=1+\tfrac1D W_{0}\big(-\alpha De^{-D}\big),\quad F''(b\sqrt{x_i})=2\kappa x_ie^{-x_i}\big(D(1-x_i)-1\big)
```

Every flow started in $(0,u_2)$ converges to $u_1<b$, although $u=0$ is strictly unstable.

**(iv) (No uniform one-shot local rule suffices on $E_b$.)** Let a rule choose a $C^1$ bias $V$, with $V'(0)=0$ and $(E+V)''(0)<0$, from the germ of $E$ at a stationary point $0$. Then some $\tilde E$ with the same germ makes $\tilde E+V$ have a local minimum at some $u>0$ before a new barrier.

**Proof.**
- **(i)** Expand $E_b=\frac\kappa2(u^2-u^4/b^2+\dots)$.
- **(ii)** Direct differentiation gives $F'(u)=\kappa u e^{-u^2/(2\sigma^2)} [g(x)-\alpha]$ with $g(x)=(1-x)e^{Dx}$. Since $g'(x)=e^{Dx}(D-1-Dx)$, $\max_{[0,1]}g=1$ if $D\le1$, and $e^{D-1}/D$ at $x_*=1-1/D$ if $D>1$. The latter increases strictly in $D$. It equals $\alpha$ iff $-De^{-D}=-1/(e\alpha)$ with $D>1$, the $W_{-1}$ branch. For $u>b$ both $E_b'$ and $V'$ are negative.
- **(iii)** $g-\alpha$ is negative at $0$, positive at $x_*$, negative at $1$, and unimodal, so it has two simple roots. Substituting $y=1-x$ gives $(-Dy)e^{-Dy}=-\alpha De^{-D}$. The sign pattern $-,+,-$ of $F'$ gives min then max. Differentiating at a root and using $(D+1)x=u^2/(2\sigma^2)$ gives $F''$. One-dimensional flows are monotone between critical points.
- **(iv)** $F'<0$ on some $(0,\epsilon]$. Take a smooth bump $\psi\ge0$ supported in $(\epsilon,2\epsilon)$ with $\psi'(u_0)>0$, and set $\tilde E=E+C\psi$. For large $C$, $\tilde F'(u_0)>0$ while $\tilde F'(\epsilon)<0$, so $\tilde F$ has an interior minimum in $(\epsilon,u_0)$. ∎

*Scope:* exact flow. Gradient descent with $\eta\sup|F''|\le1$ is a monotone map, so it is also trapped at $u_1$. At equality in (ii) the flow stalls at a degenerate point.

### Corollary 1.2 (Cheapest hill)

Over all $(\alpha,\sigma)$ with $F'<0$ on $(0,b]$, with $\varphi=\frac{1+\sqrt5}{2}$, the infimal hill height is attained in the limit at

```math
\frac{\sigma}{b}=\frac{1}{\sqrt2\,\varphi}\approx0.4370,\qquad \alpha=\frac{e^{\varphi-1}}{\varphi}\approx1.1466,\qquad \frac{\text{hill height}}{\kappa b^2/(2e)}=\frac{e^\varphi}{\varphi^3}\approx1.1905
```

**Proof.** The infimal height is $A(\sigma)=\kappa\sigma^2\max(1,e^{D-1}/D)$ (second branch for $D>1$). For $D>1$, $\frac{d\ln A}{d\ln\sigma^2}=1-\frac{(D+1)(D-1)}{D}$, which vanishes iff $D^2-D-1=0$. For $D\le1$, $A$ increases in $\sigma$. ∎

Minimizing peak force $\propto\alpha\sigma$ instead gives $D=\frac{1+\sqrt{17}}4$, $\sigma/b\approx0.4682$. At fixed curvature, widening a hill raises height as $\sigma^2$ and force as $\sigma$, so cap them separately.

### Corollary 1.3 (Bounded lifetime suffices)

Let $V_t(u)=\beta_0e^{-t/\tau}\sigma^2e^{-u^2/(2\sigma^2)}$, let $K$ be $K_{\rm req}(r,\sigma)$ from Prop. 1.6, and take $\beta_0>\beta_{\min}>K$. A flow from $u_0\in(0,r)$ reaches $r$ if

```math
\tau\ln\frac{\beta_0}{\beta_{\min}}\;\ge\;\frac{\mathrm{Ei}\big(\tfrac{r^2}{2\sigma^2}\big)-\mathrm{Ei}\big(\tfrac{u_0^2}{2\sigma^2}\big)}{2(\beta_{\min}-K)}
```

**Proof.** While $\beta(t)\ge\beta_{\min}$, $\dot u\ge(\beta_{\min}-K) u e^{-u^2/(2\sigma^2)}$. Integrate $\int e^{s^2/2\sigma^2}ds/s=\frac12\mathrm{Ei}(s^2/2\sigma^2)$. ∎

### Theorem 1.4 (Anisotropic hills: Morse index and leakage)

For $V_t(z)=\sum_ja_j(t)e^{-q_j/2}$, with $\Lambda_j=L_jL_j^\top$, $\delta_j=z-\mu_j$, $q_j=\delta_j^\top\Lambda_j\delta_j$:

```math
\nabla V_t=-\sum_ja_je^{-q_j/2}\Lambda_j\delta_j,\qquad \nabla^2V_t=\sum_ja_je^{-q_j/2}\big(\Lambda_j\delta_j\delta_j^\top\Lambda_j-\Lambda_j\big)
```

**Assume** hill $j$ is deposited at a nondegenerate minimum $\mu_j$ of the current landscape $F_{t^-}$. Let $H=\nabla^2F_{t^-}(\mu_j)\succ0$, let $L\in\mathbb R^{d\times r}$ have full column rank, and $a>0$. Then $\mu_j$ stays critical with Hessian $H-aLL^\top$, and:

**(a)** $\mathrm{index}(\mu_j)=\mathrm{card}\lbrace \text{eigenvalues of }aL^\top H^{-1}L\text{ exceeding }1 \rbrace\le r$.
- *Rank one* ($aLL^\top=\beta vv^\top$, $\lVert v \rVert=1$): index $1$ iff $\beta>\beta_c:=1/(v^\top H^{-1}v)$, and never more. Also $\beta_c\le v^\top Hv$, with equality iff $v$ is an eigenvector.
- *Isotropic* ($\Lambda=I/\sigma^2$): every eigenvalue shifts by $-a/\sigma^2$, so the index is $\mathrm{card}\lbrace \lambda_i<a/\sigma^2 \rbrace$ and may exceed 1.
- *Localized low-rank corollary* ($\Lambda = L L^\top + \sigma_\perp^{-2} I$): setting $H' = H - a \sigma_\perp^{-2} I$ (nonsingular), Haynsworth inertia additivity yields $n_-(H_{\rm new}) = n_-(H') + n_-(I_r - a L^\top (H')^{-1} L) \le n_-(H') + r$. Hence pure low-rank ridges ($\sigma_\perp^{-2}=0$, the default in `AnisotropicMemoryBank`) guarantee $n_-(H_{\rm new}) \le r$ strictly, whereas localized hills require $a < \sigma_\perp^2 \lambda_{\min}(H)$ to avoid elevating the Morse index above $r$.

**(b)** A rank-1 hill creates no transverse force: $P_\perp\nabla F(\mu+uv)=P_\perp\nabla F_{t^-}(\mu+uv)$ for all $a,u$. Leakage comes only from $h_\perp=P_\perp Hv$. For $\beta\ge\beta_c$, the lowest eigenpair $(\mu_1,w)$ satisfies

```math
\tan\angle(w,v)=\big\|(H_{\perp\perp}-\mu_1I)^{-1}h_\perp\big\|\le\frac{\|P_\perp Hv\|}{\lambda_{\min}(H_{\perp\perp})+|\mu_1|}
```

So $w=\pm v$ iff $v$ is an eigenvector. At onset, $w\propto H^{-1}v$, the compliant direction.

**Proof.**
- **(a)** Apply Haynsworth inertia additivity to $`\begin{pmatrix}H&\sqrt{a}L\\\sqrt{a}L^\top&I_r\end{pmatrix}`$ using both Schur complements: $`n_-(H-aLL^\top)=n_-(I_r-aL^\top H^{-1}L)`$. Cauchy–Schwarz gives $(v^\top Hv)(v^\top H^{-1}v)\ge1$.
- **(b)** $\nabla V\parallel v$ everywhere. If $v\cdot w=0$, then $Hw=\mu_1w$ with $\mu_1\le0$, contradicting $H\succ0$. So write $w\propto v+t$ with $t\perp v$ and project $(H-\beta vv^\top-\mu_1)w=0$ onto $v^\perp$: $t=-(H_{\perp\perp}-\mu_1)^{-1}h_\perp$. ∎

### Theorem 1.5 (Exact multi-dimensional escape by valley reduction)

**Assume** coordinates $z=\mu+uv+y$ with $y\perp v$; $E\in C^2$; $\nabla E(\mu)=0$; $\nabla^2E(\mu)=H\succ0$; and, for every $u$ in an open interval containing $[0,r]$, $y\mapsto E(u,y)$ is $m$-strongly convex. Let $`y^*(u)`$ be its minimizer and $`\bar E(u)=E(u,y^*(u))`$. Let $V=\beta\sigma^2e^{-u^2/(2\sigma^2)}$ (rank one), $F=E+V$, $\bar F=\bar E+V$. Then:

1. Critical points of $F$ in the slab are exactly $(u,y^*(u))$ with $\bar F'(u)=0$, and their index equals that of $\bar F$.
2. $\bar E''(0)=v^\top Hv-h_\perp^\top H_{\perp\perp}^{-1}h_\perp=1/(v^\top H^{-1}v)=\beta_c$.
3. **Escape:** if $\bar F'<0$ on $(0,r]$, every flow with $u_0\in(0,r)$ and $F(z_0)<F(\mu)$ reaches $u=r$ in finite time. A small kick along $H^{-1}v$ meets this whenever $\beta>\beta_c$.
4. **Trap:** if $\beta>\beta_c$ and $\bar F'(s)>0$ for some $s\le r$, then $F$ has a local minimum with $u\in(0,s)$. Every flow with $u_0\in(0,s)$ and $F(z_0)<\min\lbrace F(\mu),\bar F(s) \rbrace$ stays in $0<u<s$.

If $E=E_b(u)+\frac12(y-s(u))^\top M(y-s(u))$ with $M\succ0$, then $\bar E=E_b$ and Theorem 1.1 is **exact even when $v$ is not an eigenvector**. Calibrating with $\beta=\alpha v^\top Hv$ gives $\alpha_{\rm eff}=\alpha (v^\top Hv)(v^\top H^{-1}v)\ge\alpha$.

**Proof.**
- **(1)–(2)** The implicit function theorem gives $`y^*\in C^1`$ and $`\bar E'=\partial_uE(u,y^*)`$. Differentiating again gives the Schur complement; $F_{yy}\succ0$ gives the index.
- **(3)** $F\ge\bar F$ in the slab. So while $u(t)\in[0,r]$, $\bar F(u(t))\le F(z_0)<\bar F(0)$. As $\bar F$ is strictly decreasing, $u(t)\ge u_{\min}>0$. If $u$ never reached $r$, the orbit would stay in a compact set and accumulate at a critical point with $u\in[u_{\min},r]$, contradicting (1). For the kick, $w=H^{-1}v$ gives $w^\top(H-\beta vv^\top)w=v^\top H^{-1}v (1-\beta v^\top H^{-1}v)<0$.
- **(4)** $\bar F''(0)<0<\bar F'(s)$ puts $\arg\min_{[0,s]}\bar F$ in the interior. The energy argument of (3) blocks $u=0$ and $u=s$. ∎

*Scope:* strong convexity is a tube assumption. It is not automatic for a neural energy; check $\lambda_{\min}(P_\perp\nabla^2E_\theta P_\perp)$ along the escape.

### Proposition 1.6 (Required strength and probe certificates)

Let $g(s)=v^\top\nabla E(\mu+sv)$, $g(0)=0$, $`\psi(s)=\frac{[g(s)]_+}{s}e^{s^2/(2\sigma^2)}`$, and $`K_{\rm req}(v,r,\sigma)=\sup_{0<s\le r}\psi(s)`$.

**(a)** On the ray, $\beta>K_{\rm req}$ implies $\frac{d}{ds}F(\mu+sv)<0$ on $(0,r]$. If $0<\beta<K_{\rm req}$, this fails somewhere. For $E_b$ with $r=b$: $K_{\rm req}=\kappa\max_{[0,1]}(1-x)e^{Dx}$.

**(b)** Take probes $0=s_0<s_1<\dots<s_N=r$, gaps $\Delta_i=s_i-s_{i-1}$, $\Delta=\max_i\Delta_i$, $\hat K=\max_{i\ge1}\psi(s_i)$. If $\nabla^2E$ is $L_2$-Lipschitz on the segment,

```math
\hat K\le K_{\rm req}\le\max_i\Big[\psi(s_i)+\tfrac{L_2\Delta_i}{2}e^{s_i^2/2\sigma^2}\Big]\le\hat K+\tfrac{L_2\Delta}{2}e^{r^2/2\sigma^2}
```

If only $\nabla E$ is $L_1$-Lipschitz,

```math
K_{\rm req}\le\max\Big\{L_1e^{s_1^2/2\sigma^2},\;\max_{i\ge2}\min\Big(L_1,\frac{[g(s_i)]_++L_1\Delta_i}{s_{i-1}}\Big)e^{s_i^2/2\sigma^2}\Big\}
```

**(c)** Under Theorem 1.5's assumptions, with $\nabla E$ $L_1$-Lipschitz on the relevant region, the ray misestimates the valley force by at most $|\bar E'(s)-g(s)|\le\frac{L_1}{m}\lVert P_\perp\nabla E(\mu+sv) \rVert$.

**Proof.**
- **(a)** $\frac{d}{ds}F=g(s)-\beta se^{-s^2/2\sigma^2}$.
- **(b)** $g(s)/s=\int_0^1v^\top\nabla^2E(\mu+tsv)v dt$ is $\frac{L_2}2$-Lipschitz. For $s\in(s_{i-1},s_i]$, combine this with $e^{s^2/2\sigma^2}\le e^{s_i^2/2\sigma^2}$. In the $L_1$ case use $`[g(s)]_+\le\min(L_1s,[g(s_i)]_++L_1\Delta_i)`$ and $s\ge s_{i-1}$.
- **(c)** Strong convexity gives $\lVert y^*(s) \rVert\le\lVert \nabla_yE(s,0) \rVert/m$. ∎

*Scope:* raw probes only lower-bound $K_{\rm req}$; certification needs $L_1$ or $L_2$. If $\lVert \nabla E(\mu) \rVert\le\varepsilon\ne0$, start at $s_0=s_{\min}>0$ and add $\varepsilon(1/s_{i-1}-1/s_i)$ inside the $L_2$ bracket.

---

## 2. Memoryless impulse versus persistent bias

**Coupled-valley landscape.** $E(u,y)=U(u)+\frac m2\lVert y-cu \rVert^2$, with $u\in\mathbb R$, $y,c\in\mathbb R^{d-1}$, $m>0$, $\chi:=1+\lVert c \rVert^2$. $U\in C^2$ is coercive with exactly five critical points, all nondegenerate: minima $A<B<G$ (goal $G$) and ridges $r_1\in(A,B)$, $r_2\in(B,G)$, with

```math
U(A)<U(r_1)<U(r_2)\qquad\text{(nested trap: the way back is the lower exit)}
```

An **impulse** maps $z_A=(A,cA)$ to $z_A+\ell e_u$ and then follows $-\nabla E$. The **retained hill** is $V_A=a h(u)$ with $h(u)=e^{-(u-A)^2/(2\sigma^2)}$, and $\bar F=U+ah$. The **lowest-exit oracle** $\mathcal T_\Phi$ sends a minimum of $\Phi$ across its lower adjacent ridge to the next minimum. It is deliberately stronger than any practical line search.

*Test instance:* $U'(u)=0.1(u+1)u(u-1)(u-2.25)(u-4)$. Relative to $U(B)$, the values at $A,r_1,r_2,G$ are $-0.1667, 0.1500, 0.3250, -2.2500$.

### Theorem 2

**(i) Recoil.** Let $0<\ell\le B-A$.
- (a) If $\ell\ge\chi(r_1-A)$, the impulse converges to $B$, for every $m$.
- (b) With $M=m\chi$ and $\Gamma=\max_{[r_1,B]}|U'|$, it **falls back to $A$** if for some $t>0$
```math
\ell+\Gamma t+\|c\|^2\ell e^{-Mt}+\|c\|^2\Gamma/M<\chi(r_1-A)
```
So for every $\ell$ with $r_1-A<\ell<\min\lbrace \chi(r_1-A),B-A \rbrace$, an impulse landing **past the ridge** still returns once $m$ is large enough. The window is empty iff $c=0$, that is, iff $e_u$ is a Hessian eigenvector.

**(ii) Memoryless 2-cycle.** $\mathcal T_E(A)=B$ and $\mathcal T_E(B)=A$, so the oracle never reaches $G$. In general, a deterministic memoryless rule whose trap sequence repeats a trap never succeeds, at any budget.

**(iii) Retention.** Assume
- (C1) $a/\sigma^2>\sup_{0<s\le r_1-A}\frac{[U'(A+s)]_+}{s}e^{s^2/2\sigma^2}$;
- (C2) $\bar F$ has at most two critical points in $(B,r_2)$, all nondegenerate.

Then:
1. $\bar F'<0$ on $(A,B]$: the return basin contains no minimum there.
2. Let $B'$ be the first zero of $\bar F'$ to the right of $A$. **Every** impulse with $0<\ell\le B'-A$ converges to $(B',cB')$, for every $m>0$ and $c$: the recoil window vanishes.
3. There is a unique $a_c$ solving $U(A)+a=\max_{[B,G]}(U+ah)$, and
```math
U(r_2)-U(A)\;\le\;a_c\;\le\;\frac{U(r_2)-U(A)}{1-e^{-(B-A)^2/2\sigma^2}}
```
If $B'<r_2$, the same oracle exits $B'$ toward the goal iff $a>a_c$. If $B'\ge r_2$, the flow crosses $r_2$ unaided.
4. Once $u>r_2$, the bias can be deleted, and the flow of $E$ from the valley converges exactly to $G$.

**(iv) With noise** ($c=0$, or one dimension). For $du=-\bar F'dt+\sqrt{2T} dW$ from $x\in(A,G)$:

```math
p_a(x)=\mathbb P(\tau_G<\tau_A)=\frac{\int_A^xe^{\bar F/T}}{\int_A^Ge^{\bar F/T}},\qquad \frac{d}{da}\,\mathrm{logit}\,p_a=\frac1T\big(\langle h\rangle_{[A,x]}-\langle h\rangle_{[x,G]}\big)>0
```

where $\langle\cdot\rangle$ averages under density $\propto e^{\bar F/T}$. Starting at $B$, the expected number of returns to $A$ before reaching $G$ is $(1-p_a)/p_a$. Under (C1), $T \mathrm{logit} p_a(B)\to U(A)+a-\max_{[B,G]}\bar F$ as $T\to0$, so $a_c$ is also the low-temperature transition. **Converse:** for a general bias profile $h$, the sign flips when its mass lies between walker and goal, and memory then hurts.

**(v) Narrow-passage interference.** Let a corridor cross-section have energy $\frac k2n^2$ and feasible set $|n|\le w$. Place an isotropic hill of curvature $\beta=a/\sigma^2$ at longitudinal distance $x$ and lateral offset $-\zeta$, $\zeta>0$. Let $R^2=x^2+(w+\zeta)^2$, assume $\beta(w+\zeta)>kw$, and define

```math
\sigma_{\max}=\frac{R}{\sqrt{2\ln\frac{\beta(w+\zeta)}{kw}}}
```

If $\sigma\le\sigma_{\max}$, a transverse equilibrium remains in $(0,w]$. If $\sigma>\sigma_{\max}$, the hill pushes the path out of the corridor. A hill therefore both escapes (Thm 1.1) and preserves the corridor only in the window

```math
\rho_c(\alpha)\,b<\sigma\le\sigma_{\max}
```

which closes as $w\to0$. An impulse leaves no residual force, and a rank-1 hill with $v\perp n$ exerts exactly none.

**Proof.** Let $\omega=y-cu$ and $p=(u+c\cdot y)/\chi$. For a landscape with $u$-part $\Phi$ ($=U$ or $\bar F$):

```math
\dot p=-\Phi'(u)/\chi,\qquad \tfrac{d}{dt}(c\cdot\omega)=-m\chi\,(c\cdot\omega)+\|c\|^2\Phi'(u),\qquad u=p-\tfrac{c\cdot\omega}{\chi}
```

with $p(0)=A+\ell/\chi$ and $c\cdot\omega(0)=-\lVert c \rVert^2\ell\le0$.

- **(iii.1–2)** By (C1), $\Phi'=\bar F'<0$ on $(A,r_1]$. On $(r_1,B]$, $U'\le0$ and $h'<0$. While $u\in(A,B']$, $p$ is nondecreasing and $c\cdot\omega\le0$, so $u\ge p\ge A+\ell/\chi>A$. At $u=B'$, $\dot u=m c\cdot\omega\le0$. So $u$ stays in $[A+\ell/\chi,B']$, and the bounded gradient orbit converges to the only critical point there.
- **(i-a)** The same argument with $\Phi=U$ on $(r_1,B]$ and $p(0)\ge r_1$.
- **(i-b)** While $u\in(r_1,B]$, $p\le p(0)+\Gamma t/\chi$ and $c\cdot\omega\ge-\lVert c \rVert^2(\ell e^{-Mt}+\Gamma/M)$, so the condition forces $u$ to reach $r_1$. At that crossing $c\cdot\omega<0$, hence $p<r_1$. Then $p$ decreases while $u\in(A,r_1)$. Recrossing $r_1$ upward would need $c\cdot\omega\ge0$, i.e. $p\ge r_1$, a contradiction. The orbit therefore converges to $A$. For the window, take $t=M^{-1/2}$ and $m\to\infty$.
- **(ii)** $A$ has only a right-hand ridge; at $B$, $U(r_1)<U(r_2)$. A repeated state of a deterministic map gives a periodic orbit.
- **(iii.3)** Let $\Delta(a)=U(A)+a-\max_{[B,G]}\bar F$. Then $\Delta(0)<0$ and $\Delta(a_2)-\Delta(a_1)\ge(a_2-a_1)(1-h(B))$, so the root is unique. The bounds follow from $U(r_2)\le\max_{[B,G]}(U+ah)\le U(r_2)+ah(B)$. By (C1), $A$ is a local maximum and the left ridge of $B'$, at height $U(A)+a>\bar F(B)$. By (C2), the right ridge is the maximum of $\bar F$ on $[B',G]$. So the right exit is lower iff $\Delta(a)>0$.
- **(iii.4)** On $[r_2,G]$ both $U'\le0$ and $h'<0$, so the exit leads to $u\ge G$, inside $G$'s basin.
- **(iv)** $p_a$ solves $T p''-\bar F'p'=0$ with $p(A)=0,\ p(G)=1$. Differentiate the log-ratio; $h$ is strictly decreasing on $[A,G]$. The return count is geometric by the strong Markov property. Laplace's method gives the limit.
- **(v)** $\partial_n$ of the total energy is $kn-f(n)$ with $f(n)=\beta(n+\zeta)e^{-(x^2+(n+\zeta)^2)/2\sigma^2}$, and $f(w)\le kw$ iff $\sigma\le\sigma_{\max}$. Since $f(0)>0$, the intermediate value theorem gives an equilibrium in that case. If $\sigma\ge(w+\zeta)/\sqrt3$, $f$ is concave on $[0,w]$, so $f-kn$ is positive on $[0,w]$ whenever it is positive at both ends. ∎

**Worked numbers.**

| Case | Erased | Retained |
|---|---:|---:|
| $P(G\text{ before }A)$ from $B$; $\sigma=0.6,\ a=1.3,\ T=0.05$ | 4.05% | $1-1.7\times10^{-7}$ |
| Expected returns to $A$ | 23.7 | $1.7\times10^{-7}$ |

With $c=1$, the recoil threshold on $\ell$ is $1.760, 1.941, 1.989, 1.999$ for $m=1,4,20,200$, against the bound $\chi(r_1-A)=2$. Here $a_c=0.4917$.

**Reading for the cloning test.** Keeping the hill should help when (1) the escape direction has transverse coupling or the return ridge is the lower one, (2) $a>a_c$, and (3) $\sigma\le\sigma_{\max}$. On single-trap narrow gates (1) is absent and only the cost in (v) remains.

### Theorem 2.5 (Adaptive Forgetting Dominance — H3)

Give each deposited memory record $j$ a dynamic online retention coefficient $\lambda_j(t) \in [0, 1]$:

```math
E_{\mathrm{eff}}(z, t) = E_\theta(z) + \sum_j \lambda_j(t) B_j(z, t)
```

Let $\hat t$ be the unit forward route tangent and $f_j(z) = -\nabla B_j(z)$ be the repulsive force of hill $j$. Define the **directional sign gate** $\lambda_j^*(z) = \mathbf{1}[\langle f_j(z), \hat t \rangle \ge 0]$ with tangent-projected memory force $f_{\mathrm{mem}}(z) = \sum_j [\langle f_j(z), \hat t \rangle]_+ \hat t$.

**(i) Pathwise dominance (machine-checked in [`AdaptiveForgetting.lean`](../lean/HillOrJump/AdaptiveForgetting.lean)).** Along a 1D route coordinate with frozen drift $b$, memory force $r$, shared noise $\xi_n$, and **any** retention sequence $\lambda_n \in [0, 1]$, if $x \mapsto x + \eta(b(x) + \max(r(x), 0))$ is monotone, then $x_n \le y_n$ for all $n$. Consequently, whenever *any* retention schedule reaches the goal $g$ without returning to trap $a$, the sign gate reaches $g$ without returning, no later.

**(ii) Constant-retention failure.** If a retained hill lifts the return ridge by $\lambda a$ while re-intersecting the forward route to lift the forward ridge by at least $\lambda a \rho$ with $a(1 - \rho) \le U(r_2) - U(A)$, then no constant $\lambda \in [0, 1]$ lowers the forward exit below the return exit.

**(iii) Macrostate separation.** On the four-state chain $A \to B \to C \to G$ (return guard $\lambda_{\mathrm{guard}} = (U(r_2) - U(A)) / a < 1$ at $B$, narrow-corridor ceiling $\lambda_{\mathrm{corr}} = k w / f(w)$ at $C$), the goal $G$ is reached iff $\lambda_B > \lambda_{\mathrm{guard}}$ and $\lambda_C \le \lambda_{\mathrm{corr}}$. Whenever $\lambda_{\mathrm{corr}} \le \lambda_{\mathrm{guard}} < 1$ (nonempty for every hill with $a > U(r_2) - U(A)$ as $w \to 0$), **no constant retention** (neither `erase` $\lambda = 0$ nor `constant` $\lambda = 1$) succeeds, whereas adaptive forgetting reaches $G$ in 3 transitions.

**(iv) Predetermined exponential lifetimes.** A fixed schedule $\lambda(t) = e^{-t/\tau}$ satisfies both constraints at arrival times $t_B, t_C > 0$ iff $t_B \ln(1/\lambda_{\mathrm{corr}}) < t_C \ln(1/\lambda_{\mathrm{guard}})$; rapid corridor arrival defeats every predetermined lifetime $\tau > 0$. ∎

*Scope:* Parts (i)–(iv) establish exact pathwise and macrostate dominance in a 1D monotone route-coordinate model with shared noise and a known forward tangent $\hat t$. In multi-dimensional learned-energy planning (`adaptive_nmd`, `fisher_adaptive_nmd`), the tangent is estimated locally from $-\nabla E_\theta$ and the step map need not be globally monotone; accordingly, H3 is preregistered as a **secondary / exploratory** hypothesis evaluated with explicit gate-activation telemetry (`gate_closed_fraction`).

---

## 3. Stiff versus soft escape modes

### Proposition 3.1 (Why `λ_max` won the pilot)

In units of the disc radius, a gate with half-gap $s$ has penalty $\phi_s(\xi)=e^{-q(\xi-s)^2}+e^{-q(\xi+s)^2}$, $q=1.6$, with curvature

```math
\kappa(s)=\phi_s''(0)=4q(2qs^2-1)e^{-qs^2}
```

It is unimodal for $s>(2q)^{-1/2}$, with peak at $s^2=3/(2q)$ ($s\approx0.968$). At zero gate offset the pilot Hessian is $`r^{-2}\mathrm{diag}(\kappa(s_1),\kappa(s_2))+\begin{pmatrix}1&-0.3\\-0.3&1\end{pmatrix}`$, so **the $\lambda_{\max}$ eigenvector leans toward the gate with larger $\kappa$, for every $r$**.
- *Main distribution:* $\min_{[0.73,0.93]}\kappa=1.924>1.549=\max_{[1.38,1.73]}\kappa$. So $\lambda_{\max}$ is always the closed gate, the coordinate that must move, and $\lambda_{\min}$ is always the open one.
- *Narrowed passages* ($s\in[1.04,1.26]$): the ranges overlap and $P(\kappa_{\rm closed}>\kappa_{\rm open})=0.556$ under the uniform sampling law.

**Proof.** Differentiate twice; $\kappa'(s)\propto s(3-2qs^2)e^{-qs^2}$. For a symmetric $2\times2$ matrix the top eigenvector has its larger component on the larger diagonal entry. ∎

**Check.** Monte Carlo verification over 20,000 analytic single-closed-gate scenes per set (offsets included):

| Scenes | `λ_max` = closed gate | `λ_max` hill, σ = 14 cm | `λ_min` hill |
|---|---:|---:|---:|
| Main | 100% | 98.7% | 0.0% |
| Narrowed | 56.0% | 55.1% | 42.7% |

In the pilot, "always one direction" fell from 45.80% to 24.22%, a ratio of 0.529, close to the predicted 0.556.

### Proposition 3.2 (Exact minimax limit of local selectors)

Let $\kappa_1,\dots,\kappa_d>0$ and $E^{(i)}(z)=E_b(z_i;\kappa_i)+\sum_{j\ne i}\frac{\kappa_j}2z_j^2$. All $E^{(i)}$ share the 3-jet $(0,0,\mathrm{diag} \kappa,0)$ at $0$. Success means reaching $|z_i|>b$.

1. Any impulse or rank-1 hill along $e_j$ with $j\ne i$ fails on $E^{(i)}$. So "always $\lambda_{\max}$" and "always $\lambda_{\min}$" each have worst-case success $0$, and a randomized eigen-direction selector has at most $1/d$.
2. For impulses in arbitrary directions with budget $\lVert \delta \rVert\le\ell$, the minimax success over randomized 3-jet-based rules is exactly $\min\lbrace 1,n/d \rbrace$ with $n=\lceil\ell^2/b^2\rceil-1$.
3. One nonlocal probe per axis decides: for $r>b$, $e_j\cdot\nabla E^{(i)}(re_j)<0$ iff $j=i$.

**Proof.** (1) The flow is separable, so $z_i=0$ is invariant. (2) The rule is the same for all $i$. A displacement has at most $n$ coordinates with $|\delta_j|>b$, so average over $i$. Equality: spread $\ell$ equally over a uniformly random $n$-subset, since $\ell/\sqrt n>b$. (3) $E_b'(r)<0$ for $r>b$, while $\kappa_jr>0$. ∎

**Consequences.**
- The barrier height in mode $i$ is $\kappa_ib_i^2/(2e)$, so curvature alone does not rank barriers. This motivates a selector that takes *nonlocal probes* as input.
- Part 2 explains the pilot's 99.32% diagonal control: a budget $\ell>\sqrt d b$ escapes every mode at once. Benchmarks must penalize wrong-coordinate motion or cap $\ell$.

---

## 4. Equilibrium matching, conservativeness and the covariance bridge

**Objective (EMS).** For scene $x$, positive $y\in\mathbb R^{K\times2}$, noise centre $\bar m(x)$, $\gamma\sim U(0,1)$, $\epsilon\sim\mathcal N(0,I)$:

```math
y_\gamma=\gamma y+(1-\gamma)(\bar m+\epsilon),\quad \mathcal L=\mathbb E\big\|\nabla E_\theta(x,y_\gamma)-\lambda(1-\gamma)(\bar m+\epsilon-y)\big\|^2+\beta_{\rm CL}\,\mathbb E\Big[-\log\tfrac{e^{-E_\theta(x,y^+_\gamma)}}{e^{-E_\theta(x,y^+_\gamma)}+\sum_{j\le J}e^{-E_\theta(x,y^-_{\gamma,j})}}\Big]
```

EMS uses $\bar m=0$; the centring is our addition (Prop. 4.4). Note that `src/neural_metadynamics/losses/eqm_loss.py` uses the algebraically equivalent reversed $\gamma$ orientation ($\gamma \mapsto 1-\gamma$, so $\gamma=0$ is clean $y$ and $\gamma=1$ is noise $\epsilon$, with target $`\lambda \gamma (\epsilon - y)`$).

### Proposition 4.1 (Conservativeness)

If $E_\theta\in C^2$ (SiLU/GELU/softplus, not ReLU), $F_\theta=-\nabla E_\theta$ has a symmetric Jacobian, the $n$-dimensional form of $\nabla\times F=0$, and $\oint F_\theta\cdot d\ell=0$ on every closed loop. On $\mathbb T^6$ the second property is strictly stronger: a constant field $d\theta_1$ is curl-free but has circulation $2\pi$. Exactness there needs $E_\theta$ single-valued, e.g. a function of $(\sin q,\cos q)$. With joint limits or multi-turn joints, use $\mathbb R^{K\times6}$ instead. *Proof:* equality of mixed partials and the fundamental theorem of calculus. ∎

### Proposition 4.2 (What the EqM term learns — citing EqM appendix & CEqM `2611.36846`)

Parts (1)–(3) recap and formalize results established in the EqM appendix (`arXiv:2510.02300`, posterior-mean form and $f^*(y_i)=0$) and Conformal Equilibrium Matching (`CEqM`, Querol, Hayashi & Nagahara, `arXiv:2611.36846`, Sec. IV, non-integrability and irreducible Helmholtz residual) in our trajectory-planning notation:

1. The target equals $\lambda(y_\gamma-y)$ identically. So the population-optimal unconstrained field is $f^*(z)=\lambda (z-\mathcal D(z))$ with $\mathcal D(z)=\mathbb E[y\mid y_\gamma=z]$, a noise-blind denoiser.
2. $f^*$ is a gradient for one datum, but generally **not** for several: averaging over $\gamma$ with $z$-dependent weights breaks symmetry.
3. With $\rho$ the law of $y_\gamma$, the EqM term over scalar energies is minimized by the $L^2(\rho)$ projection of $`f^*`$ onto gradients: $`\nabla\cdot(\rho\nabla E^*)=\nabla\cdot(\rho f^*)`$. The residual $`f^*-\nabla E^*`$ is not removable by capacity or data.

**Proof.** (1) $y_\gamma-y=(1-\gamma)(\bar m+\epsilon-y)$; then take the conditional mean. (2) The test exhibits a three-point dataset with $`|\partial_2f_1^*-\partial_1f_2^*|>10^{-2}`$. (3) $`\mathbb E\lVert \nabla E-t \rVert^2=\lVert \nabla E-f^* \rVert^2_{L^2(\rho)}+\text{const}`$; set the first variation to zero. ∎

### Proposition 4.3 (Local geometry of the ideal field)

1. For finitely many distinct positives in total dimension $d\ge3$: $f^*(y_i+\delta)=\lambda\delta+O(\lVert \delta \rVert^{d-1})$. The field's Jacobian at a valid trajectory is exactly $\lambda I$: isotropic, with no directional information.
2. For two equally weighted positives $\bar m\pm y$ and $d\ge2$, the mean path $\bar m$ is an **index-1 saddle** of $f^*$, unstable along $y$. It is not a trap.

**Proof.** Let $\bar m=0$. (1) With $s=1-\gamma$, datum $i$ has weight $\int_0^1s^{-d}e^{-\lVert \delta+sy_i \rVert^2/2s^2}ds\asymp\lVert \delta \rVert^{1-d}$, while the other weights stay bounded. (2) At $0$ the Jacobian is $\lambda(I-\bar B yy^\top)$ with $\bar B=\mathbb E[\gamma/(1-\gamma)^2]$. Substituting $\tau=\lVert y \rVert\gamma/(1-\gamma)$ gives weight $w(\tau)e^{-\tau^2/2}$ with $w=(1+\tau/\lVert y \rVert)^{d-2}$, and $\bar B\lVert y \rVert^2=\mathbb E[\tau^2+\lVert y \rVert\tau]$. Integration by parts gives $\mathbb E[\tau^2]=1+\mathbb E[\tau w'/w]\ge1$, so $\bar B\lVert y \rVert^2>1$. ∎

*Scope:* population optimum, finite data, nonparametric field. Trained networks can still have traps; that is an empirical question.

**Margin.** If one sample's contrastive loss is $\varrho$, every negative satisfies $E^--E^+\ge-\ln(e^{\varrho}-1)$, which is positive when $\varrho<\ln2$. For a single positive, the ideal EqM energy is $\frac\lambda2\lVert z-y \rVert^2$. A margin $M$ then conflicts with $\mathcal L_{\rm EqM}$ unless $M\le\frac\lambda2\min_j\lVert y_j^--y \rVert^2$.

### Proposition 4.4 (SE(2) invariance and its limits)

Let $E_\theta(z,o)$ depend only on $\lVert c_m-z_k \rVert^2$, $(c_m-z_k)\cdot e_k$, $e_k\times(c_m-z_k)$, $\lVert e_k \rVert^2$ and radii, with $e_k=z_{k+1}-z_k$. For $g=(R,\tau)\in SE(2)$ and $\mathbf R=I_K\otimes R$:

```math
E_\theta(gz,go)=E_\theta(z,o),\qquad \nabla E_\theta(gz,go)=\mathbf R\nabla E_\theta(z,o),\qquad \nabla^2E_\theta(gz,go)=\mathbf R\,\nabla^2E_\theta(z,o)\,\mathbf R^\top
```

So eigenvalues are invariant, eigenvectors rotate with the scene, and flows, hills and $K_{\rm req}$ are equivariant. The EqM corruption law is SE(2)-equivariant iff $\bar m(gx)=g\bar m(x)$. With $\bar m=0$ it is only rotation-equivariant, and an invariant energy cannot match its target. *Proof:* the features are translation-free and preserved by rotation; apply the chain rule. For the noise, $\gamma(Ry+\tau)+(1-\gamma)(R\bar m+\tau+\epsilon)\overset d=R y_\gamma+\tau$. ∎

**Not covered:**
- Shortcuts along the start–goal axis, which is scene-derived. Randomize start–goal geometry too.
- Axis-aligned coordinate boxes and Adam-style per-coordinate scaling, both of which break equivariance at inference.

### Proposition 4.5 (From `−Cov(Q,R)` to `−2T log q`)

1. **Tilt.** For $p_\lambda\propto pe^{-\lambda R}$ with finite exponential moments near $\lambda$: $`\frac{d}{d\lambda}\mathbb E_{p_\lambda}[Q]=-\mathrm{Cov}_{p_\lambda}(Q,R)`$, at every such $\lambda$.
2. **One Langevin step.** For $p=\mathcal N(x+\Delta t b, 2T\Delta t I)$ and $Q=x'$, Stein's identity gives $-\mathrm{Cov}(x',R)=-2T\Delta t \mathbb E[\nabla R(x')]$. To first order, penalizing $R$ equals adding energy $2T\lambda R$.
3. **Finite tilt.** $\lambda=1$, $R=-\log q$ gives $p^*=pq/\mathbb E_p[q]$, the discrete Doob transform, with exact mean shift $2T\Delta t \mathbb E_p[\nabla q]/\mathbb E_p[q]$.
4. **Continuum.** If $q>0$ solves $\partial_tq+\mathcal Lq=0$ with $\mathcal L=-\nabla E\cdot\nabla+T\Delta$, then
```math
q^{-1}(\partial_t+\mathcal L)(q\phi)=(\partial_t+\mathcal L+2T\nabla\log q\cdot\nabla)\phi
```
So conditioning on success equals adding $V_h=-2T\log q$.

**Proof.** (1) Differentiate numerator and normalizer. (2) Gaussian integration by parts. (3) Apply (2) to $\mathrm{Cov}(x',q)/\mathbb E[q]$. (4) Expand $\mathcal L(q\phi)=q\mathcal L\phi+\phi\mathcal Lq+2T\nabla q\cdot\nabla\phi$. ∎

**Cautions.**
- FocusedSAT's identity is the *derivative at* $\lambda=0$; Doob is the *finite* tilt at $\lambda=1$. They are the same family, not the same statement.
- $-2T\log q$ reweights **paths**. As a static potential it gives density $\propto\pi q^2$; reweighting equilibrium once by $q$ needs $-T\log q$.
- For a finite deadline $q$, and hence $V_h$, depends on time. A time-invariant bias needs a committor.

### Proposition 4.6 (Exact Fisher Information of Adaptive Memory Retention)

For the dynamic memory-tilted Boltzmann family $p_\lambda(i) \propto p_i \exp(-\beta \lambda B_i)$ on a finite probe support with partition function $Z(\beta \lambda) = \sum_i p_i \exp(-\beta \lambda B_i)$ (machine-checked in [`PersistenceAndEqM.lean`](../lean/HillOrJump/PersistenceAndEqM.lean)):

```math
\frac{d}{d\lambda} \log Z(\beta \lambda) = -\beta\,\mathbb{E}_{p_\lambda}[B], \qquad \frac{d^2}{d\lambda^2} \log Z(\beta \lambda) = \beta^2\,\mathrm{Var}_{p_\lambda}[B] = I(\lambda) \ge 0
```

For the binary escape-versus-return event along a route tangent $\hat t$ with ridge-tilted measures $\nu_\pm \propto e^{+\beta F}$ on backward/forward probe supports, the log-odds sensitivity is $g_j = \partial \mathrm{logit}(p) / \partial \lambda_j = \beta(\langle B_j \rangle_{\nu_-} - \langle B_j \rangle_{\nu_+})$ with event Fisher information $I_j = p(1 - p) g_j^2$, motivating bounded sensitivity-braked logit updates (`fisher_adaptive_nmd`) without extra Transformer evaluations. ∎

---
