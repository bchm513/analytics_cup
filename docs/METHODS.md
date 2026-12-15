# Methods: how space creation is measured

This page writes the model out as equations, with every constant set to the value the code uses
(`src/spacecreation/core.py`, generated from `notebooks/01_pipeline.ipynb`). Each term also gets one plain-language
sentence. Notation: $p$ is a point on the pitch (a 2 m grid), $t$ a frame (10 per second), $x_i(t)$ and $v_i(t)$ player
$i$'s position and velocity, with the attacking team always playing toward $+x$. Distances are in meters, times in
seconds.

## 1. Who controls each point: pitch control

The pitch control model follows Fernández & Bornn (2018), *Wide Open Spaces* (MIT Sloan Sports Analytics Conference).

**Player influence.** Each player's influence is a bivariate normal centered half a second ahead of him, stretched
along his direction of travel as he speeds up, and wider the farther he is from the ball:

$$
I_i(p,t) = \frac{f_i(p,t)}{f_i\big(x_i(t),t\big)}, \qquad
f_i = \mathcal{N}\!\left(\mu_i,\ \Sigma_i\right), \qquad \mu_i = x_i + \tfrac12 v_i
$$

$$
\Sigma_i = R(\theta_i)\, \mathrm{diag}\!\left(\left[\tfrac{r_i(1+s_i)}{2}\right]^2,\ \left[\tfrac{r_i(1-s_i)}{2}\right]^2\right) R(\theta_i)^\top
$$

with $\theta_i$ his direction of travel, speed ratio $s_i = \min\!\big((\lVert v_i\rVert/13)^2,\ 0.95\big)$, and radius
$r_i = \mathrm{clip}\!\big(4 + d_i^3 / (18^3/6),\ 4,\ 10\big)$, where $d_i$ is his distance to the ball. Dividing by
$f_i(x_i)$ makes influence 1 where he stands.

**Pitch control.** The attacking team controls a point when its players' combined influence outweighs the defenders':

$$
PC(p,t) = \sigma\!\Big(\textstyle\sum_{i \in \text{att}} I_i(p,t) - \sum_{j \in \text{def}} I_j(p,t)\Big),
\qquad \sigma(z) = \frac{1}{1+e^{-z}}
$$

## 2. What each point is worth

**Value.** $V(p)$ is SkillCorner's xThreat at passing options across the 20 matches, smoothed with a 4 m Gaussian
kernel on a 1 m grid and mirrored left to right (the pitch is symmetric). It is the threat of having the ball at $p$.

**Reach.** Space only counts where teammates could get to it:

$$
U(p,t) = 1 - \exp\!\Big(-\textstyle\sum_{i \in \text{att}} I_i(p,t)\Big)
$$

**Behind the keeper.** $K(p,t) = 0$ between the defending keeper and his goal line (less 1 m), else 1: space there is
never usable.

## 3. Where a defender would have been: the expected spot

For defender $k$ with role $\rho_k$, the expected spot is the center of his outfield teammates plus his role's usual
offset from that center, given where the ball is:

$$
E_k(t) = \bar{x}_{\text{mates}(k)}(t) + \hat{\delta}_{\rho_k}\big(b(t)\big)
$$

$\hat{\delta}$ is a Nadaraya–Watson kernel regression on the ball position $b$ (Gaussian, 7 m bandwidth, fitted on a
5 m grid), learned for each team, role, possession state and phase of play, with fallbacks to all teams and all phases
when there is too little data. It is **leave-one-match-out**: the match being scored never informs its own expected
spots. $E_k$ is then pushed at least 4 m from any teammate.

Two corrections make it fair to the defender:

$$
\hat{E}_k(t) = \mathrm{onpitch}\big(E_k(t) + o_k\big), \qquad o_k = x_k(t_0) - E_k(t_0)
$$

$o_k$ is his offset when the movement starts at $t_0$, so a defender who was already out of position (or had swapped
sides) isn't credited to the movement, and the spot is never placed off the field.

## 4. Was he pulled? The pull test

A movement by attacker $r$ from $t_0$ to $t_1$ is first tested for whether it stands out from his team. With
$\Delta x$ a player's displacement over the movement and $\bar{\Delta}$ his team's shift (the change in the outfield
centroid, without him):

$$
\Delta^{\text{rel}}_r = \Delta x_r - \bar{\Delta}_{\text{att}}, \qquad
\lVert \Delta^{\text{rel}}_r \rVert \ge 3, \qquad
\Delta^{\text{rel}}_r \cdot \frac{\Delta x_r}{\lVert \Delta x_r \rVert} \ge 2
$$

(at least 3 m beyond his team's shift, at least 2 m of it ahead of his team). A movement that fails this pulls nobody,
and it is left out of the dashboard's list and the review.

For an **off-ball run**, defender $k$ is pulled when all of these hold:

| Condition | Meaning | Threshold |
|---|---|---|
| $\text{share}_k \ge 0.4$ | the runner is the attacker nearest to him for at least 40% of the movement | `DRAG_MIN_SHARE` |
| $\lVert \Delta x_k - \bar{\Delta}_{\text{def}} \rVert \ge 1.5$ | he moved differently from his own line | `DRAG_MIN_DISP` |
| $\cos\!\big(\Delta^{\text{rel}}_k, \Delta^{\text{rel}}_r\big) \ge 0.3$ | in roughly the runner's direction | `DRAG_MIN_COS` |
| $\lVert x_k(t_1) - \hat{E}_k(t_1) \rVert \ge 1.5$ | he ends up off his expected spot | `DRAG_MIN_DEV` |
| growth $\ge 1$ | and further off it than when the movement began | `DEV_GROWTH_MIN` |
| mean distance to the runner $\le 20$ | he stayed close enough to be pulled | `DRAG_MAX_DIST_M` |

For a **carry**, the defender is drawn toward the ball instead: he closes at least 2 m on the carrier and ends within
12 m of him, or the carrier is the attacker nearest to him for at least 40% of the carry. The movement, off-spot and
growth conditions still apply. Last, a defender who at the end of the movement is pressing the player on the ball, or
who simply didn't track back while his spot moved away, is not credited to the runner.

## 5. How much space the pull opened: the counterfactual

Let $D$ be the defenders the movement pulled. The counterfactual puts each of them back at his expected spot, standing
still, and leaves everyone else where they are:

$$
PC_{\text{cf}}(p,t) = PC(p,t)\ \text{recomputed with}\ x_k \leftarrow \hat{E}_k(t),\ v_k \leftarrow 0\ \text{for } k \in D
$$

The space created is the value-weighted, reachable control the pull added:

$$
\Delta S(t) = \sum_{p} \big[PC(p,t) - PC_{\text{cf}}(p,t)\big]\, V(p)\, U(p,t)\, \Delta A
\qquad [\text{xT}\cdot\text{m}^2]
$$

with $\Delta A = 4\ \text{m}^2$ per cell. The movement is scored at its end, $t_1$. The headline number is the part in
the opponent's half:

$$
S_{\text{opp}} = \max\big(\Delta S(t_1), 0\big) \cdot \frac{\sum_{p:\,x>0} \big[PC - PC_{\text{cf}}\big]^+ V U K}{\sum_{p} \big[PC - PC_{\text{cf}}\big]^+ V U K}
$$

$\Delta S$ is a **net**: it splits into the space the pull opened and the ground the pulled defenders now cover that
they wouldn't have,

$$
\Delta S = G - L,\qquad G = \sum_{p} \big[PC - PC_{\text{cf}}\big]^+ V U \,\Delta A,\qquad
L = \sum_{p} \big[PC_{\text{cf}} - PC\big]^+ V U \,\Delta A
$$

The dashboard lists $G$ (*gross*) and $\Delta S(t_1)$ (*net*). The net is negative when $L > G$, which is a statement about
**xThreat value, not area**: a defender pulled back toward his own goal can open more square meters than he covers and
still produce a negative net, because the ground he covers near goal has a much higher $V(p)$ than the ground he left. The README's figures use
$S_{\text{opp}}$, which counts only a positive net.

**This counterfactual is the model's main difference from Fernández & Bornn.** They measure the space a player gains
or generates from how control changes over time. Here only the defenders a movement pulled are moved back, so the
difference isolates that movement's own effect, and it names the defenders and the space each pull opened.

For the dashboard and the usable share below, the opened space is also followed frame by frame, and its peak is taken
between the movement's start and the team's next pass.

## 6. Who could use it: arrival times and free room

**Arrival time.** A player keeps running for a reaction time $\tau$, then heads straight for the point at top speed:

$$
T_i(p) = \tau + \frac{\big\lVert p - (x_i + \tau v_i) \big\rVert}{v_{\max}}, \qquad \tau = 0.7\ \text{s},\ v_{\max} = 7\ \text{m/s}
$$

**Margin.** How much sooner teammate $r$ reaches $p$ than the quickest defender:

$$
m_r(p) = \min_{j \in \text{def}} T_j(p) - T_r(p)
$$

**Free room.** Around a target spot $c$, let $C$ be the connected patch of the opened space (at least 8% of its peak)
that the attack controls ($PC \ge 0.5$), with no defender within 3 m, within 12 m of $c$ and touching the 3 m around it.
Teammate $r$'s own free room counts each cell by his chance of getting there first:

$$
\text{room}_r(c) = \sum_{p \in C} \sigma\!\left(\frac{m_r(p)}{0.45}\right) \Delta A \qquad [\text{m}^2]
$$

**Keeping the ball.** $\text{keep}(\text{room})$ is the chance the team still has the ball 2 s after a pass arrives,
fitted from 300 real passes into opened space (an increasing curve, smoothed). Below the fitted minimum (4 m² in the
latest fit) the suggestion is flagged *little free room*.

## 7. Would the pass work, and would anyone try it?

**Pass success.** $p_{\text{succ}}(r,c)$ comes from gradient-boosted trees fitted to SkillCorner's completion estimate
for every passing option in the data (about 48,000), monotone in pass length, lane and spot margins and turning, then
calibrated to real completions (a logistic fit on the log-odds). Its inputs: pass length; how soon a defender can reach
the ball's path and the spot; defenders near the path, the spot and the ball; the passer's turn; whether the ball or the
runner arrives first; pressure on the passer; forward and sideways distance; width; xThreat gain. Held out by match, it
ranks real passes with AUC 0.867 (SkillCorner's own estimate: 0.896). What it leans on most (permutation importance,
`scripts/dev/feature_importance.py`): defenders near and in the pass's path, the forward distance, and the nearest
defender to the spot.

*Limitation.* SkillCorner's passing options are passes to where each teammate stands, so in training the receiver is
always at the spot: his distance, time, speed and turn toward it are constant and the trees never use them. The
dashboard asks about spots ahead of a runner, so these models judge such a pass by the spot and the defenders, not by
how far the runner still has to go (free room, which uses his arrival time, covers part of that). Training on real
passes to where the ball actually went would fix it.

**Pass attempted.** $p_{\text{play}}(r,c)$ uses the same inputs plus how the option compares with the passer's best
other option at that moment (its chance of arriving and its xThreat gain), fitted to which option was actually played
and calibrated the same way (AUC 0.634). It leans most on the nearest defender to the ball and to the spot, the
receiver's speed and the pass's forward and sideways distance.

## 8. The suggestion and usable space

**Quality.** Each teammate's target spot maximizes

$$
Q(r,c) = p_{\text{succ}}(r,c) \cdot \text{keep}\big(\text{room}_r(c)\big)
$$

and teammates are ranked by the space they can reach times $p_{\text{succ}}$ times keep. A suggestion reads as
*contested* when $p_{\text{succ}} < 0.70$, when $\text{room} < 4\ \text{m}^2$, when $p_{\text{play}} < 0.20$ (rarely
tried), or when the passer would have to turn $120°$ or more.

**Usable space.** Split the opened space at its peak into separate pockets $k$; each is worth its value times the
quality of the best pass into it (from the three teammates best placed to reach it):

$$
\text{usable share} = \frac{\sum_k S_k \cdot \max_{(r,c) \in k} Q(r,c)}{\sum_k S_k}, \qquad
S_{\text{usable}} = S_{\text{opp}} \cdot \text{usable share}
$$

so usable space is in the same units as $S_{\text{opp}}$ and never larger.

## 9. Checking it

Every movement the review draws is graded by eye with the model on screen, one question per possible false positive
or false negative: is it a real run, was every marked defender really pulled out of position and by this movement, did
it pull a defender the model doesn't count, are the contours, the suggestion and the open/contested call right, and is
the data sound. The final review graded 310 cases (264 drawn at random). On the random draws: defender really
pulled 78.6%, by the right attacker 80.0%, contours right 92.1%, suggestion sensible 98.6%, open/contested call right
98.6%, and no missed pull among uncredited movements 91.1%. Full tables, themes and examples: `docs/FINAL_REVIEW.md`.

## Reference

Fernández, J., & Bornn, L. (2018). *Wide Open Spaces: A statistical technique for measuring space creation in
professional soccer.* MIT Sloan Sports Analytics Conference.
