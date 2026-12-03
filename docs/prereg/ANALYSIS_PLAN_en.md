**Convenience translation of the analysis plan.** The authoritative documents are the Russian originals: the
frozen plan v2.4, `docs/prereg/ANALYSIS_PLAN_v2.4_frozen_17c9c16.md` (SHA-256
`d9788a7310d6a1d8dcb5979b6a56ea457770c651beb76444be4d879cb1fd70ca`, RFC 3161 timestamp 2026-10-11 14:57:09 UTC
by freetsa.org; how to verify: `docs/prereg/README.md`), and its continuation `docs/ANALYSIS_PLAN.md`, whose
section 12 (deviation log) holds dated entries added after the freeze. This translation follows
`docs/ANALYSIS_PLAN.md` at commit `8870718`, with the later entries of section 12 (2026-11-14, planned outputs;
2026-11-22) added in the same version as the original entries. Where the translation and the original differ, the original
prevails.

**Translation conventions.**
- Kept as in the original: the Markdown structure, heading levels and numbering, tables (same rows and
  columns), lists, formulas and symbols, code identifiers, function and file names, config keys, run
  identifiers, commit hashes, URLs, and every number with its units, precision and formatting (for example, a
  space as the thousands separator, as in `90 000`). Hypothesis labels (H1a, H2b, RQ3 …), cell names (C1–C5,
  D1) and entry and comment codes (A1–A5, B1–B3, E2-3, O-1, C-4, M1–M18, N1–N15 …) are unchanged.
- Labels written with Cyrillic letters are transliterated: operators and list items (а), (б), (в), (г) → (a),
  (b), (c), (d); Приложение А, Б → Appendix A, B (А.1 → A.1); the BCW tables Т3, Т4 → T3, T4.
- The pre-registered outcome wordings, i.e. the sentences that the plan fixes for the paper (in §2 and §10,
  and the wordings that entries of §12 add or re-read), are translated and followed by the Russian original in
  parentheses, «…», because they were registered verbatim. Later references to an outcome label that has
  already been given with its original use the English label only. Other quotations are translated only.
- «пользователь» (the owner of the project, who approved changes) is rendered as "the authors";
  «оркестратор» / «штаб» (the AI coding assistant that coordinated the work) as "the coordinating AI
  assistant"; «согласовано: пользователь (дата)» as "agreed: the authors (date)". The marker [пилот] is
  rendered as [pilot].
- [Translator's note: "the reviewer" (plan reviews of rounds 0 and 1, the diff check, the consultations and
  the manuscript reviews r1 and r2), the audits (E0, G1, G2) and "the agent" refer to internal reviews, audits
  and work performed by AI agents of the project; they are not peer reviews by the journal. The files they
  wrote (`docs/reviews/`, `docs/streams/`, `docs/PLAN.md` and similar paths cited in the plan) are internal
  working documents and are not part of the code archive; the use of AI in the study is described in the paper
  (Section 4.6 and the declaration).]

---

<!-- STATUS: FROZEN cf5560b3dd67f7eb2f2e4dd82ff1eb9581f91f9e 2026-10-08 -->
# ANALYSIS_PLAN.md — pre-registration of the study

**Status:** FROZEN **v2.4** (2026-10-08, decision of the authors; plan text: commit `cf5560b`).
History:
- v2 was reworked following the round-0 review (`docs/reviews/2026-10-04-q1-g0-plan.md`, M1–M18) and the G0
  decisions of 2026-10-07: the journal Computers & OR, the reviewer's framing, the quantum part moves to the
  master's thesis, the Russian market is exploratory.
- v2.1 incorporates the mandatory changes of round 1 (`docs/reviews/2026-10-07-q1-g0-plan-round1.md`, N1–N13)
  and some of the optional ones.
- v2.2 incorporates 7 small changes from the diff check
  (`docs/reviews/2026-10-07-q1-g0-plan-round1-check.md`). Per the reviewer's verdict, after them the plan is
  frozen without a new check.
- v2.3 refines the data following the E0 audit (`docs/reviews/2026-10-08-audit-e0-additions.md`, F-1, D-2):
  the FF49 rate and the US spin-off days. The design does not change.
- v2.4 changes the primary RQ3 operator following the reviewer's consultation
  (`docs/reviews/2026-10-08-q1-rq3-operator-consult.md`): fixed small gap levels turned out to be unreachable
  through support replacements, so the primary operator is now (d) "k best supports", and (b) is descriptive.
  In RQ1: a lower bound K = 3 and a time-based sampler batch size **[pilot]**, following a design diagnostic
  without outcomes (§9).

Maps "comment → where fixed" are in Appendix A.

**Freeze.**
1. The reviewer's diff check v2 → v2.1 on the mandatory items: done; the changes are v2.2.
2. Public timestamp: a repository tag and a Zenodo release with a DOI, or an OSF registration with the file's
   SHA-256 (set by the authors, M2).
3. The first line changes to `<!-- STATUS: FROZEN <commit-sha> <date> -->`: done 2026-10-08. From then on,
   changes are made only in §12 "Deviation log" (this is checked by the hook `.claude/hooks/guard_files.py`).
4. **The pilot is launched only after the public timestamp.**

**Why.** The plan is fixed *before* the confirmatory runs, so that metrics, tests and wordings are not
adjusted to the result. Everything obtained earlier (the ISP RAS paper, HEADLINE v1–v4, the E0 exploration) is
considered **exploratory**: it generated the hypotheses, but they are confirmed only by new runs on new
instances, seeds and periods (§9).

**Parameters set by the pilot.** The mark **[pilot]** means that the value is chosen before the main runs by
the rule written here. The pilot runs only on calibration instances and on the FF49 pilot period (§3); these
do not enter the confirmatory analysis. The chosen values are written into §12 before the first confirmatory
run.

---

## 1. Framing

**Working title [G0, with the supervisor]:** *When does solver quality matter? A pre-registered benchmark of
exact methods and QUBO-based heuristics for cardinality-constrained portfolio selection, from in-sample
optimality to out-of-sample performance.*

**Journal:** *Computers & Operations Research* (Elsevier). The quantum part (QAOA, GPU simulation, the
Octillion chip) is not part of the paper; it is in the master's thesis (decision of 2026-10-07).

**Problem.** The MV model with cardinality, long positions only:

`min f(w) = −μᵀw + (λ/2)·wᵀΣw` subject to `Σw = 1`, `l·z ≤ w ≤ u·z`, `Σz ≤ K` (for ORlib `= K`, §3),
`z ∈ {0,1}^N`.

- `l` is the minimum buy-in (R16); `l = 0` for all families except ORlib.
- μ and Σ are annual, λ is the risk-aversion coefficient. Then `−f(w)` is the annual in-sample certainty
  equivalent (CE), and the gap `ĝ_CE = (f − f*)·10⁴` is measured in bp of CE.
- The variant with turnover `+ c·Σ|w − w_prev|` is exploratory only (§9, M13).

**Contributions.** For C&OR there are three: two methodological and one empirical.
1. **A gap-attribution protocol for the surrogate pipeline** "QUBO sampler → pool of K-subsets → convex
   refinement".
   - The central object is the **surrogate ceiling** `E_form(m)`: the gap of an oracle that returns the m best
     states of the equal-weight binary-inclusion surrogate.
   - It is the limit to which the pipeline converges as the sampler minimizes *the given* surrogate better and
     better. This covers both an ideal annealer and QAOA.
   - It is not a lower bound for every sampler: with `E_samp < 0` the pipeline beats the ceiling (RQ1).
2. **A fair benchmark** of QUBO heuristics against open-source exact methods and direct local search on the
   true objective, on instances with binding cardinality. Effects are estimated with a band of practical
   equivalence (RQ2, the core of the paper).
3. **A protocol for assessing the out-of-sample value of accuracy**: certified k best alternative supports
   with the actual gap dose, equivalence tests, a GMV arm for contrast with Gilli & Schumann (RQ3). Controlled
   injection through support replacements is descriptive.

**Relation to the ISP RAS paper (M1).** The same problem, pipeline and markets. The differences are disclosed
in the manuscript section "Relation to prior work", with a table "what was there → what was corrected → what
is new", and in the cover letter, with a list of the published claims that are replaced.
- The abstract of the previous paper names three gap mechanisms, but its experiments did not separate them
  (the text of the previous paper acknowledges this). The RQ1 attribution is a new result, not a repetition.
- A correction is not sent to the ISP RAS journal (decision of the authors, 2026-10-04). Therefore legacy
  numbers are not used in the new paper, including the unpublished "21.6× speed-up".
- The recomputation of Exp. D with the corrected engine (`docs/E0_legacy_delta.md`) is an appendix only, not a
  new result.
- Errors of the previous paper that must not be repeated: `docs/errata/ISP_RAS_2026_errata_draft.md`.
- Terminology: "QUBO-based heuristics" instead of "quantum-inspired" (R11).

## 2. Research questions and hypotheses

The confirmatory tests, their sides, cells and multiplicity corrections are collected in the register of §7.1.
Everything not listed there is estimation or description. Outcomes and wordings: §10.

### RQ1 (E1). Where is the limit of the surrogate, and what can get around it?

**Definitions.**
- **Refinement** `refine(S)` is the optimum of the true problem over supports within the K-subset S:
  - for `l = 0`, a convex QP on S with `0 ≤ w_i ≤ u` (the support may be smaller than S), which is consistent
    with `Σz ≤ K`;
  - for ORlib (`Σz = K`, `l = ε`), a QP on S with `ε ≤ w_i ≤ δ` for all securities of S; `f*` is computed
    under the same `Σz = K` (N11).
  - Denote `F(S) = f(refine(S))`. There is one implementation for all methods (§4).
- **Surrogate**: the equal-weight binary-inclusion QUBO, `w = x/K` (`cif.qubo.builder.build_selection_bqm`).
  For the oracle the constraint `|S| = K` is imposed as a hard constraint, not through a penalty, so `E_form`
  does not depend on the penalty multiplier (M3).
- **`T_m`**: the m best K-subsets by surrogate energy, by full enumeration (`C(N,K) ≤ 2·10⁶`).
- **`f*`**: the certified optimum of the true problem (§5).
- **Surrogate ceiling:** `E_form(m) = min_{S ∈ T_m} F(S) − f*`.
- **Pipeline (attribution protocol):**
  - one sampler call yields unique feasible K-subsets, ordered by surrogate energy;
  - `P̂_m` is the first m of them; if there are fewer than m, `P̂_m` is all there are, and their number is
    reported (minor 2);
  - `E_pipe(m) = min_{S ∈ P̂_m} F(S) − f*`.
- **Sampler residual:** `E_samp(m) = E_pipe(m) − E_form(m)`. A negative residual means that the diversity of
  the pool is worth more than exact minimization of the surrogate.
- **Normalization** (§5): `ĝ = (F − f*) / s*`.

This is an **attribution**, not a decomposition into independent causes: `E_pipe = E_form + E_samp` is an
identity. The penalty, the temperature schedule and the pool size are factors that modulate `E_samp`. They are
analyzed with the nested models of §7.3.

**RQ1 cells (N9).**
- Family `factor`, `λ = 5`, `l = 0`, `u = 1`, default generator parameters except for the factor `h`.
- `h = vol_dispersion ∈ {0.15, 0.45}` is the **dispersion of volatilities (and of β)**: the generator also
  changes μ through β (minor 13).
- `N ∈ {16, 24}`, 40 test seeds per N. The seeds are **shared** between the levels of h; the design is paired:
  80 pairs, 160 instances.
- K is set **per pair**: `K = min(8, max(3, ⌊min(s_cont(h = 0.15), s_cont(h = 0.45))/2⌋))`. K is common within
  a pair, both halves bind, and enumeration stays within `C(24, 8) ≈ 7·10⁵`. The binding depth `s_cont/K` is
  reported by h.
- The lower bound 3 (v2.4) removes degenerate pairs with K = 2. There `T_200` covers 72 % or more of all
  K-subsets (`C(24, 2) = 276`, `C(16, 2) = 120`), and `E_form(m ≥ 50)` is trivially zero. Design diagnostic on
  seeds 90 000–90 199 (only `s_cont` and K, §9): with the bound 2, 3 % of pairs have K = 2 at each N; with the
  bound 3, both halves bind in 99.5 % of pairs at N = 16 and in 100 % at N = 24.
- Pairs are not replaced. The share of binding instances (`s_cont > K`) and the actual coefficient of
  variation of volatilities are reported by h.
- Confirmatory claims of RQ1 are made only at `N ≤ 24`, where `f*` and `T_m` are certified. Larger N are not
  considered in RQ1.

**Hypotheses.**
- **H1a (the ceiling grows with the dispersion of volatilities).** `E_form(m₀)` at `h = 0.45` is larger than
  at `h = 0.15`.
  - Test: one-sided Wilcoxon signed-rank test, stratified by N, on the within-pair differences.
  - `m₀ = 50` if, on the 40 calibration pairs (§3), `E_form(50) > τ` for at least 20 % of instances; otherwise
    `m₀ = 1` **[pilot]**.
  - Estimates (not tests): the share of instances with `E_form(m) > τ`, `τ = 10⁻³`, at `m ∈ {1, 50}`, with
    Wilson CIs; magnitudes with bootstrap CIs.
  - The direction is expected a priori: the equal-weight surrogate is exact when the optimal weights are close
    to equal. Therefore the magnitude is what is informative, and the test is a check (N9).
- **H1c (replication of the exploratory finding on unseen families, M2, M6).** With an equal end-to-end budget
  of 10 s and equal tuning (§6), tabu gives a smaller final gap than SA.
  - The final gap is the incumbent of the anytime run at 10 s, median over 10 seeds.
  - Cells: C1–C3 (`factor`, N = 100, 200, 400), all test instances (60–120 by the n rule, §3).
  - Test: one-sided signed-rank, stratified by N. No certificate is needed: the difference `F_tabu − F_SA`
    does not depend on `f*`.
  - This is a *held-out replication* of an exploratory finding. The direction has been shown independently by
    Lozano (2026), so the contribution is the rigorous set-up. ORlib is descriptive: 5 clusters give a minimum
    exact p = 1/32 (N8).
- **Pool (formerly H1b, M5).** The pools are nested, so monotonicity in m holds by construction and is not
  tested. The "quality vs. total time" curve over `m ∈ {1, 5, 20, 50, 200}` is estimated descriptively.
- **Mechanism of the SA plateau (formerly H1d): exploratory (M6).** Nested factors of §7.3: the penalty
  multiplier (SA, tabu), the β range (SA only), the move type (flip vs. a K-preserving swap).

### RQ2 (E2). Are QUBO heuristics needed, compared with exact methods and direct local search?

Binding instances only (`s_cont > K`, R4). **Class representatives** are compared. They are selected on
calibration by a single criterion, the median PI over 10 s (§6, N6):
- **exact:** the best of {SCIP big-M, SCIP perspective with `D = λ_min·I`, SCIP perspective with D from an
  SDP, OA with a HiGHS multi-tree master problem (Bertsimas & Cory-Wright 2022, without ridge)}. The SDP
  variant only at N ≤ 150: above that, the dense SDP problem does not fit in memory (exploratory E0
  measurement), and there are three candidates. For the SCIP variants, `misc/usesymmetry` is a tuning
  parameter (App. B);
- **QUBO pipeline:** the best of {SA, tabu, swap-SA} after equal tuning;
- **direct local search (LS) on the true objective:** greedy selection + single-security swaps with refinement
  and restarts, without the surrogate (the class of Di Gaspero et al. 2011).

**Estimand (minor 3).** Per instance: `R = PI(QUBO) / PI(exact)` (H2) and `R_b = PI(QUBO) / PI(LS)` (H2b). PI
is the primal integral over 60 s with the common start (§5). For stochastic methods the median over seeds is
taken; for SCIP, over permutation seeds. `R < 1` means that QUBO is better.

**Confirmatory estimate (N8)**: pooled: the mean of `log R` over cells C1, C2, C3, C5 (and C4 if it is
admissible, §3) with equal cell weights. ORlib within C5: the mean over ports of the means over λ.
- 95 % CI by stratified bootstrap: instances within cells, ports in C5.
- Cells: descriptive, with simultaneous 99 % CIs (Bonferroni).
- The band of practical equivalence is `[1/1.5, 1.5]`.

**Outcomes of H2 and H2b** (the same for both, §10):
- "QUBO better" («QUBO лучше»): the CI lies entirely below 1/1.5;
- "QUBO worse" («QUBO хуже»): the CI lies entirely above 1.5;
- "practically equivalent" («практически эквивалентны»): the CI lies within the band;
- "direction established, magnitude undetermined" («направление установлено, величина не определена»): the CI
  excludes 1 but crosses an edge of the band;
- "inconclusive" («неопределённо»): otherwise.

H2b answers the question of whether the QUBO detour is needed at all (M7, M11).

**Secondary.**
- Time-to-target, with the same outcomes (§5).
- For exact methods, `t_primal` and `t_cert` separately.
- Performance profiles.

**Baseline validation (M11).**
- The exact stack solves the original BCW problem (2022, Table 3: ORlib with a return constraint) and, if
  downloading FG is permitted, WK (Table 1). The ratio "our stack / published" is reported.
- If the ratio is greater than 10, the RQ2 conclusions are worded only as a comparison with *open-source*
  exact methods, and the outcome "QUBO better" is accompanied by a caveat about the baseline.

### RQ3 (E3). Does optimization accuracy matter out of sample?

**Markets.**
- **FF49 is primary.** It is a "laboratory without survivorship bias": cardinality over industry portfolios is
  economically weaker than over stocks, and costs for an industry portfolio are notional.
- **US is secondary**, H3a for MV only.
- **RU** is exploratory, and only with per-security dividends (§3): a Cbonds export, plus a register of
  payments from official disclosures for the issuers missing from it. Otherwise RU is excluded from the paper:
  at the index level there is no optimization.

Walk-forward parameters: §3.

**Arms.**
- **MV:** the objective of §1 with `λ_f` (§3).
- **GMV:** `min wᵀΣw` with the same cardinality and u, as in Gilli & Schumann. In-sample gap
  `ĝ_CE = (λ_f/2)·(wᵀΣw − w*ᵀΣw*)·10⁴` bp (minor 5).

**Gap operators (M12, N2; v2.4).** For a fold f with certified optimum `w*_f`. In v2.3 the primary operator
was (b) with fixed levels. An exploratory measurement (§9) showed that small levels are unreachable through
support replacements, so the primary operator is now (d) (the reviewer's consultation
`docs/reviews/2026-10-08-q1-rq3-operator-consult.md`).

**(d) k best supports: primary.**
- **Rank.** The objects are distinct *refined* portfolios: the supports `T = supp(refine(S))` over K-subsets
  S, ordered by `F`; the support is `{i : w_i > 10⁻⁶}`. These are exactly what the "pool → refinement"
  pipeline outputs when it misses.
- **Enumeration.**
  - Rank 1 is the certified optimum, `T_1 = supp(w*_f)`.
  - Rank k + 1 is the optimum of the MIQP (`Σz = K`, `w ≤ u·z`, `l = 0`) with superset cuts
    `Σ_{i∈T_j} z_i ≤ |T_j| − 1` for all found `j ≤ k`. With `l = 0` the optimum is the same as with `Σz ≤ K`.
    The equality is needed so that the list consists exactly of refinements of K-subsets: with `Σz ≤ K` the
    MIQP also returns portfolios on fewer securities that no K-subset yields (exploratory check by enumeration
    at N = 8 and 12).
  - The list is exhaustive for refinements of K-subsets, has no repetitions and is ordered by `F`: an allowed
    set that contains `T_j` is refined to a portfolio no worse than `T_j`.
  - Ordinary no-good cuts on z are incorrect: with `l = 0` the same portfolio is returned with a different set
    of z (on a non-binding fold, `C(N − |supp|, K − |supp|)` copies of the optimum).
- **Rank portfolio**: `refine(T_r)` (the common refinement, `l = 0`, the fold's u). **Dose**:
  `ĝ_{f,r} = (F(T_r) − f*)·10⁴` bp CE; for GMV, by the arm's formula.
- **Ranks:** FF49, both arms: 2–33 (R = 32); US-MV: rank 2 only.
- **Certificate:** every rank MIQP with `limits/absgap = 10⁻⁶·s_ref`, as for the optimum, limit 600 s. The
  dose is recomputed by exact refinement and does not depend on the MIQP tolerance.
- **Ties:** portfolios with equal `F` (chains of adjacent ranks with differences no larger than SCIP's
  absolute gap `10⁻⁶·s_ref`) are ordered lexicographically by the sorted support. Rank 1 (the optimum) is not
  permuted: an alternative equal to it is marked as a tie with dose ≈ 0. To check for a tie at the boundary,
  rank R + 2 is enumerated; a tie at the boundary is reported but does not exclude the fold. The share of ties
  (the share of pairs of adjacent ranks 1–33 with equal `F`) is reported by arm on `F_k`. Nearly coincident
  portfolios (differing by a security with a weight of order 10⁻⁴) are separate ranks.
- **SCIP warm start:** the best single-replacement neighbor.
- Rank 2 is the best portfolio that does not contain the whole support of the optimum. On binding folds it is
  usually the best single-replacement neighbor. These are the *best* errors, a replacement by an analogue that
  is close in its estimates, so the conclusion does not carry over to an arbitrary error of the same size
  (§10).

**(b) Support replacements: descriptive.**
- Levels `g ∈ {1, 2, 5, 10, 25, 50, 100}` bp CE; at each level R = 30 replicas are built with in-sample gap
  `ĝ_CE ∈ [g, 1.1·g]`.
- The states are K-subsets. Start `S₀ ⊇ supp(w*)`: the support of the optimum, completed with the securities
  with the largest weights in the continuous relaxation; `F(S₀) = f*`.
- Move: a swap of one security in S for one outside S, with equal probability.
- Energy: `E(S) = max(0, g − ĝ(S)) + max(0, ĝ(S) − 1.1g)` (distance to the band).
- Metropolis acceptance with temperature `T = 0.25·g`.
- A replica is the state at the moment of the **first hit** of the band. Each replica is an independent chain
  from `S₀`.
- At most 200 steps per chain and 11 chains per replica (the first one and up to 10 restarts). There is no
  time limit: the work is bounded deterministically, at most 66 000 refinements per fold–level pair, so the
  status of a level does not depend on the machine. `n_evals` is reported.
- **Reachability check before MCMC:** `ĝ` for all single-replacement neighbors of `S₀`. If the smallest
  positive `ĝ` among them is greater than `1.1·g`, the level is unreachable on the fold and MCMC is not run.
- A level is reached on a fold only if all 30 replicas are found.
- Seeds: `SeedSequence((base, fold, level, replica))` (minor 6).
- Replicas are independent across folds. The extra turnover that this creates does not enter the pre-cost
  metric (N1).
- Reported: the shares of folds where a level is reached, the distribution of the actual `ĝ`, the rejection
  rate, the turnover of the replicas against the optimum, and the Sharpe differences at the reached levels
  (per replica and averaged). The constructs of v2.3 are kept only for this description and are no longer
  **[pilot]**: L is the set of levels reached on at least 80 % of the folds of the pilot period;
  `L_a = {g ∈ L : g ≤ g*}`; `F_a` and `F_b` are the folds where all levels of `L_a` and of L are reached.

**(a) Weight perturbation on the optimal support: descriptive.**
- `w(t) = (1 − t)·w* + t·v`, `v ~ Dirichlet(1)` on `supp(w*)`, with rejection sampling so that `v ≤ u`.
- t is found by bisection. No projection is needed: a convex combination of feasible points is feasible.
- Caveat: on average v is the equal-weight portfolio, so (a) acts as shrinkage towards 1/K. This is a
  regularization that may improve out-of-sample results.

**(c) Incumbents of real solvers: for H3c.** SCIP with a 10 s limit; tabu, SA and LS with an end-to-end budget
of 1 s.

**Fold set `F_k`.**
- `F_k` is the set of folds of the confirmatory period where the optimum and all ranks needed by the analysis
  are certified: for FF49, ranks 2–33 in each arm; for US, rank 2. For FF49 the set is common to the MV and
  GMV arms: a fold stays only if the conditions hold in both arms. In this way the contrast between the arms
  (§10) is computed on the same folds.
- Otherwise the fold is excluded **from all paths** (optimum and ranks), and the panel is balanced. A fold
  with fewer than R + 1 distinct refined portfolios (degenerate, `N_f ≤ K + 1`) is also excluded.
- There is no selection based on the structure of the gaps. On excluded folds, the days of the test window
  drop out of the comparison for all paths.
- Reported: the share of excluded folds, the distribution of `ĝ_{f,2}` (median, quartiles, share `≤ g* = 10`
  bp) broken down into binding and non-binding folds, and the distributions of `ĝ_{f,r}` by rank.

**RQ3 metrics (N1, N3).**
- **Rank-r path**: a walk-forward in which the rank-r portfolio is held on every fold of `F_k`.
- **MV, primary:** the difference in the annualized Sharpe ratio of excess returns **before costs** (rank-r
  path minus the optimum).
- **MV, secondary:** net Sharpe, CE difference (γ = λ_f), turnover, costs.
- **GMV, primary:** the out-of-sample variance ratio; equivalence: `log(1 − δ) ≤ log(σ²_r/σ²_*) ≤ log(1 + δ)`.
  Secondary: Sharpe before costs.
- **"Before costs"**: an engine pass with `tc = 0`: the MV and GMV decisions do not depend on costs (there is
  no turnover in the objective). RF, execution, drift and universe are as in the main pass.

**Hypotheses.**

**H3a (equivalence, rank 2).** The rank-2 path against the optimum. The primary test is **FF49-MV**. The
secondary confirmatory tests are FF49-GMV and US-MV, with Holm over the two (N3): separately for the TOST
p-values and for the two-sided p-values. The TOST p-value is the smallest α at which the `1 − 2α` interval
lies inside the margin.
- **MV margin:** SESOI of 25 bp CE per year. `Δ_SR = 0.0025/σ*`, where σ* is the annualized volatility of the
  pre-cost excess return of the MV optimum on the FF49 pilot period **[pilot]**. US uses the same `Δ_SR`.
  Sensitivity: `Δ_SR ∈ {0.02, 0.05}`.
- **GMV margin:** `|σ²_r/σ²_* − 1| ≤ δ`, where `δ = (0.005/λ_f)/σ²_*`, and `σ²_*` is the variance of the GMV
  optimum on the pilot **[pilot]**. The numerator is the variance increment equal to the same 25 bp CE:
  `(λ_f/2)·Δσ² = 0.0025`.
- **Procedure:** TOST on the 90 % CI of the difference (rank 2 minus the optimum) and a two-sided test at
  α = 0.05, one test of each kind per arm.
- **Outcomes:**

  | TOST | Two-sided | Outcome |
  |---|---|---|
  | passes | not significant | "equivalent" («эквивалентны») |
  | passes | significant | "distinguishable, but within the SESOI" («различимы, но в пределах SESOI») |
  | fails | significant | "differ" («различаются») (the sign from the estimate, the magnitude from H3b) |
  | fails | not significant | "inconclusive" («неопределённо») |

**H3b (dose–response across ranks, two-sided).**
- The estimand is the OLS slope b of the regression of `ΔSR(r)` on `log ḡ_r` over the ranks
  `r ∈ {2, 3, 5, 9, 17, 33}` on `F_k`. Here `ḡ_r = mean_{f∈F_k} ĝ_{f,r}`, and `ΔSR(r)` is the pre-cost Sharpe
  difference between the rank-r path and the optimum.
- `ḡ_r` is non-decreasing in r by construction, so there is spread along the x axis. The x values are
  deterministic in-sample and shared by all bootstrap samples: the uncertainty of the slope is over time only.
- CI: 95 % percentile, joint circular block bootstrap of the seven paths (the optimum and six ranks),
  B = 4999, block length: §7.4. The test is two-sided: significant if the CI does not cover 0.
- The primary test is FF49-MV, separately (as for H3a). FF49-GMV is secondary (the slope of the log variance
  ratio), one test at α.
- Sensitivity: regressor `log r`; all ranks 2–33.
- If some `ḡ_r ≤ 0` (ties with the optimum on all folds), the logarithm is undefined and H3b is descriptive.
  The leverage of the rank-2 point in the regression is reported.
- Interpretation: "along the series of the best alternatives" («вдоль ряда лучших альтернатив»), not the
  effect of a constant dose. The conclusion "every x bp of gap costs y bp out of sample" («каждые x б.п.
  зазора стоят y б.п. вне выборки») is admissible only with a significant b, not from a failed TOST.

**H3c (calibration of real solvers, FF49-MV).**
- For tabu, SA and LS (operator (c); configurations tuned for N = 100), the residual is the observed pre-cost
  Sharpe difference (solver path minus the optimum, on `F_k`) minus the prediction of the H3b curve
  `a + b·log(dose)`.
- The dose is the solver's actual `ĝ_CE` averaged over `F_k` (zero where it found the optimum). A prediction
  is made only if the dose lies in `[ḡ_2, ḡ_33]`; otherwise H3c is descriptive for that solver. This is an
  approximation: a solver mixes rank 1 on most folds with ranks r on some, while the curve is built from
  "always rank r" paths.
- Descriptive: the distribution of the solver's ranks across folds (1; 2–5; 6–33; > 33).
- Each residual is tested by TOST with margin `Δ_SR`; IUT: the conjunction over the solvers with a prediction.
  SCIP is excluded: its gap is zero by construction.
- The net Sharpe difference of the actual paths and their turnover are reported as separate estimates with CIs
  (stationary bootstrap, §7.4): for real solvers the extra turnover is part of their behavior.
- H3c is descriptive if fewer than two solvers have a median actual gap over `F_k` of ≥ 1 bp, or if fewer than
  two solvers have a prediction. On FF49 with N ≈ 49 this is likely, and this is stated in advance (minor 11).

**Positioning.** The core, "beyond a certain accuracy, improvement does not pay off", is present in Gilli &
Schumann (J. Heuristics 2011; Ann. Oper. Res. 2012). Our contribution is a formalization:
- a certified optimum and certified k best alternatives with the actual dose;
- an objective with μ versus GMV;
- equivalence;
- data with survivorship control.

No "for the first time" wording.

**Motivation (exploratory, legacy data, E0 v5).** Under a single decision rule, tabu misses the certified
optimum on some of the folds, while the out-of-sample difference after Holm is not significant
(`runs/20261004-222712-…`, `runs/20261004-224319-…`). In the manuscript this is motivation, not a result.

## 3. Instances and data

**Families and roles.**

| Family | Source | Parameters | Role |
|---|---|---|---|
| `factor` | `cif.instances.factor.factor_instance` | `λ = 5`, `l = 0`, `u = 1` | confirmatory: RQ1, RQ2, H1c |
| `boot` | bootstrap over the S&P 500 at a date | `l = 0`, `u = 1`, λ by the rule (below) | RQ2 (C4), if admissible |
| `orlib` | OR-Library port1–5 (31–225 securities) with the constraints of Chang et al. (2000): `Σz = K = 10`, `ε = 0.01`, `δ = 1`; own λ grid `corner` of 25 values (`cif.instances.orlib.orlib_lambda_grid`) | — | RQ2 (C5, clusters by port); H1c: descriptive |
| `dense` | legacy `Σ = 0.005·AAᵀ + 0.01·I` | `λ = 5`, `l = 0`, `u = 1`, `K = ⌈N/4⌉` | stress test only, descriptive (R14) |
| `fg`, `minlplib` | Frangioni–Gentile; MINLPLib `portfol_classical*` | the original problem of the set | validation of the model and the baseline only; FG if downloading is permitted |

- **ORlib, `Σz = K` (N11).** All methods on ORlib solve the problem with exactly K securities: in this way
  `refine(S)` is consistent with `f*`. Whether this coincides with the original paper of Chang is checked
  against its text, and the result is written into §12. The protocol stays `= K` in any case and is called
  "Chang constraints, own λ grid".
- **Standard sets (M9).** Only the variant with the Chang constraints coincides with the model of §1. For
  validation against BCW and WK the exact stack solves the original problem of the set (with a return
  constraint); such problems are not fed into the QUBO pipeline.

**The `boot` base (N12).**
- Instance with seed s: the formation date d is drawn with equal probability among the month-ends of
  2013–2025.
- Universe: `select_universe(d, n = 200)` (S&P 500 at the date, top-200 by dollar volume).
- Window: 756 trading days before d, bootstrap of days with replacement; μ is the sample mean, Σ is
  Ledoit–Wolf.

**RQ2 cells.**

| Cell | Family | N | K | Instances |
|---|---|---|---|---|
| C1 | factor | 100 | `⌊s_cont/2⌋` | 20 |
| C2 | factor | 200 | `⌊s_cont/2⌋` | 20 |
| C3 | factor | 400 | `⌊s_cont/2⌋` | 20 |
| C4 | boot | 200 | `⌊s_cont/2⌋` | 20, subject to the condition below |
| C5 | orlib | 31–225 | 10 | binding (port, λ) out of 5 × 25 |
| D1 (descriptive) | dense | 100, 200 | `⌈N/4⌉` | 20 + 20 |

- In C1–C3 binding holds by construction: `⌊s_cont/2⌋ < s_cont`.
- **C4 (N7).** `u = 1`; λ is the smallest of {5, 10, 20} at which the median `s_cont` over the 10 calibration
  `boot` instances is at least 20 (then K ≥ 10) **[pilot]**. If there is no such λ, C4 becomes descriptive and
  does not enter the pooled estimate.
- Number of instances per cell: `n = max(20, ⌈(2·1.96·SD/ln 1.5)²⌉)`, but no more than 40. SD is the largest
  of the standard deviations of `log R` and `log R_b` on the calibration instances of the same cell
  **[pilot]**.
- Diagnostics in every row: `s_cont`, `binding`, the condition number of Σ, the coefficients of variation of
  volatilities and of μ.

**Calibration sets (N6).**
- Tuning for RQ2 and H1c: `factor`, 8 instances per N ∈ {100, 200, 400} (seeds 1000–1023), K by the rule of
  cells C1–C3. Tuning is done separately at each N. ORlib with N ≤ 100 and FF49 use the N = 100
  configurations; the other ORlib ports and C4 use the N = 200 configurations.
- The H1a floor rule: 20 `factor` pairs per N (seeds 1000–1019 at N = 16, 1020–1039 at N = 24), K by the same
  per-pair rule.
- C4: 10 `boot` instances (seeds 1100–1109).

**Seeds (M2).**
- Instances: calibration 1000–1999, test 2000–2999.
- Solvers: calibration 10 000–19 999, test 20 000–29 999.
- Random-number streams within a run: `SeedSequence` with entropy from the seed and the indices.

**Market data (E3).**
- **FF49** (primary).
  - Daily returns of 49 industries (value-weighted). RF: the monthly return of the one-month T-bill from
    French's monthly factor file, spread over the trading days of the month: the daily file rounds it to
    0.01 %/day (audit F-1). The version of the files is fixed by SHA-256 in the provenance (minor 7).
  - Missing values (−99.99) mean no data. An industry enters a fold if it has no missing values in the
    training window.
  - **Pilot**: the folds whose test windows lie within 1963-07-01 … 1972-12-31. Only for the [pilot] rules.
  - **Confirmation**: the folds whose test windows start no earlier than 1973-01-01 and end no later than
    2025-12-31, about 630 folds. Training windows may extend into the pilot period: they use only the past.
  - Downloading FF49 requires the authors' permission (it is not on the approved list).
- **US** (secondary).
  - S&P 500 at the date (`cif.data.sp500_pit`); test windows 2013-01 … 2025-12, about 155 folds.
  - On each fold: the top-100 by median dollar volume among the constituents that have at least 95 % valid
    prices over 756 days (`select_universe`).
  - Total return: Yahoo Adj Close, corrected on 32 days (`adjcorr-2`, R6, audit D-2): 26 days of `adjcorr-1`
    and six spin-off days with |r| > 10 % (ITT, VTR, DD, AIV, LDOS, HPQ), checked against SEC disclosures.
  - Sensitivity:
    - exclusion of securities with remaining days of irregular Yahoo adjustment factors (102 days: 95 with
      ratio > 1 and 7 with ratio < 1);
    - only folds where the data coverage of index members is ≥ 90 %.
  - A series that ends inside a window goes to cash at the last price. Sensitivity: a terminal return of −30 %
    and −100 % (M13).
  - rf: FRED `DTB3`.
- **RU** (exploratory, only with per-security dividends): IMOEX at the date; a tradability mask by security
  and day; rf: RUONIA.
  - Dividends: an export of the Cbonds calendar. It lacks delisted and relocated issuers (check of 2026-10-08:
    72 of the 101 tickers of the universe); their payments are taken from a register built from official
    disclosures, with a source for each payment.
  - Cbonds amounts are restated to the current number of shares after splits; they are brought back to the
    basis at the payment date using a table of splits.
  - Each payment is checked against the price drop on the ex-date, and the index-level total against the
    dividend flow MCFTR − IMOEX.

**Walk-forward (M13, N4).**
- Training 756 days, test 21 days, step 21; μ is the sample mean, Σ is Ledoit–Wolf; within the window,
  buy-and-hold with drift (R1).
- u: FF49, 0.20; US, 0.10.
- `K_f = max(⌈1/u⌉ + 1, ⌊s_cont,f/2⌋)`, with `s_cont,f` computed on the training window (no look-ahead). The
  problem binds if and only if `s_cont,f > ⌈1/u⌉ + 1`.
- **Binding lever:** `λ_f` is the smallest of {5, 10, 20} at which `s_cont,f > ⌈1/u⌉ + 1` on at least 70 % of
  the FF49 pilot folds **[pilot]**. If there is none, `λ_f = 20`, the share is reported, and RQ3 runs on all
  folds. US uses the same λ.
- Reported: the share of binding folds and the share of folds where the lower bound `K = ⌈1/u⌉ + 1` is active:
  in this regime `K·u ≈ 1`, and the weights are almost fixed.
- Costs: 10 bp per traded notional (main), sensitivity 0 and 30 bp.
- Objective: pure MV or GMV; the variant with turnover is exploratory.
- An execution lag of 1 day is a robustness check (`execution_lag`, O-9).

## 4. Methods

| Class | Method | Implementation | Key parameters |
|---|---|---|---|
| Exact | SCIP: big-M; perspective (`D = λ_min·I` or SDP) | `cif.classical.scip_native` (PySCIPOpt, SCIP 10) | 1 thread; ≥ 3 permutation seeds; variant chosen by calibration |
| Exact | OA, HiGHS multi-tree master problem (Bertsimas & Cory-Wright 2022) | HiGHS; subproblems: the common refinement | without ridge; competes for the role of representative |
| QUBO heuristic | Simulated annealing | `dwave-samplers` in the outer loop (§6) | tuning §6 |
| QUBO heuristic | Tabu search | `dwave-samplers`, restarts (R12), outer loop | tuning §6 |
| QUBO heuristic | Swap-SA (K-preserving swaps) | `cif.heuristics.swap_sa`, outer loop | tuning §6 |
| Classical heuristic | LS: greedy selection + swaps on the true objective with refinement and restarts | implemented before the pilot | tuning §6 |
| Continuous | MVO without cardinality; top-K rounding | Clarabel | common starting incumbent (§5) |

**Common refinement.** The pipeline, LS and the OA subproblems use one implementation of `refine`: a direct
call of Clarabel without CVXPY, reusing the problem structure. The cost of a call is reported (N5, minor 8).
SCIP single-tree OA, simulated bifurcation and QAOA are not part of the paper.

## 5. Metrics

**Gap normalization (M10).**
- `ĝ(f) = (f − f_ref) / s_ref`, where `s_ref = |μᵀw_ref| + (λ/2)·w_refᵀΣw_ref > 0`. The denominator is
  positive and does not pass through zero.
- Reference type `ref_type ∈ {certified, best_known}` (R9). In RQ3 the gap is in bp of annual CE.
- Berthold's primal gap: secondary, for comparability with the MIP literature.
- The code `cif.metrics.gap` is extended with a scale argument before the pilot.

**Certificate.** SCIP absolute gap `limits/absgap = 10⁻⁶·s_ref`, solve until the gap is closed (limit 2 h).
Needed wherever the optimum is needed: `f*` in RQ1, `w*_f` and the ranks of (d) in RQ3.

**Primal integral (M8, N5).**
- `PI(T) = (1/T)·∫₀ᵀ γ(t) dt`, where `γ(t) = min(1, ĝ(f_inc(t)))`; the reference is the best known value over
  all methods.
- Uncertified instances are not excluded in RQ2.
- **Common start:** top-K rounding of the continuous relaxation, with refinement, is passed to **all methods**
  as a warm start: to SCIP through `addSol`, to OA as the initial incumbent, to LS as the starting point, to
  the pipeline into the pool. The time to build it is charged to all, and from that moment γ of every method
  is no higher than its gap.
- The delay until the first *own* solution is reported separately. Variants for the sensitivity analysis:
  `γ = 1` until the own first solution, and the confined primal integral (Berthold & Csizmadia 2021).
- End-to-end time: building the model or the QUBO, solving, refinement.

**Anytime trajectories (N5).**
- SCIP: an event handler for new solutions.
- OA: the incumbent after each iteration of the master problem.
- Heuristics: after each batch of the outer loop (§6).
- LS: after each improving swap.

**Time-to-target (secondary).**
- End-to-end time until `ĝ ≤ τ`, `τ = 10⁻³` (main) and `10⁻⁴` (sensitivity).
- A run that does not reach the target is censored at the budget; the median over seeds is Kaplan–Meier.
- Sensitivity is to the censoring budget, not exclusion of censored runs (minor 9).

| RQ | Primary | Secondary |
|---|---|---|
| RQ1 | `E_form(m)`, `E_samp(m)` in normalized absolute units with CIs | share of feasible samples; Kendall's τ between the surrogate energy and `F(S)` |
| RQ2 | PI ratio over 60 s (common start) | TTT; `t_primal`, `t_cert`; delay of the first solution; performance profiles |
| RQ3, MV | difference in the Sharpe ratio of excess returns before costs | net Sharpe; CE difference; turnover; costs |
| RQ3, GMV | out-of-sample variance ratio | Sharpe before costs |

## 6. Computational protocol

- **Timing machine:** a dedicated CPU server in exclusive mode (decision of the authors, 2026-10-08: instead
  of the cHARISMa cluster). The server model is fixed before the pilot and written into §12.
  - At any one time, no more single-thread jobs than half the number of physical cores.
  - The CPU model, the frequency governor and the thread settings are written into the manifest (R10).
  - Laptop: smoke runs only.
- **One thread** for all solvers (`single_thread_env`, `threads = 1` for SCIP and HiGHS).
- **Outer loop of the heuristics (N6).** A heuristic repeats batches until the wall-clock budget is exhausted.
  - Batch: a sampler call (SA: `num_reads_b` reads; tabu: `num_restarts_b` restarts; swap-SA: `num_reads_b`),
    then refinement of the batch's new unique subsets, in order of energy, at most `m_b`.
  - The pool is cumulative, without repeated refinement.
  - A batch that will not fit into the remaining budget is interrupted: for SA and swap-SA through
    `interrupt_function`, for tabu by reducing the number of restarts.
- **Budgets.**
  - RQ2: 60 s end-to-end (N ≤ 400).
  - H1c: 10 s end-to-end.
  - RQ1 (attribution): one sampler call without the outer loop. The work per call is fixed (reads × sweeps for
    SA and swap-SA, restarts for tabu). It is chosen in the pilot so that the median call time of the tuned
    configuration on the calibration pairs of the given N is ≈ 1 s **[pilot]**. The levels of the nested
    factors of §7.3 use the same work; the call time is reported (v2.4).
  - E3 (c): 1 s.
- **Seeds.** Heuristics: 10 per instance. SCIP: ≥ 3 permutation seeds (`randomization/permutationseed`,
  `permutevars`, `randomseedshift`; implemented before the pilot).
- **Tuning (N6).**
  - Each heuristic, and the choice of the exact-method variant: up to 30 configurations, random search in the
    space of Appendix B.
  - The calibration set of the same N (§3), 3 seeds each.
  - Criterion: the median over instances of the PI over 10 s (for H1c, the median final gap at 10 s).
  - The winner is re-checked at 60 s on calibration. If at 60 s it is worse than the runner-up by more than
    5 %, the runner-up is chosen.
  - A tie within 5 % is resolved by the smaller median TTT.
- **Class representatives**: by the same criterion, after tuning (§2 RQ2).
- **Penalty scale:** `selection_penalty_scale` (`cif.qubo.builder`), multipliers {1, 3, 10, 30, 100}
  (minor 4).
- **TTT curves** (Aiex, Resende & Ribeiro 2007): 100 runs on 3 instances. The instances are those of median
  difficulty (median PI of the exact representative) among the calibration instances at N = 200 (minor 10).
- **Registration.**
  - Runner `cif.experiments.run` driven by a YAML config.
  - Confirmatory runs only from a clean tree, after the public timestamp.
  - Input data are hashed into the manifest.
  - A result without an entry in the registry is not used.

## 7. Statistical analysis

### 7.1. Register of confirmatory tests (M16, N8)

| Hypothesis | Cells | Statistic | Side | α | Multiplicity |
|---|---|---|---|---|---|
| H1a | 80 `factor` pairs, N ∈ {16, 24} | signed-rank on the differences of `E_form(m₀)` (h = 0.45 − 0.15), strata N | one (greater) | 0.05 | RQ1 family: Holm over {H1a, H1c} |
| H1c | C1–C3, all test instances (60–120) | signed-rank on the differences of the final gap at 10 s (tabu − SA), strata N | one (tabu smaller) | 0.05 | RQ1 family |
| H2 | pooled: C1, C2, C3, C5 (+C4) | mean `log R` with 95 % CI, band [1/1.5, 1.5] | — (estimation) | — | one pooled estimate; cells descriptive, 99 % CIs |
| H2b | the same | mean `log R_b` | — | — | the same |
| H3a, primary | FF49-MV, rank 2, folds `F_k` | TOST + two-sided | TOST and two | 0.05 | primary: separately |
| H3a, secondary | FF49-GMV; US-MV | the same (GMV: on the log variance ratio) | TOST and two | 0.05 | Holm over the two |
| H3b | FF49-MV (primary); FF49-GMV (secondary) | slope of `ΔSR(r)` on `log ḡ_r`, r ∈ {2, 3, 5, 9, 17, 33}, on `F_k`; joint block bootstrap of the seven paths, B = 4999 | two | 0.05 | primary: separately; secondary: one test |
| H3c | FF49-MV: tabu, SA, LS | TOST of the residuals, IUT over the solvers with a prediction (at least two) | TOST | 0.05 | IUT; descriptive under the rule of §2 |

### 7.2. RQ1–RQ2 (per instance)

- The per-instance summary is the median over seeds; success rates with Wilson CIs.
- Means of log ratios with a stratified bootstrap: instances within cells, ports in ORlib.
- Performance profiles (Dolan & Moré 2002) and TTT curves: descriptive.

### 7.3. RQ1 attribution models (N10)

- Response: `asinh(E_samp(m)/τ)`, a sign-preserving transformation that is also defined for `E_samp < 0`.
- The factors are nested, not crossed, so the models are separate for each sampler:
  - SA: penalty multiplier × β range × `log m`;
  - tabu: penalty multiplier × `log m`;
  - swap-SA: `log m`.
- All models include fixed effects of N and h and a random effect of the instance.
- The contrast between samplers: at the tuned configurations.
- Estimates with CIs are reported; there are no tests (exploratory).

### 7.4. RQ3 (time series)

- **Sharpe difference:** the Ledoit & Wolf (2008) test, studentized circular block bootstrap, returns in
  percent. HAC (QS with prewhitening) as a robustness check (`cif.stats`). The bootstrap is joint over time
  blocks for all paths of a market and arm; the unit of inference is time. For the descriptive (b), the
  difference is computed per replica and averaged.
- **Standard error of a contrast** (difference, slope, residual): HAC (QS with prewhitening) of the influence
  series of the linearized contrast. This is the LW2008 delta method; it differs from the four-moment HAC of
  LW only in the choice of bandwidth.
- **Block length**: the LW2008 calibration (Algorithm 3.1) on the pair (optimum, rank 2), using the arm's
  statistic (Sharpe difference for MV, difference of log variances for GMV), separately for each market and
  arm: a grid of daily blocks {1, 5, 10, 21, 42, 63, 126}, 1000 pseudo-series, 499 repetitions, fixed seed.
  The length found is used for all series of the joint bootstrap of that market and arm. For (b): the pair
  (optimum, mean of the replicas).
- **Sensitivity to the block length** (descriptive): H3a and H3b for both arms with fixed blocks of 21 and
  63 days. The VAR(1) pseudo-series of Algorithm 3.1 do not reproduce volatility clustering, and on GARCH
  synthetic data the calibration more often chooses block 1, with coverage slightly below nominal
  (exploratory, E0).
- **Variance ratio (GMV):** studentized circular block bootstrap following the LW2008 scheme for the
  difference of log variances; standard error: HAC with the delta method.
- **Non-studentized statistics** (CE difference, turnover): stationary bootstrap (Politis & Romano 1994),
  block length by Politis–White with the Patton–Politis–White (2009) correction.
- **Power pilot [pilot]**: FF49, pilot period:
  - the correlation ρ between the returns of the rank-2 path and of the optimum;
  - the half-width of the 90 % CI, rescaled from the length of the pilot to the length of the confirmation:
    `∝ √(T_pilot / T_conf)`.
  - If the rescaled half-width is greater than Δ, the outcome "inconclusive" is expected. This is written into
    §12 but does not change the design.
- **RU (exploratory):** the primary metric is the CE difference, unconditionally (N3).

## 8. Computational effort (estimate from E0 measurements and the cells of §3)

| Stream | Composition | CPU-h |
|---|---|---|
| E1 | 160 instances: enumeration of K-subsets (up to ~7·10⁵ QPs), nested sampler grid × 10 seeds; floor pilot | 40–80 |
| E2 | ~200 instances: 4 exact-class candidates on calibration; 2 representatives × 3 seeds × 60 s; references for TTT; 4 heuristics × 10 seeds × 60 s; tuning (3 N × 4 methods × 30 configurations × 8 instances × 3 seeds × 10 s); TTT curves | 250–550 |
| E3 | FF49 (~630 + pilot ~110 folds) and US (155) × arms; k best supports (FF49: ~740 folds × 2 arms × 32 MIQPs at N = 49, the reviewer's estimate 10–40 CPU-h; US: rank 2); (b) descriptive, at most 66 000 refinements per fold–level pair; real solvers; bootstrap | 60–250 |
| Pilots | calibration and power | 30–60 |
| Total with a ×1.5 margin | | ≈ 600–1400 |

No GPU is needed: the quantum part is in the thesis. Jobs for the server are prepared by the coordinating AI
assistant and **launched by the authors**. The authors confirm the server resources before G1.

## 9. Confirmatory and exploratory analysis

- **Confirmatory:** only the tests and estimates of the register in §7.1, on test instances, test seeds and
  confirmatory periods.
- **Exploratory (marked as exploratory):**
  - the mechanism of the SA plateau;
  - operators (a) and (b);
  - the variant with turnover;
  - the RU market;
  - the 504-day window;
  - alternative estimators of μ;
  - multithreading;
  - other K, λ and u;
  - FG and MINLPLib;
  - ORlib in H1c;
  - 300 s budgets.

  DSR has been removed (M16).

**Disclosure: what was seen before the freeze.**
- The legacy results of the ISP RAS paper and HEADLINE v1–v4.
- The check of external comments, the reanalysis of Octillion, the E0 audit (2026-10-04).
- The recomputation of the legacy configuration of Exp. D with the corrected engine
  (`docs/E0_legacy_delta.md`) and Exp. D v5 with diagnostics (legacy panels). In v5 the solver seed 2000 was
  taken from the test range of the instances; the seed spaces are now separated.
- An exploratory sweep of the penalty barrier (`scripts/explore_penalty_barrier.py`; legacy `dense`,
  calibration seeds 1000–1002, N = 100, K = 25). The outcome of H1c and of the SA mechanism is visible on it.
  Therefore H1c is a replication on unseen families, and the mechanism is exploratory.
- The design diagnostics of the round-1 reviewer on seeds 90 000–90 019 (outside all ranges of the plan):
  `s_cont`, admissibility of K, refinement time. Solver gaps and returns were not computed.
- Data: the correction of the Yahoo Adj Close (R6); a smoke run of the per-fold S&P universe (1/N only,
  without comparing strategies). Strategies were not compared on the new market data before the freeze.
- An exploratory measurement of the reachability of operator (b) of v2.3 on synthetic `factor` data: N = 49,
  u = 0.2, calibration seeds 1000–1004, 20 "fold × arm" pairs. Small fixed levels are most often unreachable
  through support replacements; this led to operator (d). Out-of-sample returns were not computed.
- Smoke runs of the RQ1 attribution on calibration seeds (N = 16: 1000, 1001; N = 24: 1020): a check of the
  pipeline. The rows contain E values, but they were not considered as a result.
- The RQ1 design diagnostic (v2.4) on seeds 90 000–90 199: `s_cont` and K of the pairs; outcomes were not
  computed.

**Decisions of the E0 audit incorporated into the plan.**
- An execution lag of 1 day (O-9).
- RUONIA over the 2022 closure: the fixing before the closure; the actual fixings as a sensitivity analysis
  (O-1).
- A tradability mask by security and day (O-4).

## 10. Interpretation rules

The paper is publishable under any outcome: the wording is chosen by pre-specified rules.

| Result | Wording |
|---|---|
| H1a confirmed | "With a larger dispersion of volatilities (and of β), the ceiling of the equal-weight surrogate is higher" («При большем разбросе волатильностей (и β) потолок равновесного суррогата выше»); the magnitudes of `E_form` as estimates |
| H1a not confirmed | "No dependence of the ceiling on the dispersion of volatilities was found" («Зависимость потолка от разброса волатильностей не обнаружена»); the shares `E_form > τ` as estimates |
| H1a at `m₀ = 1` (floor rule) | the conclusion at m = 1 by the test; a statement about m = 50 only from the estimate of the share `E_form(50) > τ` on the test pairs |
| H1c confirmed | "The exploratory finding (tabu better than SA under an equal budget) replicated on a new family" («Вывод разведки (tabu лучше SA при равном бюджете) повторился на новом семействе») |
| H1c not confirmed | "The exploratory finding did not replicate on the new family" («Вывод разведки на новом семействе не повторился») (without claiming the opposite) |
| H2 / H2b: QUBO better | "The QUBO pipeline approaches the optimum faster than the exact method (local search)" («QUBO-конвейер быстрее приближается к оптимуму, чем точный метод (локальный поиск)»); where: by cell |
| H2 / H2b: QUBO worse | "The exact method (local search) is not inferior to, and outperforms, the QUBO pipeline" («Точный метод (локальный поиск) не уступает и превосходит QUBO-конвейер») |
| H2 / H2b: equivalent | "Practically equivalent (within ×1.5)" («Практически эквивалентны (в пределах ×1.5)») |
| H2 / H2b: direction established, magnitude undetermined | "There is a difference, but its magnitude relative to the ×1.5 band is undetermined" («Различие есть, но его величина относительно полосы ×1.5 не определена») |
| H2 / H2b: inconclusive | "The data do not allow the methods to be distinguished" («Данные не позволяют различить методы») |
| H3a: by the table of four outcomes (§2) | a conclusion about the Sharpe difference **before costs** between the best non-optimal support (rank 2) and the optimum, with the distribution of the doses `ĝ_{f,2}`; the conclusion concerns the best non-optimal supports, not an arbitrary error of the same size; "inconclusive" («неопределённо») as uncertainty, not as "accuracy matters" («точность важна»); net paths as separate estimates with CIs |
| H3b significant | "Along the series of the best alternative supports, every x bp of in-sample gap costs y bp out of sample before costs" («Вдоль ряда лучших альтернативных носителей каждые x б.п. зазора в выборке стоят y б.п. вне выборки до издержек») (with CI) |
| H3b not significant | "Along the series of the best alternatives, no relation between the gap and the out-of-sample result (before costs) was found at the given power" («Вдоль ряда лучших альтернатив связь зазора и результата вне выборки (до издержек) при данной мощности не обнаружена») |
| H3c: IUT passes | "The out-of-sample losses of real solvers before costs are explained by their in-sample gap" («Потери реальных решателей вне выборки до издержек объясняются их зазором в выборке»); net losses as a separate estimate |
| H3c: does not pass | "The losses of real solvers before costs do not reduce to their in-sample gap" («Потери реальных решателей до издержек не сводятся к их зазору в выборке»); residuals descriptive |
| H3c descriptive | "On FF49 real solvers produce almost no gap (or the dose is outside `[ḡ_2, ḡ_33]`); the calibration was not tested" («Реальные решатели на FF49 почти не дают зазора (или доза вне `[ḡ_2, ḡ_33]`); калибровка не проверялась») |
| (b) support replacements | descriptive: the shares of reachability of the levels and the differences at the reached levels, without tests |
| GMV versus MV | the contrast of the H3a and H3b outcomes between the arms, as an estimate: "with μ, the value of accuracy is higher (lower, the same)" («с μ ценность точности выше (ниже, такая же)») |
| RU (if in the paper) | exploratory, by the CE difference |

Negative results are reported on a par with positive ones.

## 11. Data management and reproducibility

- Configs `configs/<stream>/<experiment>.yaml`; runner `cif.experiments.run`, shard ingestion
  `cif.experiments.ingest`; registry `runs/registry.jsonl` and `runs/<run_id>/`.
- The numbers of the manuscript are generated by code into `paper/generated/` (`numbers.tex`, tables); manual
  entry is prohibited (hook `check_tex_numbers.py`).
- Vendor data are not redistributed (Yahoo, MOEX, Cbonds licenses). Published: the download scripts,
  `provenance.json` with hashes, and a description of the queries. Code: MIT, DOI via Zenodo.
- Public timestamp of the freeze: Zenodo or OSF (M2).
- AI-use statement: in the Elsevier form for C&OR (`docs/AI_USE.md`, minor 13).
- **Code before the pilot** (N15).
  - Done by 2026-10-08: incumbent trajectories (SCIP handler, outer loop of the heuristics); LS and the common
    refinement; time-based interruption for swap-SA; the `Σz = K` mode in `scip_native` and OA; OA on HiGHS;
    operators (a) (not built if `|supp(w*)|·u ≤ 1`: the face is a single point) and (b); enumeration of the k
    best supports (d) with superset cuts; joint bootstrap of ΔSR and of the variance ratio; RQ3 statistics
    over the rank paths (`F_k`, H3a, H3b, H3c, block calibration on the arm's statistic); `permutationseed`
    and `absgap` for SCIP; an end-to-end budget for exact methods on a common clock (`budget_s`,
    `clock_offset_s`); the delisting terminal return; the scale in `cif.metrics.gap`; Kaplan–Meier; `boot` at
    a date; the lower bound K = 3 in the RQ1 pairs; French's monthly factor file for the FF49 RF; `adjcorr-2`
    for the six US spin-off days.
  - Remaining: the experiment runners E1–E3 driven by YAML configs (including SCIP `t_primal` and `t_cert`
    from the trajectory); descriptive RQ3 summaries (distributions of the doses `ĝ_{f,r}`, share of ties, rank
    of the solver by support, net Sharpe and turnover of the solver paths); a measurement of the (d)
    enumeration at US scale (N ≈ 100, K ≥ 11) in the pilot.

## 12. Deviation log

Entry format: `YYYY-MM-DD — what was changed — why — hypotheses affected — who agreed`. The **[pilot]** values
are also recorded here before the first confirmatory run.

- 2026-10-11 — run machine (§6): server gpu-07 (2 × Intel Xeon Silver 4216 @ 2.10 GHz, 32 physical cores / 64
  threads, 376 GB RAM, Ubuntu 24.04, frequency governor `schedutil`, no job scheduler); environment:
  `environment.lock.yml` (micromamba), `PYTHONNOUSERSITE=1`. The server is shared (vLLM on the GPUs, other
  users); there is no exclusive mode. Therefore: at most 16 concurrent single-thread jobs (half the physical
  cores), jobs are pinned to physical cores, and the load and the governor are written into the manifest of
  every run — decision of the authors (cHARISMa is not used) — affected: the timings of RQ2 and H1c (PI, TTT)
  — agreed: the authors.
- 2026-10-11 — public timestamp (freeze, step 2): instead of OSF/Zenodo, an RFC 3161 timestamp of the
  freetsa.org service on the SHA-256 `d9788a73…fd70ca` of the plan file at commit `17c9c16`; time 2026-10-11
  14:57:09 UTC, serial number `0x091CFE27`; the token, the request and the verification instructions:
  `docs/prereg/` — decision of the authors (OSF optionally later) — hypotheses not affected; the pilot is
  permitted from this moment — agreed: the authors.
- 2026-10-11 — **A1.** RQ2 and H1c (§2, §3, §6): methods are compared only on **non-trivial** instances, where
  the common start (§5) does not reach the main TTT target: `ĝ_start = (f_start − f*)/s* > τ = 10⁻³`. The
  decision is made at the reference stage, before the methods are run on the instance, and is not revisited.
  An instance is non-trivial if a solution better than the start by more than `τ·s*` is found; trivial if a
  dual bound proves `ĝ_start ≤ τ` (the full certificate of §5, or SCIP with a warm start and
  `limits/absgap = τ·s`); otherwise (limit 2 h) it is undetermined, excluded and counted separately. The rule
  applies in the test cells C1–C5 and D1 (D1 descriptive) and in the calibration sets for tuning, re-checking,
  the choice of representatives, the n rule and the TTT instances; the λ rule for C4 does not change. C1–C4
  are filled by scanning seeds in increasing order (test: from 2000; calibration: the plan's seeds, then for
  `factor` from 1024 separately for each N, for `boot` from 1110) until n non-trivial instances are found; n
  by the rule of §3 on the non-trivial calibration instances; at most 400 test seeds per cell and 200
  calibration seeds per N. A cell with fewer than 20 non-trivial test instances (fewer than 8 calibration
  ones) is descriptive and does not enter the pooled estimates of H2/H2b, like C4 under N7; its configurations
  come from the nearest N. C5 enters the pooled estimate if there are at least 10 non-trivial binding points
  in no fewer than three portfolios — why: on 24 calibration instances
  (`20261011-211545-E2-ref_calibration-936867`, all certified) the start is optimal on 12 and within τ on 21
  (87.5 %, 95 % Wilson CI 69–96 %). On such instances the PI of all methods equals `t₀/T`, R ≡ 1 up to clock
  noise, and tuning is decided by noise and by the order of identifiers; the outcome "practically equivalent"
  would have been predetermined by the composition of the instances (consultation
  `docs/reviews/2026-10-11-q1-pilot-design-consult.md`) — affected: H2, H2b, H1c, the n rule, tuning, class
  representatives, TTT instances; the wordings of §10 become conditional on non-triviality — agreed: the
  authors (2026-10-11).
- 2026-10-11 — **A2.** Primary measure of RQ2 (§5): the primal integral after the common start,
  `PI⁺(T) = (1/T)·∫_{t₀}^{T} γ(t) dt = PI(T) − t₀/T`, where `t₀` is the time to build the common start in the
  run. `t₀` still consumes the budget of each method and is reported separately. R, `R_b`, the tuning
  criterion (over 10 s), the n rule and the choice of TTT instances are computed from `PI⁺` — why: on
  `[0, t₀)` γ = 1 for all methods alike, and the common term `t₀/T` bounds the ratio:
  `R ≤ 1 + ĝ_start·(T − t₀)/t₀`; at N = 400, R does not go beyond 1.5 as long as `ĝ_start < 1.5·10⁻³`, and on
  calibration `R_max` is no more than 1.83 even on two non-trivial instances — affected: H2, H2b, tuning —
  agreed: the authors (2026-10-11).
- 2026-10-11 — **A3.** A new pre-registered RQ2 estimate (estimation, not a test, outside the correction
  families): in each cell C1–C5 and D1, the share of trivial instances among those scanned (`ĝ_start ≤ τ`)
  with a 95 % Wilson CI, the distribution of `ĝ_start` in bp CE (`ĝ_start·s*·10⁴`: median, quartiles,
  maximum), and the `t_cert` of the exact method on the trivial ones. A new row in §10: "On X % (CI) of the
  instances of the cell, rounding of the continuous relaxation is already within τ of the certified optimum:
  the solver's in-sample quality does not matter there; H2 and H2b refer to the remaining instances" («На X %
  (ДИ) инстансов ячейки округление непрерывной релаксации уже в пределах τ от сертифицированного оптимума:
  качество решателя в выборке там не важно; H2 и H2b относятся к остальным инстансам»). The H2/H2b rows of §10
  receive the caveat "on instances where the common start does not reach τ" («на инстансах, где общий старт не
  достигает τ»). If no cell enters the pooled estimate under A1: "There are not enough non-trivial instances
  for a pooled estimate; RQ2 is answered by the share of trivial instances" («Нетривиальных инстансов
  недостаточно для сводной оценки; RQ2 отвечает долей тривиальных») — why: see A1; this share is a direct
  answer to the question "when does solver quality matter" in-sample and is fixed before the test seeds —
  affected: the RQ2 wordings (§10) — agreed: the authors (2026-10-11).
- 2026-10-11 — **A4.** PI sensitivity (§5): the variant "γ = 1 until the own first solution" cannot be
  computed in runs with a warm start: SCIP with `addSol` reports only improvements, LS starts from the start,
  the pipeline has the start in its pool, and a row stores only the improvements on the start. Therefore: (1)
  on the same rows, on non-trivial instances, "γ = 1 until the first improvement on the common start" is
  computed (and is called so); (2) the honest variant "until the own first solution" is computed from cold
  runs without the common start, one seed per method and instance; (3) the confined primal integral (Berthold
  & Csizmadia) is dropped: it is only a sensitivity analysis, and its definition has not been extracted and
  checked against the source — why: the implemented `row_pi(with_start=False)` gives PI = 1 for all methods on
  a trivial instance; the name did not correspond to the computation — affected: H2, H2b (sensitivity only) —
  agreed: the authors (2026-10-11).
- 2026-10-11 — **A5.** H1c (§2, §7.1): the instances are the non-trivial test instances of C1–C3 under A1,
  with the common start in the pool, as in §5. Differences in the final gap with `|F_tabu − F_SA| ≤ 10⁻⁸·s*`
  are treated as zero and discarded before ranking (`zero_method = wilcox`, like `zero_tol` for H1a) — why: on
  trivial instances both pipelines sit at the start or at the optimum, and differences smaller than the
  precision of the refinement would otherwise receive ranks in the signed-rank test — affected: H1c — agreed:
  the authors (2026-10-11).
- 2026-10-11 — **B1.** RQ1, work per tabu call (§6): the unit of work is **reads** (`num_reads`); each read is
  one plain tabu search (`num_restarts = 0`, deterministic mode R12, search length: the `dwave-samplers`
  default); the number of reads is chosen by the pilot for ≈ 1 s, as for SA and swap-SA; tenure
  `max(5, ⌊N/4⌋)`. The words "restarts for tabu" in §6 are read as "independent searches" — why: in
  `dwave-samplers` a read returns one state (the best over its restarts), so with 10 fixed reads the pool of a
  call is at most 10 by construction of the implementation; at equal work (the reviewer's diagnostic on seeds
  90 400+, outside the ranges of the plan) the pool is 1–4 versus 5–13, and `E_pipe(20) > τ` on 7 of 16 versus
  1 of 16 instances — affected: the estimates of `E_pipe`, `E_samp` and the §7.3 models for tabu
  (exploratory); H1a and H1c not affected — agreed: the authors (2026-10-11).
- 2026-10-11 — **B2.** RQ1, reporting (§2, §5, §7.3): besides `E_samp(m)` and `n_pipe(m)`, the identity split
  `E_samp(m) = E_prec(m) + E_short(m)` is reported, where `E_prec(m) = E_pipe(m) − E_form(n_pipe(m))` is the
  sampler against the oracle at equal pool size, and `E_short(m) = E_form(n_pipe(m)) − E_form(m) ≥ 0` is the
  cost of a pool smaller than m; the share of cells with `n_pipe(m) < m`, by sampler, N, h and m; the §7.3
  models are also estimated for `asinh(E_prec(m)/τ)`. No tests (exploratory) — why: for tabu and swap-SA one
  call yields only a handful of distinct K-subsets, and `E_samp(m ≥ 20)` without the split mixes the sampler's
  precision with the pool size — affected: RQ1 estimates, not H1a and not H1c — agreed: the authors
  (2026-10-11).
- 2026-10-11 — **B3.** RQ1, configurations (§6, §7.3): there is no tuning at N ≤ 24, so the "tuned
  configuration" is the reference one. SA: penalty multiplier 100, the `dwave` default β range, 1000 sweeps;
  tabu: per B1, multiplier 100; swap-SA: 200 sweeps, hot temperature calibrated to 80 % acceptances, cold
  `0.01·T_hot`; the number of reads for all: by the pilot. The work is chosen on the reference configuration;
  the contrast of the samplers at the reference configurations, and descriptively over all levels of the
  nested grid; configurations chosen after inspecting the grid are exploratory. Additionally, exploratory: a
  swap-SA level `T_cold = 0.2·T_hot` — why: the plan required a "tuned configuration", but there is no tuning
  step in RQ1; the collapse of the swap-SA pool is a property of its schedule (the surrogate minimum was found
  on all 16 diagnostic instances), not a defect — affected: the §7.3 models (exploratory) — agreed: the
  authors (2026-10-11).
- 2026-10-11 — **[pilot] `m₀`.** The H1a floor rule (§2 RQ1): `m₀ = 1`. `E_form(50) > τ` on 3 of 80
  calibration instances (3.75 %, 95 % Wilson CI 1.3–10.5 %), below the 20 % threshold; run
  `20261011-205903-E1-pilot_floor-9da201` — by the rule of the plan — H1a (the §10 row "H1a at `m₀ = 1`") —
  agreed: the authors (2026-10-11).
- 2026-10-11 — **[pilot] C4.** The λ rule for C4 (§3, N7): no λ in {5, 10, 20} gives a median `s_cont` ≥ 20 on
  the 10 calibration `boot` instances (seeds 1100–1109; medians 6, 10 and 13), so C4 is descriptive and does
  not enter the pooled estimate; the run of the rule: report `configs/E2/pilot/c4_lambda.json`
  (`e2_pilot c4-lambda`, code `2cff55c`) — by the rule of the plan — H2, H2b (composition of the pooled
  estimate) — agreed: the authors (2026-10-11).
- 2026-10-11 — **Disclosure (§9).** The reviewer's diagnostics in the consultation
  `docs/reviews/2026-10-11-q1-pilot-design-consult.md` on seeds outside the ranges of the plan: RQ1 pairs
  90 400–90 403 (N = 16) and 90 420–90 423 (N = 24), sampler seeds 90 900+: pool size and the split of the
  residual of one call of SA, tabu and swap-SA; `factor` N = 100: the gap of the common start to the SCIP
  optimum at λ = 5 and K = ⌊s_cont/2⌋ or ⌊s_cont/4⌋ (seeds 90 500–90 531) and at λ = 20 and K = ⌊s_cont/2⌋
  (seeds 90 500–90 515). The methods were not compared with each other, returns were not computed — hypotheses
  not affected — agreed: the authors (2026-10-11).
- 2026-10-12 — **[pilot] E3** (FF49, pilot period; runs `20261011-214722-E3-ff49_pilot-4b7586` and
  `20261011-232931-E3-pilot-acc916`): `λ_f = 20` (the smallest of {5, 10, 20} with binding on at least 70 % of
  the pilot folds); σ* = 0.1202, `Δ_SR = 0.0025/σ* = 0.0208`; σ²_* = 0.00613, `δ = (0.005/λ_f)/σ²_* = 0.0408`;
  power pilot: ρ(rank-2 path, optimum) = 0.991, the half-width of the 90 % CI, rescaled to the length of the
  confirmation, is 0.0318 > `Δ_SR` — the H3a outcome "inconclusive" is expected (§7.4: the design does not
  change). US uses the same `λ_f` and `Δ_SR`. The descriptive operators (b) and (a) on both arms of FF49 (L
  per arm from the pilot folds) — the values are set by the rules of the plan and were not chosen on the basis
  of outcomes — H3a, H3b, H3c — entered by the coordinating AI assistant according to the rules of the plan.
- 2026-10-12 — **Clarifications of A1** (implementation `cif.experiments.e2_eligibility`): (1) the scale in
  the rule is the `s` of the common start (`s*` is unknown before the certificate, as in §5); certified
  instances that the exact `s*` would move to the other side of τ are listed, and the decision is not
  revisited; (2) the SCIP τ-bound is implemented with the limits `limits/primal` and `limits/dual` relative to
  the start, with a margin of 10⁻³ (a plain `absgap` does not resolve the case of an improvement smaller than
  `τ·s`); by default, the full certificate of §5: on calibration the τ-bound is not cheaper and does not give
  `f*`; (3) "configurations from the nearest N" refers to a calibration size of fewer than 8 non-trivial
  instances; a test cell with fewer than 20 non-trivial instances is descriptive with its own settings; (4)
  C5: at least 10 non-trivial binding points in total, from at least three portfolios; (5) the test seeds of
  each cell are scanned from 2000: instances of different N and families with the same seed are unrelated; (6)
  the A3 share of trivial instances is computed over the seeds up to the n-th non-trivial one, with the
  undetermined ones in the denominator — why: the wording of A1 admitted these readings — affected: H2, H2b,
  H1c, the A3 estimate — entered by the coordinating AI assistant (clarifications, not changes).
- 2026-10-12 — **D1 (A1).** The screening of the descriptive cell D1 (`dense`) without scanning seeds beyond
  the planned ones: seeds 2000–2019 at N = 100 and N = 200 (20 + 20 instances), SCIP limit at the reference
  stage 600 s instead of 2 h; undetermined instances are counted separately (the shares of trivial,
  non-trivial and undetermined instances in the A3 estimate for D1); the methods are run on the non-trivial
  ones among them, as under A1 — why: on `dense` SCIP barely progresses (N = 100, K = 25: 1–4 nodes in 30 s,
  none of the three calibration instances is solved), and full screening (2 h per instance, up to 400 seeds
  per N) would cost hundreds of CPU hours for the sake of a descriptive stress cell — affected: only the
  descriptive D1 — agreed: the authors (2026-10-12).
- 2026-10-12 — **[pilot] E1: work per sampler call** (§6, §12 B1, B3; runs
  `20261011-205903-E1-pilot_floor-9da201` and `20261012-113427-E1-pilot_timing-e3f5db`, commits `2cff55c`,
  `163aa3c`; report `results/E1/pilot/pilot_report.json`): median call time ≈ 1 s on the calibration pairs.
  N = 16: SA, 2017 reads × 1000 sweeps (median 0.914 s); tabu, 381 reads, `num_restarts = 0`, tenure 5
  (1.10 s); swap-SA, 2001 reads × 200 sweeps (1.07 s). N = 24: SA, 1260 reads (0.979 s); tabu, 381 reads,
  tenure 6 (1.03 s); swap-SA, 953 reads (0.987 s). Machine gpu-07 (Xeon Silver 4216, governor `schedutil`,
  load average 1.3–16.8 during the run: the call time depends on the load). `m₀ = 1`, as in the entry of
  2026-10-11 — the values are set by the rule of the plan, not by outcomes — RQ1 (call budget), H1a — entered
  by the coordinating AI assistant according to the rules of the plan.
- 2026-10-12 — **[pilot] E2** (reports
  `configs/E2/pilot/{eligibility_calibration,screen,tuned,n_rule,ttt_instances}.json`; runs
  `20261011-211545-E2-ref_calibration-936867`, `20261012-104016-E2-elig_calibration-92cca8`,
  `20261012-115750-E2-elig_calibration-92cca8`, `20261012-133206-E2-tune_screen-852735`,
  `20261012-144451-E2-tune_recheck-625658`, `20261012-144958-E2-calib_boot-7b5711`): (1) A1 screening on
  calibration: non-trivial 8 of 51 (N = 100, trivial 84 %, Wilson CI 72–92 %), 8 of 39 (N = 200, 79 %,
  64–89 %), 8 of 35 (N = 400, 77 %, 61–88 %), 10 of 17 (`boot`, 41 %, 22–64 %), none undetermined; (2) class
  representatives (criterion PI⁺ over 10 s, re-check at 60 s): exact: SCIP perspective `D = λ_min·I` without
  symmetry detection at N = 100 and 200, OA HiGHS at N = 400; QUBO: swap-SA (`swap_sa-22`, `-25`, `-28`); LS:
  `ls-24`, `ls-18`, `ls-09`; for H1c, SA: `sa-00`, chosen by number, since all 30 SA configurations are within
  the tie band (below); tabu: `tabu-13`, `-08`, `-21`; the full list is in `tuned.json`; (3) n = 40 in C1–C4
  (the cap of the rule); (4) the instances of the TTT curves: N = 200, seeds 1014, 1043, 1049 — the values are
  set by the rules of the plan (§3, §6, A1, A2), not by outcomes — RQ2, H1c — entered by the coordinating AI
  assistant according to the rules of the plan.
- 2026-10-12 — **Disclosure (§9), E2 pilot.** On the non-trivial calibration instances of tuning (24
  instances, 10 s, 3 seeds), SA did not improve the common start in any of 2160 runs: the subsets it refined
  are worse than the rounding of the continuous relaxation, and the criterion of all 30 configurations equals
  the gap of the start. The start was improved by tabu in 480 of 2160 runs, by swap-SA in 1007, by LS in all
  2160, and by SCIP and OA in some. These are calibration data of the pilot, not a result; H1c and RQ2 are
  confirmed only on test instances — hypotheses not affected — entered by the coordinating AI assistant.
- 2026-10-12 — **The mechanism behind the SA disclosure and the interpretation of H1c (§9, §10; G1 audit,
  finding H1c-1).** Single-flip SA (`dwave-samplers`) on the penalty QUBO with inclusion variables does not
  move between K-subsets without passing through states with `|S| = K ± 1`; with a penalty
  multiplier ≥ 1·`selection_penalty_scale` (the lowest level of the grid of App. B) this barrier freezes the
  chain before the temperature begins to discriminate the objective. Audit probes on the calibration instance
  factor/100/1024 (K = 10, surrogate minimum −0.0454): with multiplier 1 the best surrogate found is
  −0.029…−0.032 (likewise with 20 000 sweeps and β up to 10⁵), with 0.1 it is −0.0445, with 0.01 it is the
  minimum. Tabu and swap-SA do not have this barrier (they improved the start in 480 and 1007 runs out of
  2160). Consequence: in the frozen tuning space the confirmatory contrast of H1c compares tabu with SA locked
  in by the penalty barrier; if the test instances repeat the calibration, non-zero differences will occur
  only where tabu improved the start. The design does not change (the penalty grid is frozen, §6, App. B); the
  interpretation changes: the outcome "H1c confirmed" in §10 is read as "tabu improves the start where SA on
  the plan's grid is locked in by the penalty barrier" («tabu улучшает старт там, где SA сетки плана заперт
  штрафным барьером»), not as a superiority of tabu over SA in general. An exploratory SA arm with multiplier
  0.1 on the same instances: outside the families, by a separate decision — affected: H1c (interpretation);
  the words "hypotheses not affected" in the disclosure of the E2 pilot are qualified by this entry — entered
  by the coordinating AI assistant following the G1 audit (`docs/reviews/2026-10-12-audit-g1.md`).
- 2026-10-12 — **Common start for the real solvers of operator (c) and in H3c (G1 audit, finding E3-1).**
  Reading: the solvers of (c) (SCIP with a 10 s limit; tabu, SA and LS with an end-to-end budget of 1 s)
  receive the common start of §5: SCIP as a warm start with `clock_offset_s`, the heuristics in the pool
  (`configs/E3/ff49.yaml`, `solvers.common_start: true`). Why: in this way the gap of each solver is bounded
  above by the gap of rounding the continuous relaxation, as in RQ2, and the solvers are comparable from one
  start; without the start, the dose of the heuristics would depend on whether they find a feasible solution
  within 1 s, and this is not the subject of H3c. Consequence (taking into account the entry on the SA
  mechanism above): the SA path in H3c is the rounding path, and its dose is the dose of the start; this is
  reported with H3c — affected: H3c (reading of (c)); the values were not chosen on the basis of outcomes —
  entered by the coordinating AI assistant before the first confirmatory FF49 run.
- 2026-10-12 — **λ of the descriptive C4 (G1 audit, E2-2).** Rule N7 gave no admissible λ (entry "[pilot]
  C4"), so the descriptive cell C4 (screening and benchmark) runs at the largest candidate λ = 20 (`lam_used`
  in `configs/E2/pilot/c4_lambda.json`); the plan does not say at which λ — H2, H2b not affected (C4 is
  outside the pooled estimate) — entered by the coordinating AI assistant.
- 2026-10-12 — **Tabu reads in E2 and the choice of `tabu-13` (G1 audit, E2-3).** In E2 (RQ2 and the
  confirmatory H1c) the tabu batch in every configuration is `num_reads_b = 10` reads, each with up to
  `num_restarts_b` restarts (a tuning parameter, App. B); 10 is an implementation constant (`TabuBatches`)
  outside the tuning space; the plan names only restarts in the batch (§6). In RQ1, entry B1 reads "restarts
  for tabu" as independent searches, with reads as the unit of work; the two readings of the same words of the
  plan concern different questions and are disclosed side by side in Methods. The exploratory configuration
  behind H1c had 200 reads: the confirmatory H1c replicates the direction of the finding, not the
  configuration. The tabu configuration for H1c at N = 100 (`tabu-13`) was chosen by number from an exact tie
  of the criterion — H1c (disclosure) — entered by the coordinating AI assistant.
- 2026-10-12 — **Disclosure (§9), the FF49 regime in the pilot (G1 audit, observation O-1).** With `λ_f = 20`,
  on all 112 pilot folds `K_f = 6`; `s_cont` from 6 to 12 (median 8); on 20 folds (18 %) `s_cont = K_f` and
  cardinality does not bind; the support of the optimum is 6 securities on all folds; the dose of rank 2 has a
  median of 3.5 bp (MV, quartiles 1.3–9.3) and 4.5 bp (GMV); there are no ties. This is the `K·u = 1.2` regime
  ("the weights are almost fixed", §3), which the plan requires to be reported: if the confirmatory period
  resembles the pilot, RQ3 on FF49 is a conclusion about replacements of industries at almost fixed weights —
  hypotheses not affected (the design does not change) — entered by the coordinating AI assistant.
- 2026-10-12 — **US sensitivity without irregular adjustment factors (G1 audit, D-3).** The reading of
  "exclusion of securities with uncorrected days" (§3) is per fold: a security is excluded from a fold if an
  uncorrected day lies in its training window (755 returns) or test window (21 returns); previously a security
  was excluded from all folds on the basis of events up to 2025, i.e. by selection on a future event. This is
  a data check, not a trading rule: the error days are known only ex post, and the purpose of the sensitivity
  analysis is to remove them from the returns being evaluated — affected: the H3a sensitivity analysis on US,
  not the confirmatory tests — entered by the coordinating AI assistant following the G1 audit, before the run
  `us_sens_irregular`.
- 2026-10-12 — **Readings of the confirmatory H2/H2b estimate (G1 audit, finding RQ2-1).** The code
  `cif.stats.rq2` and `cif.experiments.e2_analysis h2` was committed (merge `10c08a1`) before the first
  `bench_*` stage on the test seeds; there were no benchmark rows at that time. Where the plan is silent: (1)
  the reference of an instance is the best known value over the benchmark rows and the screening certificates;
  a certificate stands as long as no method is below it by more than 10⁻⁶·s; otherwise the instance is flagged
  and counted; the `cold` and `h1c` rows do not enter the reference; (2) the unit is the instance: the median
  PI⁺ over 60 s across seeds for the class representative; R and R_b are ratios of medians; the logarithm is
  natural; (3) C5: the cluster is a port, the value of a port is the mean over its screened λ points, a port
  without points is not imputed; (4) the composition of the pooled estimate: the cells that the screening
  report found sufficient (A1, N7); the others are descriptive; (5) 95 % CI: percentile stratified bootstrap,
  B = 9999, seed 60000, a separate stream per cell, the same resamples for H2, H2b and the cells; (6) the
  simultaneous 99 % CIs of the cells: Bonferroni over the cells of the pooled estimate (99.75 % each with
  four); the descriptive ones at the same level outside the family; (7) the outcome: by the 95 % CI of the
  pooled mean against the closed band [1/1.5, 1.5]; (8) rows with a budget overrun enter as measured;
  sensitivity without them; (9) PI⁺ = 0 and violations of the grid structure stop the analysis; there is no
  floor; (10) A3 is read from the screening report; (11) the A4 sensitivities: full PI, until the first
  improvement on the start, within the budget, from cold runs. The secondary TTT, `t_primal`/`t_cert` and
  performance profiles are not implemented yet; their open choices are fixed before reading the benchmark rows
  — the values were not chosen on the basis of outcomes — affected: H2, H2b, the A3 estimate — entered by the
  coordinating AI assistant.
- 2026-10-12 — **Readings of the secondary RQ2 analyses (TTT, `t_primal`/`t_cert`, performance profiles).**
  The code `cif.experiments.e2_secondary` (`e2_analysis secondary`, merge `f131a9c`) was committed before the
  first `bench_*` stage; there were no benchmark rows. Choices: (1) the analyses are secondary, not
  confirmatory; the outcomes are coded with the H2 band without the phrases of §10; (2) the inputs and the
  reference of an instance are the same as for H2; (3) TTT is the end-to-end time (including `t₀`) until the
  first `ĝ ≤ τ`, τ = 10⁻³, sensitivity 10⁻⁴; an event exactly at the budget counts; runs that do not reach the
  target are censored at the budget; (4) the value of a method on an instance is the Kaplan–Meier median over
  seeds; an infinite median takes the value of the budget, and the instance is flagged as censored and stays;
  (5) a ratio with one censored median is taken with the budget and flagged as a bound (it is closer to 1 than
  the true one); with two censored medians the ratio is undefined, and the instance leaves the estimate for
  that pair and is reported, not turned into 1; (6) the pooled estimate as for H2 (clusters, equal cell
  weights, the same bootstrap, Bonferroni, five bands); a cell where fewer than two clusters in the pair have
  a defined ratio leaves the pool for that pair, with a flag; (7) an instance where the start is already at
  the target (admissible under clarification A1 (1)) leaves TTT if the screening listed it in
  `reference_check`; otherwise the analysis stops; (8) sensitivities: τ = 10⁻⁴ and censoring budgets of 30 and
  10 s on the same trajectories, without excluding censored runs; (9) `t_primal` and `t_cert` from the rows of
  the exact representative, a certificate counts only within the budget, descriptive; (10) performance
  profiles per cell, three representatives, costs PI⁺ and TTT (an infinite cost is a failure), grid 1…1024 and
  ρ(∞), unsolved instances remain in the denominator, in C5 the unit is a point; (11) rows with a budget
  overrun as measured; (12) stops as for H2 and per item 7. The TTT curves of the `ttt` stage (Aiex) are not
  implemented yet; their choices are made before reading the rows of that stage — the values were not chosen
  on the basis of outcomes — secondary RQ2 analyses — entered by the coordinating AI assistant.
- 2026-10-13 — **Provenance of the report `c4_lambda.json` (G1 audit, L-4).** The report was recomputed with
  the same command `e2_pilot c4-lambda` from a clean tree on code `e8b20bd`, which writes the code SHA and the
  state of the tree (merge `74d3bff`); all values are the same, only provenance fields were added. The
  recomputation was merged after all E2 stages had been ingested: they were computed on the previous bytes of
  the file, and their inputs record the previous SHA-256 (`6251cb59…`); the new one is `5f452fda…`; the
  previous bytes are in the git history before `74d3bff` — the values did not change, hypotheses not affected
  — entered by the coordinating AI assistant.
- 2026-10-17 — **Checkpoints G2/G3 (decision of the authors).** G2 passed with the conditions C-1…C-4 of the
  audit of the confirmatory stages (`docs/reviews/2026-10-13-audit-confirmatory.md`), G3 passed; M11, the TTT
  curves of the `ttt` stage and the delay until the first own solution are being carried out now, for the
  journal version (`docs/gates/G2-G3.md`) — entered by the coordinating AI assistant per the decision of the
  authors.
- 2026-10-17 — **The H2b band and cell C5 (G2 audit, C-1).** C5 has three portfolio clusters (port2–4), and
  the bootstrap of the cell gives only the range of three means. Post-hoc checks of the audit: without C5,
  with the same estimator `cif.stats.rq2` (seed 60000): 1.85 [1.26; 2.76]; with the unbiased variance of C5
  and a Welch interval: 1.31–5.24; the `first_improvement` sensitivity: 2.29 [1.42; 3.82]; in all cases
  "direction established, magnitude undetermined"; H2 is robust (without C5: 0.19 [0.13; 0.28]). The estimator
  is frozen and does not change; the H2b outcome "QUBO worse" is reported together with this caveat as post
  hoc; claims about C5 are worded as "all three portfolios on one side" («все три портфеля по одну сторону»),
  without the 99 % level. A warning about cells of the pooled estimate with < 5 clusters is added to the
  `e2_analysis h2` report — affected: H2b (interpretation) — entered by the coordinating AI assistant
  following the G2 audit.
- 2026-10-17 — **Repeated screening of C5 and a lost certificate (G2 audit, C-2).** Round 2 of the test
  screening re-screened all 125 points of C5 (not provided for by rule A1; the classes coincided: 27
  non-trivial). The merge of the screening rows by `cell_key` with "last wins" lost the round-1 certificate of
  `orlib/4/23` (`f*` is the same), so the analysis treated the reference of this point as best known: 9, not
  10, points of C5 without a certificate. Fix: a certified row of any round is a certificate; `h2` and
  `secondary` are recomputed; the values of R do not change, since the reference is the same — affected: the
  reference type of one C5 point and the count of uncertified points — entered by the coordinating AI
  assistant following the G2 audit.
- 2026-10-17 — **Outstanding RQ2 outputs (G2 audit, C-3).** (a) The validation of the exact stack against BCW
  (M11) is carried out for the journal version; its choices are recorded in a separate entry before the run.
  (b) The delay until the first own solution (§5) and (c) the TTT curves of the `ttt` stage are carried out
  according to the choices below, recorded before reading the `ttt` rows and before computing the delay —
  secondary RQ2 analyses — entered by the coordinating AI assistant following the G2 audit.
- 2026-10-17 — **The `first_own_s` field for LS (G2 audit, C-4).** For LS the field is set at the first
  refinement of a partial subset of the greedy construction (0.001 s), not at the first held portfolio
  (0.6–3.7 s in cold runs). No reported number depends on the field. The fix in the code (the field is the
  moment of the first held portfolio) applies to future runs; in the rows already recorded, the delay is
  computed from the trajectory (below) — secondary RQ2 analyses — entered by the coordinating AI assistant
  following the G2 audit.
- 2026-10-17 — **Choices for the TTT curves of the `ttt` stage (before reading its rows).** (1) Rows: the
  registered run `20261013-121926-E2-ttt-92bd5f`: three calibration instances at N = 200 (seeds 1014, 1043,
  1049, §12 "[pilot] E2"), three class representatives, 100 seeds each, common start, budget 60 s. (2) Time to
  target: end-to-end (including `t₀`) until the first `ĝ ≤ τ` along the trajectory, τ = 10⁻³; sensitivity
  τ = 10⁻⁴; the reference is the certified optimum of the instance from the calibration screening. (3) A run
  that does not reach the target is censored at the budget and remains in the denominator: the curve is the
  empirical distribution function `P(TTT ≤ t)` over all 100 runs, at the points `(t_(i), (i − ½)/100)` (Aiex,
  Resende, Ribeiro 2007), and it does not reach 1 if there are censored runs. (4) Reported per method and
  instance: the share of runs that reached the target, the median and quartiles of TTT (Kaplan–Meier), and an
  estimate of `P(TTT_A < TTT_B)` over all pairs of runs of two methods (a tie counts ½, a censored run loses
  to an uncensored one, two censored runs tie). (5) If the start is already at the target, all TTTs equal
  `t₀`, and the instance is reported as degenerate. (6) The analysis is descriptive, without tests and without
  pooling instances — secondary RQ2 analyses — entered by the coordinating AI assistant.
- 2026-10-17 — **Choices for the delay until the first own solution (before computation).** (1) Rows: the cold
  run `20261013-121922-E2-cold-4a6d5e` (without the common start; in the warm runs the common start serves as
  the first solution for all methods). (2) The delay is the end-to-end time of the first point of the method's
  own trajectory: for SCIP, the first solution of the event handler; for OA, the first iteration of the master
  problem with refinement; for the QUBO pipeline, the first refinement of the first batch; for LS, the first
  held portfolio (not the `first_own_s` field, C-4). (3) The value of an instance is the median over seeds;
  per cell, the median, quartiles and maximum; a method without its own solution within the budget is censored
  at the budget and reported as a share. (4) Descriptive, without tests — secondary RQ2 analyses — entered by
  the coordinating AI assistant.
- 2026-10-17 — **Choices for the M11 validation of the exact stack (before the run).** The plan (§2, RQ2)
  refers to "Table 3 of BCW with a return constraint"; in BCW (arXiv:1811.00138v5, §5.1) these are two tables,
  and both are replicated. (1) The BCW problem (34): `min ½xᵀΣx + (1/2γ)‖x‖² − κμᵀx`, `eᵀx = 1`, `x ≥ 0`,
  `‖x‖₀ ≤ k`, γ = 100/√n (the ridge is accounted for as Σ + I/γ), without other bounds. T3: κ = 1, no linear
  constraints, limit 300 s. T4: κ = 0, `μᵀx ≥ r̄`, `r̄ = r_min + 0.3(r_max − r_min)`, where
  `r_min = μᵀ argmin ½xᵀ(I/γ + Σ)x`, `r_max = μᵀ argmax (μᵀx − xᵀx/2γ)` on the simplex, limit 3600 s.
  Instances: OR-Library port1–5 (n = 31, 85, 89, 98, 225), k ∈ {5, 10, 20}: 15 cells per table. (2) Our stack:
  the exact-class representatives of RQ2 from `tuned.json`: SCIP 10 perspective with `D = λ_min·I` (T3 and T4;
  for T4, one linear constraint `μᵀw ≥ r̄` is added to the native model) and OA with HiGHS (T3 only: the OA
  implementation does not support linear constraints; T4 is not done for OA, which is disclosed). No warm
  start; one thread; for SCIP, 3 permutation seeds, the value of a cell is the median. (3) Stopping: at a
  relative gap of 10⁻⁴ (BCW used the default CPLEX parameters, i.e. the same gap); time: the wall-clock time
  of the call (build + solve). (4) Machine: the run server gpu-07 (Xeon Silver 4216), pinned to a core, at
  most 16 jobs; BCW used a MacBook Pro i9 2.9 GHz, CPLEX 12.8 and Mosek 9; there is no normalization for
  hardware, and this is disclosed. (5) The ratio of a cell is our median time / the best published time of the
  cell (the minimum over the methods of the BCW table); a time beyond the limit is set equal to the limit and
  flagged as a bound; a cell where both sides exceeded the limit is excluded from the summary and reported.
  Summary: the median of the ratios over the cells of each table and the number of cells solved within the
  limit by each side. (6) The rule of the plan: a median ratio above 10 means that the RQ2 conclusions concern
  only open-source exact methods, with a caveat about the baseline; a ratio of at most 10 means that it is
  reported that the open-source exact stack on these problems is within an order of magnitude of the published
  one. (7) The WK check (Table 1, Frangioni–Gentile instances) is not done: downloading these instances is not
  permitted (PLAN, "Permissions") — RQ2 (baseline) — entered by the coordinating AI assistant.
- 2026-10-18 — **Readings of the M11 analysis (before the run).** A clarification of the entry of 2026-10-17.
  (1) The verdict of rule (6) is read from the SCIP time: at the OR-Library sizes (n = 31–225) the exact-class
  representative of RQ2 is SCIP (`tuned.json`, sizes 100 and 200; OA is the representative only at N = 400),
  so the rule judges the baseline that stood in H2 at these sizes. OA (T3 only) and the better of the two
  methods ("stack", the analogue of the minimum over the methods of BCW) are reported alongside and do not
  enter the verdict. This is a conservative reading; before the choice, the agent's exploratory measurements
  on a laptop were visible (18 runs outside the registry, OA faster than SCIP on T3). The value of a method in
  a cell is the median over seeds; a run not certified within the limit is counted as equal to the limit, and
  the median is a bound if at least half of the runs are such. (2) The verdicts for T3 and T4 are separate;
  the overall verdict is "above" if at least one table is above. (3) Stopping: both default CPLEX criteria
  with which BCW worked: a relative gap of 10⁻⁴ and an absolute gap of 10⁻⁶ in the units of problem (34); the
  solver stops at whichever is met first. In T3, with |f*| ≈ 10⁻³, the absolute criterion stops the solver
  (relative gap up to ~10⁻³); this is visible in the rows (`rel_gap`, `abs_gap`). The relative gap of SCIP,
  `|p − d|/min(|p|, |d|)`, is no smaller than the gap of CPLEX, so our stopping is not looser. (4) The seed
  role is `calibration` (SCIP: 10000–10002, OA: 10000): the instances are fixed files, no hypotheses are
  tested, and the test streams are not consumed — RQ2 (baseline) — entered by the coordinating AI assistant.
- 2026-10-18 — **The Russian market is outside the journal paper (decision of the authors).** RU is
  exploratory in the plan (§2, RQ3, "Markets"); the exploratory analysis of RU was not performed and moves to
  the thesis. The confirmatory conclusions (FF49, US) are not affected — RQ3 (scope of the manuscript) —
  entered by the coordinating AI assistant per the decision of the authors.
- 2026-10-19 — **Post-hoc descriptive analyses following manuscript review r1 (choices (2) and (3) made before
  computation).** Review `docs/reviews/2026-10-19-q1-manuscript-r1.md` (M1–M3). Three descriptive analyses are
  added on already registered rows; these are not confirmatory estimates, and the outcomes of H2 and H2b do
  not change. (1) **Distribution across instances.** Per cell: the medians of R and R_b across instances, the
  shares of instances with R < 1 and with R_b < 1, the maxima; the number of instances on which the median TTT
  of a method is censored at 60 s. Sources: `h2_20261017/instances.csv` and
  `secondary_20261017/ttt_censoring.csv`; these tables are already in the registry, and the reviewer has seen
  their values. (2) **Penalty-based QUBO samplers in RQ2.** The same H2/H2b estimator (`e2_analysis h2`: PI⁺
  over 60 s, median over seeds, the same references, bootstrap, levels and band), but the QUBO class is
  represented by the tuned configuration of the role `sa` or `tabu` from the same benchmark runs (C1–C5; D1
  has no such roles). Outputs: `h2_sa_20261019`, `h2_tabu_20261019`; the outcomes are read descriptively. (3)
  **Quality of the first own portfolio.** Cold runs (`cold`, one seed per instance and method). ĝ at the first
  finite point of the own trajectory of each representative is computed against the reference of `h2_20261017`
  (the same `f_ref`, `s_ref`) and compared with the common start of the same instance (ĝ_start and t0 from the
  same source). Per cell and method: the median ĝ_first/τ; the share of instances where the first portfolio is
  no worse than the common start (ĝ_first ≤ ĝ_start + 10⁻⁹); the share where it is obtained no later than t0;
  the median time difference. Output: `first_quality_20261019` — RQ2 (description, post hoc) — entered by the
  coordinating AI assistant.
- 2026-10-19 — **Sensitivity of H2 to the exact baseline (review r1, M4; before the runs, decision of the
  authors).** Two new runs on the same non-trivial test instances of C1–C5, with the same seeds, 60 s budget,
  common start and solver settings as in the benchmark. (a) `bench_exact_scip_aggr`: SCIP with the
  configuration of the representative (perspective, diagonal `λ_min`, without symmetry detection) and
  aggressive primal heuristics (`setHeuristics(AGGRESSIVE)`, one fixed configuration, no tuning), in all cells
  C1–C5. (b) `bench_exact_oa`: OA (`oa-highs`, the configuration of the representative at N = 400) in cells
  C1, C2, C4, C5, where SCIP was the representative; in C3 the benchmark rows are used. The estimator is the
  same (`e2_analysis h2`); the exact class is represented by configuration (a) or (b) in all cells (option
  `--exact-config`); the references are the best known over all rows including the new ones, so the original
  estimate on the same inputs is also recomputed alongside. The reading is descriptive, post hoc: if the
  interval for R under (a) and (b) stays below 1, the H2 outcome "QUBO is better than open-source exact
  solvers" («QUBO лучше открытых точных решателей») does not depend on these choices of baseline; if not, H2
  is worded conditionally, stating which baseline removes it. The confirmatory H2 estimate does not change.
  Outputs: `h2_exact_scip_aggr_<date>`, `h2_exact_oa_<date>` — RQ2 (sensitivity, post hoc) — entered by the
  coordinating AI assistant per the decision of the authors (2026-10-19).
- 2026-11-14 — **Share of trivial instances at other targets τ (review r1, M5; exploratory, before
  computation).** On the same screening data, without new runs: the sample is the instances of the A3 estimate
  of each cell (up to the n-th non-trivial one at τ = 10⁻³, binding; the field `in_protocol` of the reports
  `configs/E2/pilot/eligibility_test.json` and `eligibility_dense.json`); it is not re-scanned. Each instance
  is reclassified at τ′ ∈ {10⁻⁴, 10⁻³, 10⁻²} from the gaps recorded by the screening: trivial if the upper
  bound `gap_hi` ≤ τ′; non-trivial if the lower bound `gap_lo` > τ′; otherwise undetermined (the screening
  stopped at the level τ = 10⁻³, so its certificate does not settle a smaller target, and the solution found
  does not settle a larger one). Reported: the shares of trivial instances with a 95 % Wilson interval and the
  numbers of undetermined ones (the share of trivial instances is a lower bound, the share of non-trivial ones
  an upper bound). At τ′ = 10⁻³ the count must coincide with A3 (a check of the code). Descriptive, without
  tests; the confirmatory A3 estimate and all RQ2 outcomes do not change. Why: per the reviewer, the share of
  trivial instances (73–80 % in C1–C3) depends on τ, and this needs to be shown. Output: `a3_tau_<date>` — A3
  (description) — agreed: the authors (2026-11-14, "continue with the minor comments").
- 2026-11-14 — **H2 against the strongest open-source exact variant on each instance (review r2, minor 1; post
  hoc, before computation).** Without new runs, on the rows of the benchmark runs and of the two sensitivity
  runs of 2026-10-19. On each non-trivial test instance of C1–C5 the exact class is represented by the
  configuration whose PI⁺ on that instance is smallest. The choice is made from all registered open-source
  exact configurations of the cell:
  - the representative from the benchmark: SCIP in C1, C2, C4, C5 and OA in C3;
  - SCIP with aggressive heuristics (`bench_exact_scip_aggr`): in all cells;
  - OA (`bench_exact_oa`): in C1, C2, C4, C5; in C3, OA is the benchmark rows.
  The summary of a configuration on an instance is the same as for the representative in H2: the median PI⁺
  over the solver seeds. The choice is made ex post per instance ("virtual best"), i.e. deliberately in favor
  of the exact class. The references are the best known over all rows. The H2 estimator is the same; H2b is
  not affected. The reading is descriptive: if the interval for R stays below 1, the conclusion "QUBO is
  faster than open-source exact methods" («QUBO быстрее открытых точных методов») holds also against the best
  of the three variants on each instance; if not, H2 is worded conditionally. Output: `h2_exact_best_<date>` —
  RQ2 (sensitivity, post hoc) — agreed: the authors (2026-11-14).
- 2026-11-14 — **Data coverage of S&P 500 members by year (review r2, R2-M2(e); descriptive, before
  computation).** Source: the registered US assembly `runs/20261012-225410-E3-assemble-us-25f399`
  (`folds.parquet`, field `x_coverage`: the share of index members at the formation date that have usable
  series). Reported:
  - the share on the first and on the last fold;
  - the median by year of the formation date;
  - the number of folds with coverage ≥ 90 % and the year from which coverage does not fall below 90 %.
  No tests. Relation to the sensitivity analysis "coverage ≥ 90 %": it coincides with the late period, and
  this is noted in the text. Nothing in the estimates changes — US (description) — agreed: the authors
  (2026-11-14).
- 2026-11-14 — **Planned outputs that are missing, and the check N11 (check "plan → paper" after review r2,
  R2-M3(d); recorded after the analyses).** A check of all planned outputs against the manuscript and the archive
  (`docs/prereg/planned_outputs.md`) found three commitments without an entry in the log:
  (1) Berthold's primal gap (§5, secondary) was not computed: the manuscript reports the primal integral (the
  integral of the same gap over time) and the time to target;
  (2) the validation of the model and the baseline on MINLPLib `portfol_classical*` (§3) was not done: the
  validation of the exact stack is M11 on OR-Library against Tables 3–4 of BCW (entry of 2026-10-17); the
  Frangioni–Gentile instances were not used (same entry, item 7);
  (3) the check of `Σz = K` against the original text of Chang et al. (2000) (§3, N11) was not done: the protocol
  is `Σz = K`, as fixed; the manuscript does not attribute the equality to Chang et al. and cites them only for
  the bounds on the weights.
  No estimate changes — description and disclosure — entered by the coordinating AI assistant after the analyses
  (decisions on r2: the authors, 2026-11-14).

- 2026-11-22 — **Precision of the pooled estimates of RQ2 and sensitivity to the band (review of the manuscript by the
  scientific supervisor, a co-author, M2 and M3; descriptive, before the computation).** Source: the registered
  analysis `results/E2/analysis/h2_20261017` (`h2.json`, `instances.csv`) and `configs/E2/pilot/n_rule.json`.
  Reported:
  (1) multiplicity: H2 and H2b are two separate pooled estimates (§7.1, estimation), and the plan sets no correction
  for multiplicity between them; additionally the outcomes under 97.5 % intervals of each pooled estimate (Bonferroni
  over the two estimates);
  (2) precision: the half-width of the intervals of the pooled estimates (95 %) and of the cells (simultaneous 99 %)
  in the logarithmic scale and as a factor; the required n per cell by the formula of the sample-size rule without
  the cap of 40 (SD from `n_rule.json`); the observed SD of log R and log R_b over the instances of a cell and the
  smallest detectable ratio at n = 40 (two-sided α = 0.05, power 0.8): `exp(2.80·SD/√n)`;
  (3) sensitivity to the band of practical equivalence: the outcomes of H2 and H2b by the rule of the five outcomes
  with the bands `[1/b, b]`, b ∈ {1.25, 1.5, 2}, and the largest b at which the outcome ("QUBO better" for H2, "QUBO
  worse" for H2b) holds (from the bounds of the intervals).
  The numbers only describe the precision and the robustness; the confirmatory estimates and outcomes do not change —
  H2, H2b (description) — agreed: the authors (2026-11-22).
- 2026-11-22 — **Effect of tuning on the class estimates (review of the manuscript by the scientific supervisor, M5;
  exploratory, calibration instances, before the computation).** Source: the registered tuning report
  `configs/E2/pilot/screen.json` (run `20261012-133206-E2-tune_screen-852735`; the criterion is the median over the
  instances of the median over the seeds of PI⁺ at 10 s, N = 100, 200, 400, calibration instances). For each N and
  class (exact class, SA, tabu, swap-SA, local search): the criterion of the best, the second, the median and the worst
  configuration (quantiles of the distribution of the criteria over all configurations), their ratio to the best and
  the number of configurations in the tie band; in addition, the ratio of the criterion of the median and of the worst
  configuration of swap-SA to that of the best exact one (and the same for local search). These are the figures of the
  tuning on the calibration instances at 10 s, not a test contrast; the outcomes of H2 and H2b do not change — RQ2
  (description) — agreed: the authors (2026-11-22).
- 2026-11-22 — **Final gap and curves of the gap over time (review of the manuscript by the scientific supervisor, m9
  and M7; descriptive, before the computation).** For the instances and rows of the confirmatory bench (`bench_*`,
  references of `h2`):
  (1) the final gap `ĝ(T) = (f(T) − f_ref)/s_ref` at T = 60 s (median over the seeds per instance, as for PI⁺) of the
  representatives (exact, QUBO, LS): median, quartiles and the share of instances with ĝ(T) ≤ τ by cell C1–C5 (D1:
  descriptive);
  (2) the curves of `min(1, ĝ(f_inc(t)))` (median over the instances of the median over the seeds) over time t by cell
  C1–C5 and the same representatives, on a logarithmic grid from 0.1 s to 60 s; before t₀ the gap of the common start;
  (3) the figure of the performance profiles of PI⁺ from the already computed `secondary_20261017/profiles.csv` (a
  planned output, "archive only").
  No tests; the conclusions of H2 and H2b do not change. Implementation: `cif.experiments.e2_posthoc`; results:
  `results/E2/analysis/final_gap_20261122`, `…/curves_20261122` — RQ2 (description) — agreed: the authors
  (2026-11-22).
- 2026-11-22 — **Repetition of a part of the bench to check the stability of the timings (review of the manuscript by
  the scientific supervisor, M6; descriptive, before the run).** Part: the first 10 non-trivial instances of C1, C2 and
  C3 in the order of the seeds from the test screening (`configs/E2/pilot/eligibility_test.json`); roles: exact_rep (3
  seeds), swap-SA (qubo_rep, 10 seeds) and ls (10 seeds); the same common start, budget of 60 s, solver seeds and
  server (gpu-07) as `bench_factor`, but another session and another time. Reported: per instance and role the ratio of
  the PI⁺ of the repetition to that of the original run (PI⁺: the median over the same seeds): median, quartiles,
  minimum and maximum; the mean log R and log R_b of the part in the original run and in the repetition by cell; the
  load of the server and the share of CPU time in wall time in the repetition. A ratio outside [1/1.2, 1.2] (median
  over the instances of a role) is noted in the limitations. The confirmatory estimates and outcomes are not
  recomputed. Configuration: `configs/E2/stability.yaml`; run on gpu-07 with registration — RQ2 (description) — agreed:
  the authors (2026-11-22).

---

## Appendix A. Responses to reviews

### A.1. Round 0 (`docs/reviews/2026-10-04-q1-g0-plan.md`)

| Comment | What was done | Where |
|---|---|---|
| M1 overlap with the ISP RAS paper | "Relation to prior work"; legacy numbers (including 21.6×) are not used; the recomputation is an appendix; an erratum is not sent (decision of the authors) | §1 |
| M2 freeze timestamp, seeds | Zenodo/OSF; pilot after the timestamp; seeds separated; H1c is a held-out replication | preamble, §3, §2 |
| M3 "decomposition" | attribution; oracle with a hard `\|S\| = K`; `E_form(m)` is the ceiling of the given surrogate; no shares | §1, §2 |
| M4 certifiability | RQ1 only at N ≤ 24, with enumeration | §2 |
| M5 H1b | monotonicity descriptive; curve over m | §2 |
| M6 H1c/H1d | equal tuning; β range; mechanism exploratory; H1c on unseen families | §2, §6, §7.3 |
| M7 H2 | estimation with a band and five outcomes; representatives by calibration; H2b | §2 |
| M8 TTT | PI primary; `t_primal`/`t_cert`; censoring; end-to-end | §5 |
| M9 standard sets | confirmatory only ORlib with the Chang constraints; BCW/WK as validation | §3 |
| M10 normalization | `s_ref`; bp CE; `absgap` | §5 |
| M11 competitor and baseline | H2b (LS); SB excluded; validation with a consequence; SCIP seeds | §2, §4, §6 |
| M12 injection operator | (b) primary, fully specified; (a) descriptive; (c) | §2 |
| M13 walk-forward | K rule, λ lever, costs, delistings, FF49 RF; turnover exploratory | §3 |
| M14 margin and outcomes | SESOI → Δ; FF49 primary; four outcomes; GMV; RU: CE | §2, §7.4 |
| M15 H4 | quantum part in the thesis | §1 |
| M16 register | §7.1; H1a threshold; h is a generator factor; ORlib by clusters; DSR removed | §7.1, §2 |
| M17 budget | recomputation; exclusive nodes; 60 s | §6, §8 |
| M18 scope | without E4, SB, single-tree OA, D2; operator (a), RU, turnover exploratory; US only H3a | §1–§4, §9 |

### A.2. Round 1 (`docs/reviews/2026-10-07-q1-g0-plan-round1.md`)

| Comment | What was done | Where |
|---|---|---|
| N1 turnover of replicas | primary metric of H3a/H3b: Sharpe before costs; net is secondary; turnover of replicas reported; H3c on actual paths | §2 RQ3, §5, §7.1 |
| N2 operator (b) | energy, temperature, start, first hit; reachability check; sets `F_a`, `F_b`; limit 60 s; v for (a) | §2 RQ3, §8 |
| N3 inference rules of RQ3 | IUT + Holm over levels; primary FF49-MV, secondary Holm over the two; Δ for US and GMV; H3b on `log g`; GMV: variance (LW 2011); RU: CE unconditionally | §2 RQ3, §7 |
| N4 binding lever | λ from {5, 10, 20} by rule; report on the `K·u ≈ 1` regime | §3 |
| N5 PI | common start; anytime trajectories; one refinement; reference: best known; confined PI as sensitivity | §4, §5 |
| N6 budget and tuning | outer loop; criterion and budget; calibration sets per N; QUBO representative; H1c: 10 s | §3, §6 |
| N7 C4 | `u = 1`, λ by rule; otherwise descriptive | §3 |
| N8 register | Holm over {H1a, H1c}; H1c cells C1–C3; ORlib in H1c descriptive; H3c without SCIP, IUT; H2: pooled estimate, cells with 99 % CIs | §2, §7.1 |
| N9 RQ1 | shared seeds, paired test; no replacements; common K per pair; floor rule; §10 rows | §2, §10 |
| N10 §7.3 | `asinh`; nested models | §7.3 |
| N11 refinement and ORlib | `refine` over supports ⊆ S with `l = 0`; ORlib `Σz = K`; renaming and the `corner` grid | §2, §3 |
| N12 parameters | λ, `l`, u of the families; the `boot` base; US period and coverage; FF49 periods; limits of (c); GMV units | §2, §3 |
| N13 §10 | rows for all outcomes of H1a, H1c, H2, H2b, H3a–H3c, GMV, RU | §10 |
| N14 inconsistencies | 21.6× removed; wording for `select_universe`; the pool in tuning is `m_b`; `docs/PLAN.md` synchronized | §1, §3, App. B |
| N15 timeline | cuts of nice-to-have 11 accepted; list of code before the pilot | §4, §9, §11 |
| Nice-to-have 1, 2, 5–11 | `absgap`; consequence of the validation; GMV: variance; FF49 as a "laboratory"; H1c at N ≥ 100; no interval for `E_form` at large N; budget; RU only with Cbonds; cuts | §2–§5, §8 |
| Minor 1–13 | wording of the ceiling; rule for an incomplete pool; explicit R; v without projection; units of CE and GMV; `SeedSequence`; FF49 hash; one refinement for OA; censoring; choice of TTT instances; (c) on FF49; binding in C1–C3; name of factor h | §1–§6 |

Deviation from the reviewer's advice: H3c compares residuals **before costs** (like the H3b curve), while the
net returns of the actual paths are reported separately. Otherwise the residual would mix the calibration of
the curve with turnover costs.

### A.3. Diff check v2 → v2.1 (`docs/reviews/2026-10-07-q1-g0-plan-round1-check.md`)

| Change | What was done | Where |
|---|---|---|
| 1. Common K in a pair | `K` from `min(s_cont)` of the pair; the same for calibration pairs | §2 RQ1, §3 |
| 2. Injection levels | "reached" = all 30 replicas; L per arm; US-MV takes `L_a` of FF49-MV; empty `L_a` and `\|L\| < 3`: descriptive | §2 RQ3, §10 |
| 3. The "otherwise" branch for `λ_f` | `λ_f = 20`, the share is reported | §3 |
| 4. H3c dose | mean `ĝ_CE` over `F_a`; only within `[min L, max L]`; configurations for N = 100 | §2 RQ3 |
| 5. §10 "before costs" | rows H3a–H3c; net paths as estimates with CIs; H1a at `m₀ = 1`: from the test estimates | §10 |
| 6. Common start | warm start for all methods | §5 |
| 7. Number of H1c instances | 60–120 by the n rule | §2, §7.1 |
| Non-blocking | H3b: primary test separately; GMV: mean of logarithms; tuning per N and for C4/FF49; list of code | §2, §3, §7.1, §11 |

### A.4. Audit of the E0 additions (`docs/reviews/2026-10-08-audit-e0-additions.md`), data

| Finding | What was done | Where |
|---|---|---|
| F-1 FF49 rate | RF from French's monthly file, spread over trading days | §3 |
| D-2 spin-off days | 6 large ones corrected (`adjcorr-2`); sensitivity: the remaining 102 days | §3, §11 |

The other findings of the audit concern the code, not the plan (`docs/REVIEW.md`, the section on the audit of
2026-10-08).

### A.5. Consultation on the RQ3 operator (`docs/reviews/2026-10-08-q1-rq3-operator-consult.md`) and the RQ1 diagnostic

| Item | What was done | Where |
|---|---|---|
| Primary operator | (d) k best supports: ranks are distinct refined portfolios, superset cuts; R = 32 for FF49, rank 2 for US; `absgap` and 600 s per MIQP; ties; warm start | §2 RQ3 |
| H3a | rank 2, one TOST and one two-sided test per arm; distribution of doses | §2, §7.1, §10 |
| H3b | slope on `log ḡ_r`, ranks {2, 3, 5, 9, 17, 33}, B = 4999; sensitivity `log r` | §2, §7.1 |
| H3c | dose on `F_k`, range `[ḡ_2, ḡ_33]`, distribution of the solver's ranks | §2 |
| Fold set | `F_k`, balanced panel; degenerate folds excluded; no selection on gaps | §2 |
| Operator (b) | descriptive; 11 chains; a deterministic limit instead of 60 s; L, `L_a`, `F_a`, `F_b` only for (b) | §2, §10 |
| LW calibration | pair (optimum, rank 2) by market and arm; grid of blocks; numbers of pseudo-series and repetitions | §7.4 |
| Test for the variance | the LW2008 scheme for the difference of log variances, HAC with the delta method | §2, §7.4 |
| "Before costs" | pass with `tc = 0`, the other parameters as in the main pass | §2 |
| Accompanying changes | contribution 3, §5, §8, §9, §11 | §1, §5, §8, §9, §11 |
| RQ1: K = 2 | lower bound K = 3 from the design diagnostic (seeds 90 000+) | §2 RQ1, §9 |
| RQ1: batch | the work per call is fixed, chosen for ≈ 1 s in the pilot | §6 |

These are changes made before the freeze, so §12 is not needed.

## Appendix B. Tuning spaces (up to 30 configurations per method)

- **SA:** reads per batch `num_reads_b` ∈ [10, 1000]; sweeps ∈ [100, 10 000]; β range: the default or by the
  scale of the objective; penalty multiplier ∈ {1, 3, 10, 30, 100}; refinement per batch
  `m_b ∈ {20, 50, 200}`.
- **Tabu:** restarts per batch `num_restarts_b` ∈ [1, 100] (deterministic mode, R12); tenure ∈ [5, N/2];
  penalty multiplier and `m_b` as for SA.
- **Swap-SA:** `num_reads_b` ∈ [10, 500]; chain length ∈ [10·N, 1000·N]; temperature by the calibration of the
  hot temperature; `m_b` as for SA.
- **LS:** number of restarts ∈ [1, 200]; first or best improvement; neighborhood: a swap of one security.
- **Exact:** variant from {SCIP big-M, SCIP perspective-λ_min, SCIP perspective-SDP (N ≤ 150), OA HiGHS
  multi-tree}; for SCIP, `misc/usesymmetry` ∈ {default, 0}; the other parameters at their defaults. Symmetry
  detection in the SCIP presolve does not check the clock: in exploration at N = 400 it took 5.7–23 s of the
  10 s budget without finding any symmetry.
