> Plain text version of "Anticipatory hybrid generation (Blueprint 1): statement v2", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/BLUEPRINT1_STATEMENT.html)

# Anticipatory hybrid generation (Blueprint 1): statement v2

**Status (9 Dec 2026):** candidate thesis direction, not adopted. It is gated by Dataset F ([`DATASET_F_SPEC.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-1-of-3.md)): an oracle-level kill test due by noon on 14 Dec. Learned arms come after 15 Dec with a separate approval. This version applies the corrections of `NOTE-20261209-BP1-ALIGN` and `NOTE-20261209-E-NUMBERS-CHECK`, and the narrowed scope of `DEC-20261209-STEERING` item 3.

**Source.** v1 was written in another Claude session and pasted by the user on 9 Dec. Only a summary of it is on disk (`research_notes/Blueprint 1 alignment check/pasted_blueprint1.md`). This rewrite works from that summary. The wording of any v1 passage that the summary does not quote may be lost.

## 1. The claim, narrowed

Some generators commit their output piece by piece: streaming, receding-horizon and block-causal samplers. In sequential hybrid data, a continuous segment can prepare for a discrete decision that comes after it. If that decision is still open when the segment is committed, the segment's exact law is a mixture over the open choices. A sampler that takes a few unimodal (Gaussian or mean) steps per piece then averages the modes or collapses onto one of them. Either way the later decision no longer agrees with the motion that prepared for it.

v1 claimed this happens generally. Dataset E shows that it does not: simple escapes exist (§3). The claim is therefore worth making only where those escapes are unavailable or costly:
1. **Committed or asynchronous execution.** The executed prefix is frozen. It cannot wait for a later decision or be regenerated after it.
2. **Chunk boundaries misaligned with variable-duration switches.** Switch times vary and do not line up with chunk ends, so no fixed decision-aligned block order exists.
3. **Multi-block anticipation.** The motion anticipates a choice two or more blocks ahead, beyond one block of lookahead.
4. **Learned few-call samplers.** At 1–4 calls per block the network's mean-like step is too smooth (`FINDING-20261209-E-BRIDGE`), and extra steps cost too much.

Dataset F builds conditions 1–3 with an exact law. Condition 4 is F's learned phase. Late-arriving information (a decision that depends on observations made after the anticipating motion) is deferred.

## 2. What Dataset E established (corrected)

All numbers are from Dataset E's exact oracles. Each holds only with the conditions stated.

| Statement | Conditions | Evidence |
|:--|:--|:--|
| The mean step collapses onto one plan: 95% of rows on one plan, plan TV 0.94 | B0 (exact posterior mean, stochastic DDPM, uniform grid), `block_seg` order, one step per block, J-core. F-core 0.75, open-loop 0.98 | oracle report §3.4 |
| A trained network does the same | block_seg: 81% of rows on one plan, plan TV 0.89–0.92 over three J-core seeds | milestone report §5.3 |
| One exact Gaussian per call still leaves impossible rows | exact B1 in block_seg: 52–70% of rows out of support at 1 step per block, 13–46% at 2, 1–12% at 4, 0–1% at 8 | oracle report §3.6 |
| The error belongs to the order × anticipation pair | absent without anticipation (J-no-anticipation: 0.1% out of support, plan TV 0.037) | oracle report §3.6 |
| Masking and uniform action noise differ only in gradual reveal | joint and plan_first at N ≤ 12; identical for plan-resolved samplers and N ≥ 14–22 | oracle report §9 |

## 3. Where the escapes are (what E rules out)

- **Decide first, one block ahead.** The decision-aligned order (`block_dec`) never draws an inconsistent next action. With exact B1 it is an exact sampler at N = 1, 2, 4 under F-core and open-loop (oracle report §3.6). It needs only one block of lookahead, not the whole plan. v1's "decide-first works only if every decision is fixed up front" is wrong.
  - The escape is from the order × anticipation error only. With the mean step (B0) or a trained network, block_dec still drifts from the law's plan frequencies at one step per block (plan TV 0.51–0.52 in J-core), because the generated motion is too smooth (`FINDING-20261209-E-BRIDGE`).
- **Plan first.** plan_seq is exact by the chain rule when the conditionals are exact.
- **More steps per block.** The one-Gaussian error is gone by about 8 steps per block (44 calls per row). v1's "better solvers and larger models do not remove it" is withdrawn. What E supports is narrower: the error persists at ≤ 4 steps per block whatever the covariance. Deterministic solvers were never run on block_seg.
- **Mixture kernels.** B2c (draw a plan by its weight, then its Gaussian) gives plan TV 0.03–0.07 at N = 1–2. B2c is an exact mixture-of-plans kernel, not revision.
- **Not established:** "cross-modal revision fixes it". E never ran a revision, re-noising or remasking sampler. This must not be cited.

## 4. A desk finding that shapes the gate

Two facts, both checkable by hand:
1. **Deciding first makes one Gaussian step exact.** With an oracle that draws exactly at every call, every order is exact. With one Gaussian per call (the best any Gaussian head can do), an order that decides every discrete variable the next committed piece depends on, before committing it, makes that piece a single Gaussian, so the Gaussian step is exact there. A Gaussian revision step cannot beat such an order at the oracle level. It can only match it.
2. **A restart without new information is a time grid.** In a stochastic DDPM sampler, a reverse step from t = 1 to s draws x_s = α_s x̂₀ + σ_s ε, which is exactly re-noising the prediction x̂₀ to time s. A continuous-only "re-noise and re-denoise" pass therefore acts largely like a choice of time grid, unless a decision arrives between the two passes. Waiting for that decision is a commit delay. A fair comparison gives the cheap fixes a tuned grid and reports every arm's delay.

So at the oracle level, revision can win only where some latent variable cannot be decided first. In F that is the segment timing, which is not a token (as in real demonstrations and in the Hybrid Diffusion Planner's symbolic plans). F's prediction (spec §11) is that the oracle-level gate most likely says **shrink**. If the thesis survives anywhere, it is expected in the learned phase, where a network's plan head and its too-smooth motion are not exact.

## 5. Research questions

- **RQ1 (barrier).** For a committed piece generated by an order, define its *unresolved set*: the discrete variables (undecided actions, segment timings) that its law depends on and that are not yet fixed. Give a closed-form lower bound on the error of any single-Gaussian call in terms of that set's information about the piece and the separation of its components. The bound is zero when the set is empty, and that is exactly when an order escapes. This is the content of the fallback "barrier-plus-ordering" paper.
- **RQ2 (revision).** When the unresolved set cannot be emptied (timing not tokenized, lookahead below the anticipation range, learned conditionals), does a step that re-opens both the uncommitted motion and the uncommitted decisions beat the best ordering with a tuned schedule, at matched calls and matched commit latency?
- **RQ3 (learned, after F's oracle gate).** Do the answers to RQ1–RQ2 hold for a trained network at 1–4 calls per block?
- Real data (robotics) and a second domain come only after F. Robomimic Square and Can have no branching choice, only uncertain timing (`NOTE-20261209-BP1-ALIGN`). FlowMol3 already re-masks committed tokens and is a later testbed without time order (`ADDENDUM-20261209-P3-DOMAIN2-FLOWMOL3`).

## 6. Kill rule (the user's)

If block_dec, plan_seq or receding-horizon replanning matches revision within the floor in every structural variant, Blueprint 1 shrinks to a barrier-plus-ordering paper. The operational definitions (floor, match, win, variants, budgets) are in the F spec §11.

## 7. Claims dropped or marked unverified

- Synthea is a forward simulator, not a closed-form law over lab trajectories. Its "known law" claim is dropped.
- The citations Multi-Block Editing, Coupled MJP, ProSeCo, GIDD, and the MIMIC-IV usage claims are unverified and are not cited.
- Verified related work in the project's notes: Hybrid Flow Matching (re-masks a fixed fraction of the least-confident visible tokens at predefined steps; the trajectory is not rewound), Diffusion ReRoll (re-noises chunk regions; Gaussian only, no discrete variables), SCOPE (post-hoc uncertainty tubes) and FlowMol3 (masked CTMC that re-masks committed tokens).

> End of the document.
