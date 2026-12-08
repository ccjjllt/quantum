# Macroscopic Algebraic & Coding-Theory Audit (`gpt-6.2-astra` `ultra`, 2026-12-02)

- **Audited baseline / banked frontier**: `3fb3bafb` and our 4-tier 5-salt verified 900Q Pareto suite (`4fbb562a` `compact0`, `136b9473` `compact4`, `49f3a252` `k8`, `41fd9b2b` `k12`).
- **Tooling**: Read-only `codex exec -m gpt-6.2-astra -c 'model_reasoning_effort="ultra"'` (177,178 tokens, zero files modified during audit).
- **Prompt**: [prompt.txt](../../../artifacts/macro_algebra_audit_20261202/prompt.txt)
- **Full proof-level report**: [CODEX_MACRO_AUDIT.md](CODEX_MACRO_AUDIT.md)

## Executive Verdict
**NO-GO for any new 5-salt verification run.** No macroscopic algebraic or architectural refactoring achieves `>= 50` T/shot-equivalent net reduction in `Q^2 * mean_T` within the `<= 2.15 GB` raw `.kmb` / 30 GB verifier RAM ceiling. All 4 banked 5-salt verified Pareto candidates remain untouched and locked as our final DQI deliverables:

- **Best `Q^2 * mean_T` strictly under `2.15 GB`**: `dqi_wave3_k8` (`49f3a252`, `1.789 GB`, `316,071.19` 5-salt T/shot, `Q^2 * T = 256.017664B`, `4/512k` val / `0` ph err)
- **Fastest balanced pick**: `dqi_wave3_compact4` (`136b9473`, `1.404 GB`, `219.7s`/salt, `316,073.15` 5-salt T/shot, `2/512k` val / `0` ph err)
- **Zero-overhead ultra-compact pick**: `dqi_wave3_compact0` (`4fbb562a`, `1.020 GB`, `166.9s`/salt, `316,075.78` 5-salt T/shot, `4/512k` val / `0` ph err, `0/0` default-salt err)
- **Maximum-T 30 GB ceiling comparator**: `dqi_wave2_stack` (`41fd9b2b`, `2.174 GB`, `502.3s`/salt, `316,070.60` 5-salt T/shot, `Q^2 * T = 256.017183B`, `8/512k` val / `0` ph err)
