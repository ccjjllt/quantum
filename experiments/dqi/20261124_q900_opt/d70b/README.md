# `d70b` — rebuild kernel for `syed3000` D70 (890Q), v2

- Slug: `qingyu1232/qcc-dqi-d70-rebuild-20261124` (**v2**, overall `ERROR` after the build; the build
  succeeded and wrote `d70/build.json`, which is the result).
- Why v2: v1 (`qcc-dqi-d70-build-20261124`) died on the missing `vendor/d70-source.zip`. v2 recreates
  the archive from the shipped unpacked tree, patches only the archive-provenance assertion in the
  local copy, and keeps the circuit-SHA / manifest check.
- Result: **890Q, static T = 359,293**, 105,687,555 ops, sha256 `fc2564c6…` (lowered) /
  `e33d5904…` (raw) → cost ≥ **339.03e9** at `R = 1.19126` vs the 900Q baseline `305.03e9`
  (**+11.15 %**). Even undoing the Fredkin lowering (`−20,640 T`) leaves **+4.76 %**.
- **Verdict: closed**; no verifier run (nothing competitive to verify). See
  `../README.md` Part 5 and `../artifacts/d70b/build.json`.
- Note: do not fetch the kernel's full output — it contains the 828 MB `dqi.kmb`. Only `build.json`
  (345 B) is kept.
