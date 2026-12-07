# Public divergence repair regression traces

`historical.json` is a portable development fixture captured from the October 21
M3 public digit campaign through its strict scale-aware loader. It retains one
actual monitor from each of three runs: baseline seed 29 through the false entry
at round 19; fault seed 29 through round 27 (already active before injection at
25); and fault seed 41 through its correct detection at round 27. Prefixes begin
at round zero so the production detector's ordering and warm-up remain intact.

Every scale and round value is taken from the original loader observations. The
loader may algebraically recover group absolute spread from saved group
normalized spread and mean norm, as in the original assessment; this does not
invent per-node curves. Source log/manifest hashes, source observation counts,
original index/freeze hashes, policy hash, and fixture content hash are retained.
These truncated single-monitor traces cannot establish full-horizon recovery,
independent repetitions, live delivery, or held-out performance.

The [M3 evidence index](https://github.com/devesh1011/dromeus/blob/v0.3.0/benchmarks/results/m3/README.md)
lists the retained logs, configurations and warning assessments. The original
capture script and its input index were omitted from the release. To compare the
current fixture with the captured copy, run this from the repository root:

```bash
git show v0.3.0:tests/fixtures/divergence_repair/historical.json | cmp - tests/fixtures/divergence_repair/historical.json
```
