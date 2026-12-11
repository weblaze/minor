# Q1 legacy code

Code that the shared pipeline replaced. It is kept unchanged for reference and is not imported by any stage.

| File | State | Replaced by |
|---|---|---|
| `data.py` | `methods/q1/data.py` as of commit `7cbaa49` (code transforms, window dataset, art datasets of Q1) | `abstraction/data/codes.py` (code transforms, bit-identical codes for Q1) and `abstraction/pipeline/data.py` |

The runs of phase 1 logged in `docs/run_log.md` were made with this file. The complete code of those runs is at the tags `v0.3.0` (S1), `v0.4.0` (Q1) and `v0.5.0` (F1) and at the commits named in the run log.
