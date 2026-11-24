# 20261124_shapeB_grid — local heuristic-cost grid for the B≤111 / R·B≤948 frontier

Local arithmetic only (official `SpinFreeData_V1` from
`data/competition/verifiers/dfthcsos/scoreinfra/costs_prepare.py`, imported directly so
no `kickmix` is needed).

## Model

```
T_total = heuristic_toffoli + loaderT
Q_total = heuristic_persistent + angles_persistent + max(heuristic_temporary, 82)
angles_persistent = 35 (rows > 1024, 11-bit selection) | 34 (rows <= 1024, 10-bit)
loaderT = 6714 (fixed, shipped 15-circuit family) | 2*3357*rows/1219 (linear rebuild)
```

Baseline reproduces exactly: `heurT 6500`, `Q 405`, `T 13214`,
`cost 46.9179816*13214*405 = 251,089,554.74`.

## Selected points (`grid.py`, full table in `grid.json`)

| R | B | C | rows | heurT | Q | cost@fixed | ratio | cost@linear | ratio |
|--:|--:|--:|-----:|------:|--:|-----:|-----:|-----:|-----:|
| 9 | 127 | 46 | 1219 | 6500 | 405 | 251.09M | 1.0000 | 251.09M | 1.0000 |
| 9 | 111 | 46 | 1075 | 6054 | 405 | 242.61M | 0.9662 | 227.54M | 0.9062 |
| 9 | 105 | 46 | 1021 | 6042 | 404 | 241.83M | 0.9631 | 221.12M | 0.8806 |
| 9 | 118 | 46 | 1138 | 6482 | 405 | 250.80M | 0.9988 | 242.27M | 0.9649 |
| 9 | 107 | 46 | 1039 | 6046 | 405 | 244.62M | 0.9743 | 223.62M | 0.8906 |
| 9 | 95 | 46 | 931 | 5608 | 404 | 234.02M | 0.9320 | 203.49M | 0.8104 |
| 8 | 111 | 46 | 964 | 5694 | 403 | 234.66M | 0.9344 | 208.05M | 0.8286 |
| 8 | 111 | 52 | 964 | 6069 | 403 | 241.75M | 0.9628 | 215.14M | 0.8568 |
| 8 | 118 | 46 | 1020 | 6076 | 403 | 241.84M | 0.9632 | 221.11M | 0.8806 |

Two cliffs matter: `B` inner-QROAM `ceil((B+1)/16)` (127→111 removes 448 heuristic T)
and `rows ≤ 1024` (11→10 selection bits, `−1 Q` and a much cheaper loader table).
`B=105` is the largest `B` with `rows ≤ 1024` at `R=9`; `B=111` is the top of the
7-block range. Both were tested in `../20261124_shapeB_cont111b` and are capacity-dead
(continuous e2 34.0 / 43.3 mHa vs 14.9 at `B=127`).
