# `multi_room` `wall_obstacle_violations` Audit

## Where `wall_obstacle_violations` is counted
- File: `src/genevac/prediction/sfm.py` (`SocialForceEvacuationBaseline.step`, lines 490–498).
- Condition: incremented by `1` whenever a proposed step `next_pos` fails `is_position_in_walkable_space(next_pos, ped.radius, self.building, target_exit)` or triggers `check_collision(prev_pos, next_pos, ped.radius, self.building, target_exit)`.
- Building: `multi_room_seed42` (`30.0m x 27.0m`), doorways: 4.

## Doorway Proximity Summary (Seeds 42–51)

| N | Seed | Total Violations | Within 1.0 m of Doorway | Share Within 1.0 m |
|---:|---:|---:|---:|---:|
| 12 | 42 | 57 | 57 | 100.0% |
| 12 | 43 | 43 | 43 | 100.0% |
| 12 | 44 | 54 | 54 | 100.0% |
| 12 | 45 | 52 | 52 | 100.0% |
| 12 | 46 | 52 | 52 | 100.0% |
| 12 | 47 | 48 | 48 | 100.0% |
| 12 | 48 | 51 | 51 | 100.0% |
| 12 | 49 | 34 | 34 | 100.0% |
| 12 | 50 | 38 | 38 | 100.0% |
| 12 | 51 | 43 | 43 | 100.0% |
| **12** | **ALL (10 seeds)** | **472** | **472** | **100.0%** |
| 40 | 42 | 278 | 278 | 100.0% |
| 40 | 43 | 240 | 240 | 100.0% |
| 40 | 44 | 300 | 300 | 100.0% |
| 40 | 45 | 314 | 314 | 100.0% |
| 40 | 46 | 235 | 235 | 100.0% |
| 40 | 47 | 278 | 278 | 100.0% |
| 40 | 48 | 270 | 270 | 100.0% |
| 40 | 49 | 239 | 239 | 100.0% |
| 40 | 50 | 263 | 263 | 100.0% |
| 40 | 51 | 267 | 267 | 100.0% |
| **40** | **ALL (10 seeds)** | **2684** | **2684** | **100.0%** |

## Sample Logged `(x, y)` Violating Steps (Seed 42, first 15 per N)

### N=12 (seed=42, total=57)

| Step | x (m) | y (m) | Min Doorway Dist (m) | Within 1.0 m |
|---:|---:|---:|---:|---|
| 25 | 7.050 | 15.262 | 0.262 | YES |
| 30 | 23.030 | 14.701 | 0.299 | YES |
| 34 | 7.005 | 14.906 | 0.094 | YES |
| 35 | 7.043 | 14.860 | 0.140 | YES |
| 36 | 7.039 | 14.813 | 0.187 | YES |
| 37 | 7.036 | 14.764 | 0.236 | YES |
| 38 | 7.033 | 14.717 | 0.283 | YES |
| 39 | 7.031 | 14.671 | 0.329 | YES |
| 46 | 6.992 | 11.724 | 0.276 | YES |
| 48 | 7.003 | 11.729 | 0.271 | YES |
| 49 | 7.025 | 11.736 | 0.264 | YES |
| 50 | 7.077 | 11.797 | 0.203 | YES |
| 53 | 23.183 | 15.377 | 0.377 | YES |
| 54 | 7.003 | 15.268 | 0.268 | YES |
| 54 | 7.034 | 12.139 | 0.139 | YES |

### N=40 (seed=42, total=278)

| Step | x (m) | y (m) | Min Doorway Dist (m) | Within 1.0 m |
|---:|---:|---:|---:|---|
| 18 | 22.937 | 11.767 | 0.233 | YES |
| 22 | 8.096 | 15.304 | 0.304 | YES |
| 25 | 6.841 | 15.220 | 0.220 | YES |
| 25 | 7.948 | 15.273 | 0.273 | YES |
| 25 | 6.927 | 11.664 | 0.336 | YES |
| 26 | 6.852 | 15.340 | 0.340 | YES |
| 26 | 22.969 | 12.064 | 0.064 | YES |
| 27 | 6.895 | 15.296 | 0.296 | YES |
| 27 | 8.046 | 15.271 | 0.271 | YES |
| 28 | 6.886 | 15.325 | 0.325 | YES |
| 28 | 7.041 | 11.720 | 0.280 | YES |
| 28 | 22.963 | 12.154 | 0.154 | YES |
| 29 | 6.894 | 15.307 | 0.307 | YES |
| 29 | 8.005 | 15.296 | 0.296 | YES |
| 29 | 22.956 | 12.200 | 0.200 | YES |
