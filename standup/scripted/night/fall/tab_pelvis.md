| run | hand_ok (no floor, no self) | hand floor | hand self | torso F med/max N | head acc 15 ms med/max g | torso acc med g | motor sat. s max | ext. joint load max (x EFF) | hand speed med/max m/s | fired | latency med/max s | lead min s | class ok | end poses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline D0 | 0/40 | 31 | 39 | 2363 / 7194 | 30.4 / 38.5 | 14.6 | 2.94 | 31 | 3.48 / 3.80 | 0 |  |  | 0/0 | prone 18, supine 9, side_L 7, side_R 6 |
| guard D0 | 35/40 | 2 | 3 | 1936 / 3719 | 19.7 / 27.7 | 9.3 | 0.37 | 28 | 4.22 / 6.10 | 40 | 0.12 / 0.50 | 0.23 | 40/40 | prone 15, supine 24, upright 1 |
| baseline D1 | 0/40 | 32 | 39 | 2202 / 7173 | 29.7 / 39.2 | 14.6 | 3.10 | 30 | 3.49 / 4.00 | 0 |  |  | 0/0 | prone 19, supine 9, side_L 7, side_R 5 |
| guard D1 | 38/40 | 1 | 1 | 1210 / 3332 | 17.3 / 26.7 | 7.8 | 0.39 | 26 | 4.29 / 6.01 | 40 | 0.12 / 0.54 | 0.24 | 38/40 | prone 17, supine 23 |
| baseline D2 | 40/40 | 0 | 0 | 0 / 0 | 0.2 / 0.7 | 0.3 | 0.00 | 1 | 0.17 / 0.30 | 0 |  |  | 0/0 | upright 40 |
| guard D2 | 40/40 | 0 | 0 | 0 / 0 | 0.2 / 0.7 | 0.3 | 0.00 | 1 | 0.17 / 0.30 | 0 |  |  | 0/0 | upright 40 |

by direction class (hand_ok /10, median head acc g, median torso F N), baseline -> guard
- D0: fwd: 0->9/10, head 36.8->16.9, torso 4350->0; back: 0->7/10, head 33.8->24.7, torso 6778->2670; left: 0->10/10, head 27.7->20.1, torso 0->1998; right: 0->9/10, head 26.8->17.0, torso 189->1363
- D1: fwd: 0->9/10, head 36.6->17.1, torso 4094->436; back: 0->9/10, head 29.4->23.0, torso 4200->2104; left: 0->10/10, head 28.7->18.1, torso 0->1172; right: 0->10/10, head 29.1->14.4, torso 416->1184
