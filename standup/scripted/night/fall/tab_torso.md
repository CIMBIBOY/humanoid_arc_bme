| run | hand_ok (no floor, no self) | hand floor | hand self | torso F med/max N | head acc 15 ms med/max g | torso acc med g | motor sat. s max | ext. joint load max (x EFF) | hand speed med/max m/s | fired | latency med/max s | lead min s | class ok | end poses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline D0 | 0/40 | 29 | 40 | 3738 / 7681 | 30.4 / 38.5 | 15.2 | 2.90 | 30 | 3.48 / 3.82 | 0 |  |  | 0/0 | prone 19, supine 11, side_L 4, side_R 6 |
| guard D0 | 28/40 | 6 | 9 | 1450 / 4122 | 16.9 / 32.4 | 8.3 | 0.50 | 29 | 4.11 / 6.26 | 40 | 0.26 / 0.42 | 0.22 | 40/40 | prone 14, supine 25, upright 1 |
| baseline D1 | 0/40 | 29 | 40 | 3834 / 6463 | 31.5 / 38.9 | 16.4 | 2.92 | 31 | 3.48 / 4.00 | 0 |  |  | 0/0 | prone 20, supine 11, side_L 4, side_R 5 |
| guard D1 | 30/40 | 0 | 10 | 1252 / 4510 | 15.7 / 32.1 | 6.8 | 0.46 | 20 | 4.15 / 5.64 | 40 | 0.24 / 0.42 | 0.22 | 40/40 | prone 14, supine 23, upright 3 |
| baseline D2 | 40/40 | 0 | 0 | 0 / 0 | 0.2 / 0.5 | 0.1 | 0.00 | 1 | 0.10 / 0.17 | 0 |  |  | 0/0 | upright 40 |
| guard D2 | 40/40 | 0 | 0 | 0 / 0 | 0.2 / 0.5 | 0.1 | 0.00 | 1 | 0.10 / 0.17 | 0 |  |  | 0/0 | upright 40 |

by direction class (hand_ok /10, median head acc g, median torso F N), baseline -> guard
- D0: fwd: 0->4/10, head 37.7->17.2, torso 4293->0; back: 0->10/10, head 30.1->25.3, torso 5732->3266; left: 0->7/10, head 27.9->15.6, torso 493->1302; right: 0->7/10, head 28.6->15.0, torso 0->1626
- D1: fwd: 0->2/10, head 37.6->14.2, torso 4328->11; back: 0->10/10, head 29.0->26.0, torso 4885->2566; left: 0->8/10, head 29.0->14.9, torso 400->1183; right: 0->10/10, head 29.9->14.7, torso 200->1177
