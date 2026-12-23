# HoldStation

How much energy does an unmoored surface gateway need to stay above a seafloor node?

**About 290 Wh per day of propulsion** at Station ALOHA, north of Oahu, to stay within 1 km of the node all year in 2026 modelled currents. That is 12 W on average. The hull is my assumption, not a real product's, and the answer scales almost directly with its drag.

![Energy against time in range at four Hawaii sites](results/energy_vs_time_in_range.png)

Each line is one site and each dot is a different boat top speed. A slower boat gets swept away on strong days, so it spends less time in range.

## What I found

1. **Where you put the node matters most.** The same boat needs 264 Wh/day south of Oahu and about 1,130 off Kona.
2. **Size the battery for bad days, not the average.** At ALOHA the median day takes 146 Wh and the worst takes 3,580. The worst 5% of days use 30% of the year's energy.
3. **Clever control barely helps.** Holding the centre, holding the edge, planning on a forecast and the RL agent all land within 2% of each other at ALOHA.
4. **The RL agent did not win.** It used 0.1% more energy than the simple edge-holding rule it was built on, averaged over 48 runs in 2026 (range −0.2% to +0.6%).
5. **Drifting and sprinting back is the worst plan.** It costs 44% to 82% more than holding the edge at 1 km, because power rises steeply with speed.

### Power budget, holding the edge of a 1 km circle, 2026

| Site | Mean Wh/day | 95th percentile day | Worst day | Worst 3 days in a row | Time in range |
|---|---|---|---|---|---|
| Station ALOHA | 287 | 1,054 | 3,580 | 7,872 | 100% |
| South Oahu | 264 | 925 | 3,327 | 6,482 | 100% |
| Alenuihaha | 356 | 1,078 | 2,585 | 6,602 | 100% |
| Kona lee | 1,114 | 3,863 | 9,233 | 24,111 | 98.3% |

This is propulsion only. It leaves out the computer, acoustic modem, satellite link and any solar input.

![Daily energy at Station ALOHA](results/aloha_daily_energy.png)

### Controllers, 1 km circle, Wh per day

| Controller | ALOHA | South Oahu | Alenuihaha | Kona lee | Kona in range |
|---|---|---|---|---|---|
| Hold the edge | 287 | 264 | 356 | 1,114 | 98.3% |
| RL agent, mean of 3 seeds | 288 | 265 | 357 | 1,114 | 98.4% |
| Hold the centre | 291 | 267 | 360 | 1,115 | 98.7% |
| Forecast and plan (MPC) | 292 | 265 | 351 | 1,131 | 98.2% |
| Drift, then sprint back | 512 | 480 | 621 | 1,607 | 98.0% |
| Benchmark that knows the future | 241 | 226 | 309 | 1,034 | 100% |

All controllers stay in range at least 99.9% of the time at the first three sites. At Kona the drift sometimes exceeds the boat's 1.5 m/s top speed. The benchmark ignores that limit, so its Kona number is not achievable by this boat.

The benchmark leaves 7% to 16% to gain at 1 km, but only by knowing future currents. MPC does best with a wide circle: at Alenuihaha with a 4 km circle it uses 4% less than holding the edge.

![Energy by controller](results/energy_by_controller.png)

### How fast must the boat be?

Time within 1 km, and mean Wh per day, when the top speed is limited:

| Top speed | ALOHA | South Oahu | Alenuihaha | Kona lee |
|---|---|---|---|---|
| 0.5 m/s | 44%, 143 | 27%, 119 | 15%, 164 | 9%, 328 |
| 1.0 m/s | 96%, 282 | 94%, 246 | 92%, 342 | 78%, 955 |
| 1.25 m/s | 99.9%, 287 | 98.9%, 261 | 99.2%, 356 | 93%, 1,071 |
| 1.5 m/s | 100%, 287 | 100%, 264 | 100%, 356 | 98%, 1,114 |
| 2.0 m/s | 100%, 287 | 100%, 264 | 100%, 356 | 99.8%, 1,132 |

### Around Hawaii

![Map of energy per day](results/hawaii_map.png)

At 256 points the median is 433 Wh/day, and the middle 80% run from 255 to 768. At 24% of the points this boat is in range less than 99% of the time.

## How far to trust the number

**The hull assumption dominates.** At ALOHA, 1 km circle, holding the edge (base case 287):

| Change | Wh/day |
|---|---|
| Half the drag | 131 |
| Double the drag | 659 |
| Wind pushes the hull at 1.5% of wind speed, not 3% | 270 |
| Wind pushes the hull at 5% of wind speed | 362 |
| 40% propulsion efficiency, not 55% | 395 |
| 70% propulsion efficiency | 226 |

**The year, or the ocean model, matters as much.** Repeating the test on 2020 gives far less: 70 Wh/day at ALOHA, 117 south of Oahu, 241 at Alenuihaha and 674 off Kona. 2020 comes from a different product (a reanalysis; 2026 is a forecast model), so I can't say how much is the year and how much is the model. RL again uses 0.1% more than holding the edge. MPC does better than in 2026, using up to 5% less.

**Radar agrees on size, not on timing.** At one spot south of Oahu, 88 days of measured radar currents give 190 Wh/day and the model gives 213 for the same dates. The hour-by-hour match is poor (correlation 0.35 east-west, −0.02 north-south). Use these results as statistics, not as a forecast for a given day.

**Other limits**

- The current is the same everywhere inside the circle. A rough estimate puts that error at −13% to +9% for 1 km, and more for 4 km.
- Waves add no resistance in the model, so rough days are probably underestimated.
- The current models have 3-hour steps and roughly 4 km cells. Smaller, faster features are missing.
- The 2026 wind record has gaps of 102, 30 and 6 hours, filled by straight lines. Radar has 11% missing, with a longest gap of 54 hours.
- The benchmark is a near-optimal solution, not a proven lower bound. Its energy was still changing by up to 0.6% when the solver stopped.
- I found no public specs for a hull, modem or satellite provider to check against.

## How it works

**Vessel.** With the motor off, the hull drifts at `current + 3% of wind`. Motor power comes from water drag and ideal-propeller theory. Assumed values: drag area 0.10 m², propeller disk 0.10 m², battery-to-thrust efficiency 55%, top speed 1.5 m/s. At 1 m/s in still air it draws about 112 W. See `holdstation/vessel.py`.

**Controllers** see only their position and the drift and wind measured in the previous 5-minute step.

- **Hold the centre** cancels the drift and returns to the middle.
- **Hold the edge** drifts for free until it is near the edge, then cancels only the outward push.
- **Drift, then sprint back** drifts to a trigger distance and motors home.
- **MPC** fits the tides to the last 10 days, forecasts 36 hours and replans every hour.
- **RL** is a PPO agent that adds a correction to edge-holding every 30 minutes.

**Fair testing.** Settings were chosen, and the agents trained, on 2018 and 2019 only. Every controller was tuned on the same places, dates and scaled currents, for least energy with at least 99% in range at every radius. Sprint-and-return never reached 99%, so it uses its best setting for time in range (98.9%). The four sites were picked before any energy result.

Two disclosures. Training and tuning currents are scaled by a random 0.7 to 2.0, a range I chose after seeing that 2026 currents were stronger than 2018 and 2019. The final tuning and training also came after some early 2026 runs: a map with edge-holding and a check of a few controllers at Kona. No setting was picked by its 2026 score, but 2026 was not a fully blind test. The 2020 controller runs came only after everything was fixed.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q             # 20 tests, about 15 seconds
python scripts/tune.py          # 4 minutes on 4 cores
python scripts/train_rl.py 400  # 10 to 20 minutes
python scripts/evaluate.py      # about 10 minutes
python scripts/tradeoff.py
python scripts/fetch_data.py map && python scripts/make_map.py
python scripts/plot.py
```

The site, training and radar data are already in `data/`. `scripts/fetch_data.py` downloads them again; only the map needs an extra download. Tuned settings, trained agents and every result are in `results/`.

## Data

All from the [PacIOOS ERDDAP server](https://pae-paha.pacioos.hawaii.edu/erddap/): `roms_hiig` (2026 currents), `roms_hiig_reanalysis` (2018 to 2020 currents), `wrf_hi` (hourly wind) and `hfradar_ushi_6km` (radar currents). The period is January 1 to December 20 for both 2026 and 2020.
