# HoldStation

A surface gateway is a small motorised buoy that relays data from a sensor on the seafloor. With no mooring, how much energy does it need to stay above that sensor?

**About 290 Wh per day of propulsion, or 12 W on average**, to stay within 1 km of a node at Station ALOHA, north of Oahu, in modelled currents for January 1 to December 20, 2026.

Treat that as an order of magnitude. The same boat needs only 70 Wh/day in 2020 currents, which come from a different ocean model, and 660 if the hull has twice the drag I assumed. The hull is my guess, not a real product.

![Energy against time in range at four Hawaii sites](results/energy_vs_time_in_range.png)

Each line is one site and each dot is a different boat top speed. A slower boat gets swept away on strong days, so it spends less time in range. The lines end at a 2.5 m/s boat; the tables below use 1.5 m/s unless they say otherwise.

## What I found

1. **Where and when matter most.** In 2026 the same boat needs 264 Wh/day south of Oahu and 1,114 off Kona. At ALOHA, 2026 takes four times as much as 2020.
2. **Size the battery for bad days, not the average.** At ALOHA the median day takes 146 Wh and the worst takes 3,580. The worst 5% of days use 30% of the year's energy.
3. **Without a good current forecast, clever control barely helps.** With a 1 km circle, planning ahead saved about 5% at best over a simple rule: drift freely, then hold at the edge.
4. **My reinforcement learning (RL) agent did not beat the rule it started from.** It used 0.1% more energy on average over 48 runs in 2026 (range −0.2% to +0.6%). Its score did not improve during training, so this shows that my agent found nothing, not that RL can't help.
5. **Drifting and then sprinting back was the worst plan at every site.** Power rises steeply with speed, so the cost depends on how hard it sprints: 9% to 18% more than holding the edge at a gentle 0.05 m/s, and 44% to 82% more at the 0.2 m/s that tuning picked.

### Power budget, holding the edge of a 1 km circle, 2026

| Site | Mean Wh/day | 95th percentile day | Worst day | Worst 3 days in a row | Time in range |
|---|---|---|---|---|---|
| Station ALOHA | 287 | 1,054 | 3,580 | 7,872 | 100% |
| South Oahu | 264 | 925 | 3,327 | 6,482 | 100% |
| Alenuihaha | 356 | 1,078 | 2,585 | 6,602 | 100% |
| Kona lee | 1,114 | 3,863 | 9,233 | 24,111 | 98.3% |

This is propulsion only. It leaves out the computer, acoustic modem, satellite link and any solar input.

**Why 1 km?** It is an assumed horizontal distance, not a modem range. I did not model water depth or the acoustic link. The choice changes little: at ALOHA, holding the edge takes 289 Wh/day at 500 m, 287 at 1 km, 283 at 2 km and 272 at 4 km.

![Daily energy at Station ALOHA](results/aloha_daily_energy.png)

### Controllers, 1 km circle, Wh per day

| Controller | ALOHA | South Oahu | Alenuihaha | Kona lee | Kona in range |
|---|---|---|---|---|---|
| Hold the edge | 287 | 264 | 356 | 1,114 | 98.3% |
| RL agent, mean of 3 seeds | 288 | 265 | 357 | 1,114 | 98.4% |
| Hold the centre | 291 | 267 | 360 | 1,115 | 98.7% |
| Forecast and plan (model predictive control, MPC) | 292 | 265 | 351 | 1,131 | 98.2% |
| Drift, then sprint back at 0.2 m/s | 512 | 480 | 621 | 1,607 | 98.0% |
| Benchmark that knows the future | 241 | 226 | 308 | 1,033 | 100% |

All controllers stay in range at least 99.9% of the time at the first three sites. At Kona the drift sometimes exceeds the boat's 1.5 m/s top speed. The benchmark ignores that limit, so its Kona number is not achievable by this boat.

The benchmark leaves 7% to 16% to gain at 1 km, and up to 33% at 4 km, but only by knowing future currents. MPC does best with a wide circle: at Alenuihaha with a 4 km circle it uses 4% less than holding the edge.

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

At 256 points the median is 433 Wh/day, and the middle 80% run from 255 to 768. At 24% of the points this boat is in range less than 99% of the time, so its energy there is an underestimate. Blank squares near the centre are islands.

## How far to trust the number

**The hull is a guess, and it matters.** At ALOHA, 1 km circle, holding the edge (base case 287):

| Change | Wh/day |
|---|---|
| Half the drag (water and wind force) | 131 |
| Double the drag (water and wind force) | 659 |
| Wind pushes the hull at 1.5% of wind speed, not 3% | 270 |
| Wind pushes the hull at 5% of wind speed | 362 |
| 40% propulsion efficiency, not 55% | 395 |
| 70% propulsion efficiency | 226 |

**The year, or the ocean model, matters at least as much.** Repeating the test on 2020 gives far less: 70 Wh/day at ALOHA, 117 south of Oahu, 241 at Alenuihaha and 674 off Kona. 2020 comes from a different product (a reanalysis; 2026 is a forecast model), so I can't say how much is the year and how much is the model. RL again uses 0.1% more than holding the edge. Against holding the edge, MPC uses 1% to 5% less at three sites and 1% more off Kona.

**Radar roughly agrees on size, not on timing.** At one spot south of Oahu, over 88 days, measured radar currents give 190 Wh/day and the model gives 213. Both runs share the same modelled wind; with the wind removed it is 119 against 150, so the model reads high there. The hour-by-hour match is poor (correlation 0.33 east-west, −0.01 north-south). Use these results as statistics, not as a forecast for a given day. `scripts/radar_check.py` prints these numbers.

**Other limits**

- The current is the same everywhere inside the circle. I have not measured the error this causes; it should grow with the circle, so trust the 4 km results least.
- Waves add no resistance in the model, so rough days are probably underestimated.
- The current models have 3-hour steps and roughly 4 km cells. Smaller, faster features are missing.
- The 2026 wind record has gaps of 102, 30 and 6 hours, filled by straight lines. The longest falls inside the radar comparison. The 2020 wind has a 54-hour gap. Radar is missing 12% of hours, with a longest gap of 54 hours.
- The benchmark is a near-optimal solution, not a proven lower bound.
- Fouling, battery size and peak motor power are not modelled.
- The hull is not checked against a real vehicle. Tow-test or bollard-pull data would be the first thing to replace it with.

## How it works

**Vessel.** With the motor off, the hull drifts at `current + 3% of wind`. Motor power comes from water drag and ideal-propeller theory. Assumed values: drag area 0.10 m², propeller disk 0.10 m², 55% efficiency from battery to an ideal propeller, top speed 1.5 m/s relative to free drift. At 1 m/s in still air it draws about 112 W. See `holdstation/vessel.py`.

**Controllers** see their position and the drift and wind up to the previous 5-minute step, never the future.

- **Hold the centre** cancels the drift and returns to the middle.
- **Hold the edge** drifts for free until it is near the edge, then cancels only the outward push.
- **Drift, then sprint back** drifts to a trigger distance and motors home.
- **MPC** fits the tides to the last 10 days, forecasts 36 hours and replans every hour.
- **RL** is a PPO agent that adds a correction to edge-holding every 30 minutes.

**Fair testing.** Settings were chosen, and the agents trained, on 2018 and 2019 only. Every tuned controller saw the same places, dates and scaled currents. The rule was least energy with at least 99% in range at every radius. No sprint setting I tried reached 99%, so it uses the one with the best time in range (98.9%). MPC is slow to run, so I tried only 4 settings for it, against 24 for holding the edge. The four sites were picked before any energy result.

**Not a fully blind test.** Training and tuning currents are scaled by a random 0.7 to 2.0, a range I chose after seeing that 2026 currents were stronger than 2018 and 2019. The final tuning rule, settings grid and RL training also came after some early 2026 runs: a map with edge-holding and a check of a few controllers at Kona. No setting was picked by its 2026 score. The first 2020 runs came after tuning and training were final.

## Run it

Tested with Python 3.13. On Linux, `torch` pulls in several GB of GPU packages; the CPU-only build is enough. To check the results without changing them, skip `tune.py` and `train_rl.py`, which overwrite the saved settings and agents.

```bash
pip install -r requirements.txt
python -m pytest -q             # 21 tests, about 15 seconds
python scripts/tune.py          # 4 minutes on 4 cores
python scripts/train_rl.py 400  # 6 to 20 minutes
python scripts/evaluate.py      # 15 to 40 minutes
python scripts/tradeoff.py
python scripts/radar_check.py
python scripts/fetch_data.py map && python scripts/make_map.py
python scripts/plot.py
```

The site, training and radar data are already in `data/`. Only the map needs an extra download, about 6 minutes. `scripts/fetch_data.py` can download everything again except the radar series: that server keeps only the last 92 days or so, so the copy here can't be replaced. Tuned settings, trained agents and every result are in `results/`.

## Data

Downloaded from the [PacIOOS ERDDAP server](https://pae-paha.pacioos.hawaii.edu/erddap/): `roms_hiig` (2026 currents), `roms_hiig_reanalysis` (2018 to 2020 currents), `wrf_hi` (hourly wind) and `hfradar_ushi_6km` (radar currents). Both test years run from January 1 to December 20.

Data provided by PacIOOS, part of the U.S. Integrated Ocean Observing System (IOOS). Radar currents come from the NOAA IOOS Surface Currents Program. The files in `data/` are subsets I extracted. The data may be used and redistributed for free, are not intended for legal use, and carry no warranty. The providers do not endorse this project.

## License

The code is under the [MIT License](LICENSE). The files in `data/` keep their providers' terms, described above.
