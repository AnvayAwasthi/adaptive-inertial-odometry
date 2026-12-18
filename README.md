# Adaptive Inertial Odometry (DSG BYOP 2026-27)

Trying to figure out where someone walked indoors using just their phone's accelerometer and gyroscope. GPS is bad indoors so that's out.

The simple physics way (integrate acceleration twice) drifts like crazy, tens of metres in a minute or two. So instead I'm training models to guess how far the person moved in each 1 second chunk, and then adding those up to get the path. Going to compare Random Forest, XGBoost, a 1D CNN and an LSTM against some basic baselines.

## Data

Using the RIDI dataset for now. It has 94 walks, around 163 minutes and 10 km in total. The true position comes from a Google Tango device they carried along. Will add OxIOD later.

Put the data in data/ridi. The data folder is gitignored except for data/splits.json so the split stays the same.

## Code

- src/explore_ridi.py: just me looking at one walk and making the first few plots
- src/preprocessing.py: loads a walk and rotates the phone readings so up is always up, plus checks for gravity, tilt and gaps in the timestamps
- src/windowing.py: splits walks into train, val and test (whole walks only), and cuts them into 200 sample windows
- src/metrics.py: all the scoring stuff (ATE, RTE, final error etc)
- src/baselines.py: simple baselines to compare against

To run:

```
python src/preprocessing.py rv
python src/windowing.py
python src/baselines.py test
```

I'm using the phone's own orientation (rv) by default. Its idea of forward doesn't match Tango's, so I fix that once at the start of each walk. Tango's orientation (ori) is only there to compare against since a normal phone wouldn't have it.

## Results so far

All 94 walks passed the checks. Two of them have a gap in the recording but they're in train so it doesn't really matter.

Baselines on the test walks (ATE in metres, lower is better):

- Doing nothing (predict zero movement): 19.4
- Always predicting the average step: 19.2
- Double integration: 72.5
- Step counting (PDR): 6.7

So double integration is actually worse than doing nothing lol. PDR is the one to beat.

## Progress

Phase 1 is done. That's loading and cleaning the data, splitting it, cutting it into windows, the metrics and the baselines.

Next up:

- Random Forest and XGBoost
- 1D CNN and LSTM
- Compare rv vs ori on the trained models
- OxIOD
- Report
