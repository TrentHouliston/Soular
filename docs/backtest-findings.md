# What the backtest says

Measured by `tools/backtest.py` replaying the model against 297 days of
five-minute production from a 27.28 kWp site at Morisset Park, NSW
(−33.119, 151.534), October 2025 to August 2026. Roughly 406,000 five-minute
samples on holdout days.

Read the harness docstring before the numbers: forecasts come from archived model
runs at honest lead times, every variant is separately re-scaled before
comparison, and DC strings are scored against modelled DC while the AC meter is
scored against modelled AC.

## The short version

1. **Shading is the whole story.** Adding shading of any kind cuts site RMSE by
    12–14% against no shading, and by 24% once weather error is removed from the
    comparison. Per array it is 19–27%. It roughly halves the typical day's
    energy error.
2. **Perez transposition does not measurably help at this roof pitch.** It is
    still the right default, for reasons below.
3. **The graded transmittance map currently loses to the hard horizon**, which
    contradicts what the analysis handoff expected. This is the finding worth
    acting on.
4. **Weather error dominates everything else.** The gap between forecast-driven
    and observation-driven runs is about 24% of RMSE. That gap is the budget for
    nowcasting, ensembles and online learning.

## Perez versus isotropic

Perez collects genuinely more plane-of-array irradiance than an isotropic sky —
measured on this site's clear-sky geometry:

| tilt | annual POA gain | residual after a fitted scalar |
| ---: | --------------: | -----------------------------: |
|   0° |           −0.0% |                          0.03% |
|  10° |           +0.9% |                          0.38% |
|  25° |           +1.9% |                          0.75% |
|  40° |           +2.7% |                          1.02% |
|  60° |           +3.7% |                          1.31% |
|  90° |           +5.0% |                          1.79% |

Almost all of the gain is a constant, and any fitted or learned efficiency
absorbs a constant. What survives calibration is the shape error in the last
column: 0.75% at this site's 25° pitch, buried under a forecast RMSE of about 8%
of capacity. The replay agrees — Perez scores within a percent of isotropic
either way, which is noise.

Perez stays the default because it costs nothing, because it is what gets
absolute kWh right for a user who never calibrates anything, and because the
advantage roughly triples on a steep or façade-mounted array. It is simply not
where accuracy comes from on a normal roof, and claiming otherwise would be
overselling it.

## The graded map versus the hard horizon

This is the surprise. The analysis handoff recommends the graded transmittance
grid over the hard horizon files, on the grounds that a porous canopy shades
partially and a step function cannot express that. The replay finds the opposite,
consistently and on both drivers:

- With forecast irradiance: hard horizon 2,155 W RMSE, graded grid 2,204 W —
    grading is **2.3% worse**.
- With observed irradiance: hard horizon 1,546 W, graded grid 1,624 W — grading
    is **5.0% worse**.
- Per array, weather removed, the hard horizon matches or beats the graded grid
    on all four.

Both had shading, both were separately re-scaled, so this is not a bias artefact.

### Why

The graded field applies substantial attenuation to sky that is demonstrably
open. Sampling both fields along the sun's actual annual track above 10°
elevation, and restricting to directions the hard horizon calls fully clear of
the skyline:

| array | mean graded T where the horizon says "lit" |
| ----- | -----------------------------------------: |
| east  |                                      0.881 |
| west  |                                      0.872 |
| north |                                      0.823 |
| south |                                      0.853 |

So in directions with nothing in the way, the graded map still removes 12–18% of
the beam. And it is not a uniform offset that a gain could soak up: taking sky at
least 20° above the skyline, 26–33% of cells sit below T = 0.95 and 14–20% below
T = 0.9, with minima around 0.52 in wide-open sky.

Renormalising does not fix it. The 98th percentile of transmittance along the sun
track is already 0.99–1.00 for every array, so the field does reach unity at its
brightest — the attenuation is spread across direction, not applied as a scale.
Position-dependent error is exactly what a scalar cannot absorb.

### It is not curtailment, and it is not clipping

Curtailment is the obvious confound: a full battery suppresses measured output,
which no forecast can predict. Sweeping the state-of-charge exclusion threshold
barely moves the result:

| exclusion threshold      | samples excluded | graded vs hard |
| ------------------------ | ---------------: | -------------: |
| SOC ≥ 100% (i.e. barely) |            5,784 |          −4.8% |
| SOC ≥ 97% (as shipped)   |            8,066 |          −5.0% |
| SOC ≥ 90%                |           11,485 |          −4.9% |
| SOC ≥ 80%                |           15,195 |          −4.8% |

Flat while the excluded count nearly triples. The direction argues against it
too: curtailment favours whichever variant predicts *less*, which is the graded
grid, so leakage would have been hiding a slightly larger gap rather than
inventing one.

Clipping was a genuine error, now fixed. An earlier run assumed a 20 kW inverter
limit. This site reaches **25.8 kW** and the distribution above 18 kW decays
smoothly with no pileup at any value, so nothing clips. A limit set too low
truncates predictions, and truncates hardest the variants that predict most,
which quietly rigs an ablation. The harness now defaults to no binding limit.

### What probably causes it

The classifier fit reports `edge_width_deg = 10.0` for all four arrays, sitting
exactly on the optimiser's upper bound. A parameter pinned at its bound is a
parameter the fit wanted to push further, and a 10° edge smears each shadow
boundary well into open sky. That is consistent with both the magnitude and the
spatial pattern above.

### What this does not mean

It does not mean the shading work was wrong — shading is the single largest
accuracy win in the whole system, and it came from that work. It means the
*classifier* output specifically has a soft-boundary artefact that costs more
than the extra fidelity buys, on this evaluation.

It is also not a clean contradiction of the original validation. That comparison
used a clear-sky irradiance model on the clearest third of holdout days, and
found grading ahead by 1–5%. This one uses archived forecasts and satellite
observations across all weather. Different driver, different population; the
honest summary is that the two methods are within a few percent of each other and
the sign depends on how you ask.

### Suggested follow-up

- Re-derive the classifier with a smaller upper bound on `edge_width_deg`, or with
    the edge width free per azimuth rather than shared.
- Try the empirical field (`transmittance_empirical.npz`) gated on sample count,
    falling back to the classifier where counts are thin — the handoff's own
    Option B, which this replay has not yet tested.
- Until then, either input is defensible. Soular reads both and does not prefer
    one in code.

## Daily energy

Day-ahead daily energy, scored against the inverter's own local-day counters,
using for each day the forecast issued most recently before that day began:

| variant                             | median APE | mean APE |
| ----------------------------------- | ---------: | -------: |
| no shading                          |      31.3% |    45.9% |
| graded shading                      |      20.2% |    40.7% |
| hard horizon                        |      20.8% |    39.6% |
| incumbent emulation                 |      21.2% |    41.5% |
| graded shading, observed irradiance |      11.9% |    33.9% |
| hard horizon, observed irradiance   |      10.2% |    31.5% |

Shading cuts the typical day's energy error by a third, 31% to 20%. The
mean stays high everywhere because a two kilowatt-hour miss on a dark winter day
is a 100% error; the median is the number that describes a normal day.

For scale, the original analysis reported site daily energy error of 19.4%
falling to 15.4% with shading, on clear days only. The 10.2% median here is
across all weather with observed irradiance, which is comfortably consistent.

## Where the remaining error is

| driver                      | site RMSE | as % of capacity |
| --------------------------- | --------: | ---------------: |
| forecast irradiance, shaded |   2,155 W |             7.9% |
| observed irradiance, shaded |   1,546 W |             5.7% |

Replacing forecast irradiance with satellite observation removes about 28% of the
RMSE. That is the ceiling on what better weather input can buy, and it is far
larger than anything left in the optics. It is the reason the next phases are
satellite nowcasting, ensemble spread and online bias correction rather than more
physics.

The residual 5.7% under observed irradiance is the floor set by everything else:
sub-pixel cloud, the 10-minute satellite cadence against five-minute production,
module-level effects the model does not represent, and the shading map's own
±25% absolute accuracy.

## Calibration: the panels and the weather, separately

The original online correction was one per-array regression on eight features:
an intercept, sun elevation, forecast clearness, its square, an annual cosine
and sine, shading transmittance and temperature. Over a year of continuous data
it calibrated well. From a cold start it did not. Installed in November with a
week of recorded history behind it, two of those days cloudy, it could not tell
a weather forecast that promised too much sun from panels that deliver too
little, and its annual terms -- constant over a week, so indistinguishable from
the intercept -- turned the shortfall into a November-specific cut. On a clear
day it then applied its floor of 0.75 to three of four arrays, and Soular came
in 29% under a day the incumbent missed by 9% in the other direction.

The two effects have different natures, so they are now measured separately.

**The panels.** Measured against the model driven by a clear sky, each array's
whole-day output on clear days is steady across the year -- every season's 90th
percentile within ±4% of the year's -- and well above what the regression
learned. It is a property of the hardware, so the shading-map builder measures it
once, from the satellite-verified clear samples it already selects, and stores it
in the map: 0.99, 0.98, 0.96 and 1.04 for east, north, south and west at the
reference site.

**The weather.** What remains between forecast and meter is the forecast's sky,
and it is biased: Open-Meteo overshoots, more for broken cloud than for clear. A
site-wide correction keyed on the forecast's clear-sky index, over a 60-day
window and pulled towards 1 by about two good days' worth of imaginary evidence
per bin, captures it.

Day-ahead, as served, on the holdout days of October 2025 to October 2026:

| correction                         | 5-minute RMSE | typical day |  mean day | energy bias |
| ---------------------------------- | ------------: | ----------: | --------: | ----------: |
| none                               |       2,147 W |       21.0% |     46.1% |      +27.5% |
| the eight-feature regression       |       2,104 W |       19.0% |     37.8% |      +15.8% |
| panel efficiency only              |       2,139 W |       20.7% |     45.5% |      +26.6% |
| **panel efficiency, then weather** |   **2,078 W** |   **18.4%** | **36.8%** |  **+13.3%** |

Panel efficiency alone barely helps, because the forecast's sky was already too
bright and an honest efficiency only adds to it. The weather correction is what
removes the bias, and it does so without having to borrow the panels' term to do
it.

From a cold start, which is what the regression got wrong, five-minute RMSE over
the first six weeks:

| start         |    none |  regression | efficiency + weather |
| ------------- | ------: | ----------: | -------------------: |
| November 2025 | 1,889 W |     1,909 W |          **1,874 W** |
| May 2026      | 1,450 W | **1,376 W** |              1,393 W |

The daily percentages in summer are inflated by curtailment -- the battery is
full most sunny afternoons, and the inverter's daily counter does not know what
it was throttled out of -- so the five-minute error, which excludes curtailed
instants, is the fairer measure there.

**Commissioning.** The record starts producing on 17 October 2025, but only the
west and south strings were connected until 24 October. Those seven days read as
the forecast promising far more sun than arrived, and they are in the tables
above. From 24 October on, the comparison of how to learn the weather
correction, each month scored with a model fitted on the others and a week's
gap either side, on uncurtailed measured energy:

| weather correction                                    | typical day |  mean day |      bias |  hourly RMSE |
| ----------------------------------------------------- | ----------: | --------: | --------: | -----------: |
| none                                                  |       12.5% |     24.3% |    +10.0% |     2,682 Wh |
| six clearness bands, fitted on the year               |       11.6% |     20.2% |     +0.3% |     2,566 Wh |
| bands plus season, sun height, lead, yesterday's miss |       11.3% |     20.6% |     +1.7% |     2,574 Wh |
| six bands over the last 60 days                       |       11.5% |     20.1% |     +0.7% |     2,571 Wh |
| **the year's bands, refined by the last 60 days**     |   **11.5%** | **19.7%** | **−0.2%** | **2,566 Wh** |

The richer model is no better: what the forecast's sky says about the error is
almost all in how clear it said the sky would be, and yesterday's miss correlates
only 0.2 with today's. The year's fit as the starting point is what ships, written
into the map by `weather-prior`, with the last 60 days on top for the season --
cloudy forecasts overshoot by a quarter in summer and barely at all in winter.

The P10/P90 band was also tried conditioned on the forecast's clearness, and on
yesterday's miss. Neither beat the flat rolling band, which over the year left
9.2% of days below P10 and 10.4% above P90 at a mean width of ×1.78; the
conditioned bands came out wider and no better placed. The ensemble's spread
does track the size of a day's miss (a correlation of 0.5 to 0.6 across three
models), but Open-Meteo archives it only from 16 August 2026, and two months
are too few to fit and check a band on. It is now being archived for that.

Two things that were tried and did not survive:

- **A live upper envelope** -- the second-best of the last thirty days' clear-sky
    ratios. Right in principle, but a cold start has only a week, and requiring
    most of a day to be uncurtailed excluded exactly the sunny days it needed:
    the battery fills by late morning in summer. Measuring once from a year of
    record avoids both.
- **Fitting the weather correction on a weaker prior.** At a fifth of the final
    prior it learned a cold start's first cloudy week as the site's climate, the
    regression's failure in a new place.

## Chronos-3 on top of the physics

[Chronos-3](https://huggingface.co/amazon/chronos-3-mini) is a pretrained forecasting
network. It was tried, with no training on this site, in several roles over 367 days from
24 November 2025, forecasting the rest of the day hour by hour. The ways of using it were
chosen on alternate weeks; these are the mean errors there for forecasts made at midnight,
on weather forecast a day before, in daylight hours that were not curtailed:

| forecast                                              | mean hourly error |
| ----------------------------------------------------- | ----------------: |
| the site's output history alone                       |           2,085 W |
| Soular                                                |           1,573 W |
| Soular plus its average miss at each hour for 28 days |           1,522 W |
| Chronos-3 given Soular's forecast                     |           1,527 W |
| Chronos-3 given only history and the weather forecast |           1,532 W |
| **Chronos-3 forecasting Soular's error**              |       **1,424 W** |

Given only the weather it matches Soular without knowing the panels or the shading. But
forecasting the error is clearly best, as it starts out right and only has to find what is
left. On the weeks not used to choose, that cut the error by 7.7% (95% range 3.6% to 12.4%).

What ships forecasts the error of the physics itself, without the weather correction in
between, which did as well and leaves nothing to store. It was replayed as Home Assistant
runs it, from hourly statistics and the weather of the time, over 396 days to 24 December
2026\. The cut in mean error against the weather correction, with its 95% range:

| day ahead | made at midnight    | made at noon         |
| --------- | ------------------- | -------------------- |
| today     | 10.3% (7.7 to 13.1) | 15.6% (11.9 to 19.3) |
| 1         | 7.9% (5.8 to 10.3)  | 8.4% (6.0 to 11.2)   |
| 2         | 4.9% (2.5 to 7.4)   | 5.2% (2.7 to 7.8)    |
| 3         | 7.4% (4.4 to 10.5)  | 7.6% (4.5 to 10.8)   |
| 4         | 5.8% (3.4 to 8.3)   | 5.5% (3.2 to 8.0)    |
| 5         | 5.1% (2.6 to 7.6)   | 5.1% (2.6 to 7.6)    |
| 6         | 3.3% (1.2 to 5.7)   | 3.4% (1.2 to 5.9)    |
| 7         | 0.7% (−2.1 to 3.7)  | 0.9% (−1.9 to 3.9)   |

So it is used for seven days; the last row is from before that limit. The last four weeks came after everything here was chosen,
and are too short to be sure of on their own: 6.4% at midnight (−2.8 to 18.7) and 12.9% at
noon (4.1 to 22.3).

It improves typical hours more than bad ones. RMSE, which large misses dominate, fell 3% at
midnight and 10% at noon for the same day, and hardly moved further ahead. Both sides use a
shading map built from much of the same year. The day-0 weather here is the latest run for
each hour, a little fresher than a live forecast has, which helps both sides alike.

### Its own P10 and P90

Chronos-3 answers with a range of outputs for every hour, so its percentiles can serve as
the band. This sets them against Soular's rolling daily band around the same forecast, over
the same 396 days. It gives the change in P10/P90 error (pinball loss, which counts both
bands that miss and bands that are too wide) and the share of outcomes below P10 and above
P90, for forecasts made at midnight:

| day ahead | hours | outside   | day totals | outside   |
| --------- | ----- | --------- | ---------- | --------- |
| today     | −18%  | 13% / 11% | −12%       | 6% / 4%   |
| 1         | −17%  | 15% / 12% | −15%       | 8% / 8%   |
| 2         | −14%  | 17% / 14% | −15%       | 10% / 10% |
| 3         | −16%  | 16% / 12% | −24%       | 8% / 7%   |
| 4         | −12%  | 16% / 16% | −15%       | 13% / 11% |
| 5         | −12%  | 16% / 17% | −19%       | 13% / 15% |
| 6         | −12%  | 16% / 18% | −16%       | 14% / 18% |

Made at noon, the gain for today was 19% for hours and 20% for the total, and about the same
as above further out. The rolling band scales whole days, so for single hours it was too
narrow: 15% to 22% fell outside on each side.

Percentiles of hours do not add up to the percentile of a day. Summed as they are, today's
band was too wide (5% and 1% outside at midnight). So a total keeps 90% of the summed
distance down to P10 and 70% of that up to P90, one pair for every day ahead. Those were
rounded from this same record, but fitted on alternate weeks and scored on the others the
gain was much the same, 14% to 23%. Learning them from the last 60 days did no better.

Soular's own P10, P50 and P90 were also tried as further inputs. They made the forecast
slightly worse, by 1.5% at midnight and 1.1% at noon.

### Without a network

Scaling the rest of the day by the last hour's miss, without a network, was also tried: it
cut the error by about 10% at noon and made it worse at nine in the morning.

## Caveats

- **Lead time is conservative.** The archive resolves runs to whole days and the
    harness rounds up, so a forecast for one hour ahead is scored using a run up to
    a day old. In production the freshest run is usually a few hours old, so the
    0–6h column is a floor rather than an estimate.
- **Ensemble spread could not be backtested at all.** Open-Meteo's ensemble
    endpoint accepts historical date ranges and returns correctly shaped responses
    full of nulls: it serves the current run, not an archive. Quantile calibration
    will have to be measured online or accumulated forward.
- **Daily energy percentage errors are inflated by dark days.** A two kilowatt-hour
    miss on a heavily overcast winter day is a 100% error. The median is reported
    alongside the mean for that reason.
- **Curtailed samples are excluded**, since a full battery is lost production no
    forecast can predict, but the exclusion rule here is state-of-charge only — the
    flat-top and export-limit rules land with the online learning work.
