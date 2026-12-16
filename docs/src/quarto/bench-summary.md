# Benchmarks


Each dataset has a report that fits MLP, ResNet, NeuroTree, TabM and the
attention models MLPAttn and NeuroTreeAttn with fixed settings and
scores them on a held-out test set. Every report run adds its scores to
`quarto/benchmarks/results.csv`, tagged with the NeuroTabModels version
and git commit.

This page shows, for each dataset, the test scores and timings of the
latest version, with the change from the previous version in brackets. A
version run more than once counts with its latest run. Timings leave out
compilation but depend on the machine, so runs are meant to be made on
the same one.

To add a run, render the reports with
`julia --project=quarto quarto/benchmarks/run.jl` followed by the
datasets. Add a dataset as a new entry in `DATASETS` in
`quarto/benchmarks/benchmarks.jl`.

## boston

[Report](bench-boston.md). Boston housing (OpenML 531): median home
value of 506 Boston census tracts.

Version 0.6.0 on gpu with reactant, change from 0.5.0 in brackets.

| **model** | **rmse** | **mae** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 4.536 (-0.7%) | 2.682 (+1.6%) | 47 (+0.0%) | 1.811 (+0.3%) | 0.02703 (+0.3%) | 0.1246 (+15.2%) |
| ResNet | 4.236 (-3.9%) | 2.218 (-11.1%) | 68 (+119.4%) | 4.041 (+24.9%) | 0.04592 (-27.6%) | 0.1507 (+10.8%) |
| NeuroTree | 3.781 (-6.1%) | 2.291 (-2.7%) | 323 (+60.7%) | 1.825 (-13.3%) | 0.005321 (-44.2%) | 0.1665 (-51.1%) |
| TabM | 4.137 (+6.8%) | 2.354 (-1.9%) | 131 (+197.7%) | 2.178 (+7.6%) | 0.01442 (-54.4%) | 0.1475 (+4.3%) |
| MLPAttn | 5.028 | 2.718 | 39 | 4.724 | 0.08006 | 0.3952 |
| NeuroTreeAttn | 5.488 | 3.048 | 19 | 2.189 | 0.05612 | 0.2755 |

## california

[Report](bench-california.md). California housing (OpenML 44977): median
house value of 20,640 block groups.

Version 0.6.0 on gpu with reactant, change from 0.5.0 in brackets.

| **model** | **rmse** | **mae** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 52170.0 (-0.9%) | 35540.0 (-4.3%) | 69 (-17.9%) | 2.406 (+0.8%) | 0.02703 (+17.8%) | 0.2183 (+5.6%) |
| ResNet | 52290.0 (-0.9%) | 35130.0 (-1.4%) | 35 (+40.0%) | 4.496 (+22.6%) | 0.08174 (+0.3%) | 0.2771 (+1.4%) |
| NeuroTree | 51410.0 (-0.6%) | 34590.0 (-2.0%) | 193 (+0.0%) | 5.164 (-4.9%) | 0.02582 (-4.9%) | 0.3491 (-51.2%) |
| TabM | 49220.0 (+0.2%) | 33020.0 (-1.6%) | 159 (+0.0%) | 3.342 (-31.4%) | 0.01867 (-31.4%) | 0.2765 (-2.9%) |
| MLPAttn | 53220.0 | 36040.0 | 29 | 5.83 | 0.119 | 0.8829 |
| NeuroTreeAttn | 53280.0 | 36490.0 | 193 | 9.708 | 0.04854 | 0.7243 |

## fremtpl

[Report](bench-fremtpl.md). freMTPL2freq (OpenML 41214): claim counts of
678k French motor insurance policies, with the log exposure as offset.

Version 0.6.0 on gpu with reactant.

| **model** | **deviance** | **total_ratio** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.3122 | 0.9848 | 87 | 16.73 | 0.1673 | 0.265 |
| ResNet | 0.3121 | 0.9746 | 57 | 21.19 | 0.2752 | 0.3308 |
| NeuroTree | 0.3112 | 1.034 | 72 | 58.08 | 0.6314 | 2.507 |
| TabM | 0.312 | 0.9981 | 39 | 18.27 | 0.3097 | 0.5646 |
| MLPAttn | 0.3128 | 0.9984 | 70 | 87.54 | 0.9727 | 2.666 |
| NeuroTreeAttn | 0.3107 | 1.002 | 89 | 103.8 | 1.038 | 4.517 |

## higgs

[Report](bench-higgs.md). Higgs (OpenML 23512): signal vs background for
98k collision events.

Version 0.6.0 on gpu with reactant, change from 0.5.0 in brackets.

| **model** | **logloss** | **accuracy** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.5385 (-2.9%) | 0.7253 (+1.6%) | 13 (+18.2%) | 2.802 (+5.2%) | 0.08492 (-1.1%) | 0.2455 (+14.7%) |
| ResNet | 0.5424 (-8.8%) | 0.7265 (+2.7%) | 10 (+66.7%) | 4.807 (+2.3%) | 0.1602 (-11.3%) | 0.2932 (+0.7%) |
| NeuroTree | 0.5214 (-0.8%) | 0.7358 (-0.1%) | 45 (+0.0%) | 7.162 (-13.0%) | 0.1102 (-13.0%) | 0.6455 (-37.4%) |
| TabM | 0.5122 (-0.2%) | 0.743 (-0.3%) | 96 (+0.0%) | 5.559 (-22.0%) | 0.05559 (-22.0%) | 0.3369 (+1.0%) |
| MLPAttn | 0.5408 | 0.7207 | 9 | 8.132 | 0.2804 | 1.194 |
| NeuroTreeAttn | 0.5265 | 0.7344 | 70 | 15.97 | 0.1774 | 1.228 |

## iris

[Report](bench-iris.md). Iris (OpenML 61): species of 150 flowers, 3
classes.

Version 0.6.0 on gpu with reactant, change from 0.5.0 in brackets.

| **model** | **mlogloss** | **accuracy** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.05197 (-61.1%) | 1 (+4.5%) | 11 (+0.0%) | 1.812 (-0.9%) | 0.05844 (-0.9%) | 0.1925 (+5.2%) |
| ResNet | 0.05797 (-66.5%) | 1 (+4.5%) | 10 (+0.0%) | 3.367 (+0.9%) | 0.1122 (+0.9%) | 0.2199 (+5.0%) |
| NeuroTree | 0.03353 (+25.4%) | 1 (+0.0%) | 285 (+0.0%) | 1.863 (+7.9%) | 0.006109 (+7.9%) | 0.1578 (-33.6%) |
| TabM | 0.05491 (+69.6%) | 0.9565 (+0.0%) | 117 (-23.0%) | 2.47 (+1.1%) | 0.01803 (+26.9%) | 0.1703 (-1.5%) |
| MLPAttn | 0.1055 | 0.9565 | 12 | 5.065 | 0.1583 | 0.4873 |
| NeuroTreeAttn | 0.07965 | 0.9565 | 22 | 1.658 | 0.03948 | 0.2898 |

## nyc_taxi

[Report](bench-nyc_taxi.md). NYC green taxi, December 2016 (OpenML
44143): tip amount of 582k trips.

Version 0.6.0 on gpu with reactant.

| **model** | **rmse** | **mae** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.3954 | 0.2552 | 71 | 11.84 | 0.1301 | 0.2562 |
| ResNet | 0.3913 | 0.2459 | 57 | 17.11 | 0.2221 | 0.3326 |
| NeuroTree | 0.3932 | 0.254 | 98 | 53.9 | 0.539 | 2.184 |
| TabM | 0.397 | 0.2615 | 66 | 21.27 | 0.2473 | 0.5161 |
| MLPAttn | 0.3907 | 0.2422 | 99 | 81.89 | 0.8189 | 2.438 |
| NeuroTreeAttn | 0.396 | 0.2582 | 99 | 88.84 | 0.8884 | 4.067 |

## titanic

[Report](bench-titanic.md). Titanic (OpenML 40945): survival of 1,309
passengers.

Version 0.6.0 on gpu with reactant, change from 0.5.0 in brackets.

| **model** | **logloss** | **accuracy** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.3759 (+2.0%) | 0.868 (+2.4%) | 4 (+0.0%) | 1.801 (-1.1%) | 0.07505 (-1.1%) | 0.1261 (+11.5%) |
| ResNet | 0.3763 (-4.1%) | 0.8528 (+1.2%) | 5 (-16.7%) | 3.557 (+5.1%) | 0.1423 (+9.3%) | 0.149 (+6.2%) |
| NeuroTree | 0.3727 (+0.5%) | 0.8731 (+2.4%) | 62 (+0.0%) | 2.1 (+0.0%) | 0.02561 (+0.0%) | 0.1915 (-44.5%) |
| TabM | 0.3776 (-8.2%) | 0.8629 (+4.9%) | 10 (-37.5%) | 2.056 (-0.6%) | 0.06854 (+19.2%) | 0.1556 (+8.8%) |
| MLPAttn | 0.3999 | 0.8579 | 3 | 4.861 | 0.2114 | 0.4196 |
| NeuroTreeAttn | 0.3675 | 0.8376 | 37 | 1.588 | 0.02786 | 0.27 |

## year

[Report](bench-year.md). YearPredictionMSD (OpenML 44027): release year
of 515k songs from 90 audio features.

Version 0.6.0 on gpu with reactant.

| **model** | **rmse** | **mae** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 8.621 | 5.91 | 12 | 7.279 | 0.2275 | 0.3463 |
| ResNet | 8.6 | 5.931 | 9 | 9.766 | 0.3368 | 0.3741 |
| NeuroTree | 8.38 | 5.773 | 79 | 51.9 | 0.5243 | 2.245 |
| TabM | 8.581 | 5.934 | 92 | 25.16 | 0.2516 | 0.5726 |
| MLPAttn | 8.619 | 5.879 | 9 | 24.45 | 0.8432 | 2.354 |
| NeuroTreeAttn | 8.496 | 5.843 | 99 | 83.54 | 0.8354 | 3.878 |

## zurich

[Report](bench-zurich.md). Zurich public transport delays (OpenML
45034): delay of 5.5M stops, from weather and time of day.

Version 0.6.0 on gpu with reactant.

| **model** | **rmse** | **mae** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 3.053 | 2.57 | 47 | 36.16 | 0.7232 | 0.3977 |
| ResNet | 3.049 | 2.549 | 50 | 52.26 | 1.045 | 0.5998 |
| NeuroTree | 3.051 | 2.555 | 41 | 335.6 | 6.713 | 18.46 |
| TabM | 3.063 | 2.575 | 45 | 107.8 | 2.156 | 2.353 |
| MLPAttn | 3.049 | 2.561 | 49 | 770.3 | 15.41 | 15.17 |
| NeuroTreeAttn | 3.054 | 2.567 | 50 | 1417.0 | 28.34 | 32.17 |
