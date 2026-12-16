

# Benchmark: zurich

Zurich public transport delays (OpenML 45034): delay of 5.5M stops, from
weather and time of day.

This report fits each architecture on the same data with the same
settings, then scores it on a held-out test set. Running it adds its
results to `quarto/benchmarks/results.csv`, which feeds the [benchmark
summary](bench-summary.md).

## Data

The data is split 70/15/15 into train, eval and test sets. Features are
standardised with the train mean and std. The eval set drives early
stopping, and the test set is only used for the final scores.

``` julia
data = load_benchmark(dataset)
(; spec, dtrain, deval, dtest, feature_names, target_name, offset_name) = data
(; task=spec.task, train=nrow(dtrain), eval=nrow(deval), test=nrow(dtest), features=length(feature_names))
```

    [ Info: Downloading dataset 45034.

    (task = :regression, train = 3825902, eval = 819836, test = 819837, features = 8)

## Models

Each architecture is close to its defaults, and training uses the
package defaults (learning rate, loss for the task) apart from the
number of rounds, the batch size and early stopping.

``` julia
archs = [
    "MLP" => MLPConfig(; hidden_size=64, stack_size=2),
    "ResNet" => ResNetConfig(; hidden_size=64, stack_size=2),
    "NeuroTree" => NeuroTreeConfig(; k=8, depth=4, ntrees=32),
    "TabM" => TabMConfig(; k=8, d_block=128, n_blocks=2),
    "MLPAttn" => MLPAttnConfig(; hidden_size=64, stack_size=2),
    "NeuroTreeAttn" => NeuroTreeAttnConfig(; hidden_size=8, depth=4, ntrees=32),
]
settings = (; nrounds=spec.nrounds, batchsize=spec.batchsize, early_stopping_rounds=20, device, backend)
```

## Training

Each model is fitted once for one round first, so the timings below
leave out compilation.

``` julia
models, rows = Dict{String,Any}(), DataFrame()
info = run_info()
for (name, arch) in archs
    config = learner(spec.task, arch; settings...)
    warmup = learner(spec.task, arch; settings..., nrounds=1)
    NeuroTabModels.fit(warmup, dtrain; feature_names, target_name, offset_name, deval, verbosity=0)

    train_time = @elapsed m = NeuroTabModels.fit(config, dtrain; feature_names, target_name, offset_name, deval, verbosity=0)
    m(dtest)
    predict_time = @elapsed p = m(dtest)
    # predictions leave the offset out; it is a log exposure, so it turns the predicted rates into counts
    isnothing(offset_name) || (p = p .* exp.(dtest[!, offset_name]))
    models[name] = m

    metrics = vcat(
        test_metrics(spec.task, p, dtest[!, target_name]),
        [
            "best_iter" => m.info[:logger][:best_iter],
            "train_time" => train_time,
            # early stopping sets the number of rounds, so speed is compared per round
            "time_per_round" => train_time / max(m.info[:logger][:nrounds], 1),
            "predict_time" => predict_time,
        ],
    )
    for (metric, value) in metrics
        push!(rows, (; info..., device, backend, dataset, model=name, metric, value=Float64(value)))
    end
end
record_results(rows)
```

## Results

Test-set scores, and training (in total and per round) and prediction
times in seconds.

| **model** | **rmse** | **mae** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 3.05269 | 2.57008 | 47.0 | 36.1605 | 0.723211 | 0.397736 |
| ResNet | 3.04906 | 2.54923 | 50.0 | 52.2639 | 1.04528 | 0.599805 |
| NeuroTree | 3.05092 | 2.55488 | 41.0 | 335.637 | 6.71274 | 18.4633 |
| TabM | 3.06282 | 2.5752 | 45.0 | 107.817 | 2.15634 | 2.35318 |
| MLPAttn | 3.04927 | 2.56078 | 49.0 | 770.294 | 15.4059 | 15.1737 |
| NeuroTreeAttn | 3.05441 | 2.56735 | 50.0 | 1417.07 | 28.3414 | 32.1676 |

Run on NeuroTabModels 0.6.0 (3095b8f), Julia 1.12.7, gpu, reactant,
2026-12-14 03:05.

## Learning curves

The eval metric at each round. Training stops after 20 rounds without
improvement.

![](bench-zurich_files/figure-commonmark/cell-9-output-1.png)
