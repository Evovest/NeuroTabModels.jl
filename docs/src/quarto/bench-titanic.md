

# Benchmark: titanic

Titanic (OpenML 40945): survival of 1,309 passengers.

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

    (task = :binary, train = 916, eval = 196, test = 197, features = 7)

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

| **model** | **logloss** | **accuracy** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.375931 | 0.86802 | 4.0 | 1.80122 | 0.0750508 | 0.126071 |
| ResNet | 0.376293 | 0.852792 | 5.0 | 3.55681 | 0.142272 | 0.149024 |
| NeuroTree | 0.372713 | 0.873096 | 62.0 | 2.10035 | 0.025614 | 0.191519 |
| TabM | 0.377563 | 0.862944 | 10.0 | 2.05617 | 0.0685391 | 0.15562 |
| MLPAttn | 0.399864 | 0.857868 | 3.0 | 4.86142 | 0.211366 | 0.419619 |
| NeuroTreeAttn | 0.367507 | 0.837563 | 37.0 | 1.58816 | 0.0278625 | 0.269984 |

Run on NeuroTabModels 0.6.0 (3095b8f), Julia 1.12.7, gpu, reactant,
2026-12-14 02:01.

## Learning curves

The eval metric at each round. Training stops after 20 rounds without
improvement.

![](bench-titanic_files/figure-commonmark/cell-9-output-1.png)
