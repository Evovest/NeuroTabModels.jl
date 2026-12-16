

# Benchmark: fremtpl

freMTPL2freq (OpenML 41214): claim counts of 678k French motor insurance
policies, with the log exposure as offset.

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

    [ Info: Downloading dataset 41214.

    (task = :count, train = 474609, eval = 101702, test = 101702, features = 5)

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

| **model** | **deviance** | **total_ratio** | **best_iter** | **train_time** | **time_per_round** | **predict_time** |
|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.312216 | 0.984761 | 87.0 | 16.7312 | 0.167312 | 0.264956 |
| ResNet | 0.312081 | 0.974626 | 57.0 | 21.1867 | 0.275152 | 0.330764 |
| NeuroTree | 0.31117 | 1.03411 | 72.0 | 58.0847 | 0.631355 | 2.50701 |
| TabM | 0.311959 | 0.998059 | 39.0 | 18.2737 | 0.309723 | 0.564553 |
| MLPAttn | 0.312811 | 0.998444 | 70.0 | 87.5447 | 0.972719 | 2.66645 |
| NeuroTreeAttn | 0.310676 | 1.00168 | 89.0 | 103.849 | 1.03849 | 4.51746 |

Run on NeuroTabModels 0.6.0 (3095b8f), Julia 1.12.7, gpu, reactant,
2026-12-14 02:30.

## Learning curves

The eval metric at each round. Training stops after 20 rounds without
improvement.

![](bench-fremtpl_files/figure-commonmark/cell-9-output-1.png)
