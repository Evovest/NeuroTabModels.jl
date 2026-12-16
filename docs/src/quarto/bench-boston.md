

# Benchmark: boston

Boston housing (OpenML 531): median home value of 506 Boston census
tracts.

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

    (task = :regression, train = 354, eval = 76, test = 76, features = 13)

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
| MLP | 4.53591 | 2.6817 | 47.0 | 1.8108 | 0.0270268 | 0.124608 |
| ResNet | 4.23644 | 2.2183 | 68.0 | 4.04125 | 0.0459233 | 0.150729 |
| NeuroTree | 3.78077 | 2.29117 | 323.0 | 1.82516 | 0.00532117 | 0.166473 |
| TabM | 4.13704 | 2.35385 | 131.0 | 2.17776 | 0.0144222 | 0.147494 |
| MLPAttn | 5.02771 | 2.71832 | 39.0 | 4.72353 | 0.0800598 | 0.395173 |
| NeuroTreeAttn | 5.48788 | 3.04829 | 19.0 | 2.18875 | 0.0561217 | 0.275463 |

Run on NeuroTabModels 0.6.0 (3095b8f), Julia 1.12.7, gpu, reactant,
2026-12-14 01:54.

## Learning curves

The eval metric at each round. Training stops after 20 rounds without
improvement.

![](bench-boston_files/figure-commonmark/cell-9-output-1.png)
