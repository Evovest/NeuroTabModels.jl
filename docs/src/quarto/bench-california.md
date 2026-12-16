

# Benchmark: california

California housing (OpenML 44977): median house value of 20,640 block
groups.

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

    (task = :regression, train = 14448, eval = 3096, test = 3096, features = 8)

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
| MLP | 52167.1 | 35539.5 | 69.0 | 2.40607 | 0.0270345 | 0.218301 |
| ResNet | 52287.4 | 35130.9 | 35.0 | 4.49558 | 0.0817377 | 0.277073 |
| NeuroTree | 51407.4 | 34593.2 | 193.0 | 5.16442 | 0.0258221 | 0.349128 |
| TabM | 49216.7 | 33015.1 | 159.0 | 3.34225 | 0.0186718 | 0.276473 |
| MLPAttn | 53218.8 | 36041.0 | 29.0 | 5.82991 | 0.118978 | 0.882886 |
| NeuroTreeAttn | 53283.7 | 36493.4 | 193.0 | 9.70847 | 0.0485424 | 0.724337 |

Run on NeuroTabModels 0.6.0 (3095b8f), Julia 1.12.7, gpu, reactant,
2026-12-14 02:15.

## Learning curves

The eval metric at each round. Training stops after 20 rounds without
improvement.

![](bench-california_files/figure-commonmark/cell-9-output-1.png)
