module Fit

export fit, fit_iter!

using ..Data
using ..Learners
using ..Models
using ..Losses
using ..Metrics
using ..Infer: reduce_pred, _get_device
import ..Losses: noutputs, scales_target

import Random: Xoshiro, default_rng
import Statistics: mean, std
import MLJModelInterface: fit
import Optimisers: OptimiserChain, WeightDecay, NAdam, Adam
using Lux
using Lux: cpu_device

using DataFrames
using CategoricalArrays

get_ad_backend(backend::Symbol) = get_ad_backend(Val(backend))
get_ad_backend(::Val{:reactant}) = get_ad_backend(Val(:enzyme))
function get_ad_backend(::Val{b}) where {b}
    error(
        "Unsupported or unloaded `backend=:$b`. Supported: [:enzyme, :zygote, :reactant]. " *
            "`:enzyme` and `:reactant` require `using Enzyme`, `:zygote` requires `using Zygote`.",
    )
end

include("callback.jl")
using .CallBacks

function init(
    config::LearnerTypes,
    df::AbstractDataFrame;
    feature_names,
    target_name,
    weight_name=nothing,
    offset_name=nothing,
    group_name=nothing,
)
    feature_names = Symbol.(feature_names)
    targets = Symbol.(vcat(target_name))
    T = length(targets)
    target_name = T == 1 ? only(targets) : targets
    weight_name = isnothing(weight_name) ? nothing : Symbol(weight_name)
    offset_name = isnothing(offset_name) ? nothing : Symbol.(offset_name)
    group_name = isnothing(group_name) ? nothing : Symbol(group_name)

    dev = _get_device(config.backend, config.device; gpuID=config.gpuID)
    batchsize = config.batchsize
    loss = LossType(config.loss)
    hasproperty(config.arch, :MLE_tree_split) && config.arch.MLE_tree_split && !(loss isa GaussianMLE) &&
        error("`MLE_tree_split` requires `loss=:gaussian_mle`.")
    T > 1 && (loss isa MLogLoss || config.arch isa ModernNCAConfig) &&
        error("Multiple targets are not supported with `loss=:mlogloss` or `ModernNCAConfig`.")
    allunique(targets) || error("`target_name` has duplicate names.")
    for t in targets
        t in feature_names && error("Target `$t` is also listed in `feature_names`.")
        any(v -> ismissing(v) || (v isa AbstractFloat && isnan(v)), df[!, t]) &&
            error("Target `$t` has missing or NaN values.")
        T > 1 && !(nonmissingtype(eltype(df[!, t])) <: Real) &&
            error("Target `$t` must be numeric to fit several targets, got eltype $(eltype(df[!, t])).")
    end
    outsize = noutputs(loss) * T
    target_levels = nothing
    target_isordered = false

    if loss isa MLogLoss
        eltype(df[!, target_name]) <: CategoricalValue || error("Target `$target_name` must be `<: CategoricalValue`")
        target_levels = CategoricalArrays.levels(df[!, target_name])
        target_isordered = isordered(df[!, target_name])
        outsize = length(target_levels)
    end
    offset_name isa AbstractVector && length(offset_name) ∉ (1, outsize) &&
        error("`offset_name` has $(length(offset_name)) columns, expected 1 or $outsize.")

    scalers = nothing
    if hasproperty(config, :scale_target) && config.scale_target && scales_target(loss)
        y = Matrix(df[!, targets])
        scalers = (mu=vec(mean(y; dims=1)), sigma=vec(std(y; dims=1)))
        for (t, s) in zip(targets, scalers.sigma)
            iszero(s) && error("Target `$t` is constant and cannot be scaled; drop it or set `scale_target=false`.")
        end
        T == 1 && (scalers = map(only, scalers))
    end

    embed_config = config.embedding_config
    if isnothing(embed_config.cat)
        auto = filter(f -> nonmissingtype(eltype(df[!, f])) <: CategoricalValue, feature_names)
        isempty(auto) ||
            (embed_config = EmbeddingLayer(embed_config.num, embed_config.temp, CategoricalEmbeddings(; features=auto)))
    end
    cat_features = isnothing(embed_config.cat) ? Symbol[] : embed_config.cat.features
    temp_feature = isnothing(embed_config.temp) ? nothing : embed_config.temp.feature
    for f in setdiff(feature_names, cat_features)
        any(v -> ismissing(v) || isnan(v), df[!, f]) || continue
        f == temp_feature && error("Temporal feature `$f` has missing values, which are not supported.")
        hasproperty(embed_config.num, :missing_token) && embed_config.num.missing_token ||
            error("Feature `$f` has missing values, which need a numerical embedding with `missing_token=true`.")
    end
    cat_levels = Dict{Symbol,Vector}(f => CategoricalArrays.levels(df[!, f]) for f in cat_features)
    features = Models.Embeddings.embedding_inputs(embed_config, feature_names, cat_levels)

    # one rng drives both parameter init and batch order, so `seed` makes a fit reproducible;
    # the loader only draws from it once iteration starts, after `Lux.setup` below
    rng = Xoshiro(config.seed)
    dfg = isnothing(group_name) ? df : groupby(df, group_name; sort=true)
    data = get_df_loader_train(
        dfg; feature_names=features, target_name, weight_name, offset_name, scalers, batchsize, rng
    ) |> dev

    # Build chain: optional embeddings + architecture backbone
    needs_x = Models.Embeddings.needs_x_train(embed_config) || owns_embedding(config.arch)
    x_train = needs_x ? feature_matrix(df, features) : nothing
    if owns_embedding(config.arch)
        embed_chain = NoOpLayer()
        core_chain = config.arch(; outsize, features, embedding=embed_config, x_train)
    else
        embed_chain = Models.Embeddings.build_embedding_chain(embed_config, features; x_train)
        ins = Models.Embeddings.embedding_width(embed_chain, feature_matrix(first(df, 1), features), default_rng())
        core_chain = config.arch(; ins, outsize, loss)
    end
    chain = if uses_batch_mask(core_chain)
        MaskedModel(embed_chain, core_chain)
    else
        Chain(embed_chain, core_chain)
    end

    info = Dict(
        :nrounds => 0,
        :feature_names => feature_names,
        :target_name => target_name,
        :weight_name => weight_name,
        :offset_name => offset_name,
        :group_name => group_name,
        :features => features,
        :target_levels => target_levels,
        :target_isordered => target_isordered,
        :scalers => scalers,
        :backend => config.backend,
        :device => config.device,
        :gpuID => config.gpuID,
    )
    m = NeuroTabModel(loss, chain, info)

    ps, st = Lux.setup(rng, m.chain) |> dev
    data = Models.train_dataloader(
        config.arch, m, data, df; feature_names, target_name, loss, scalers, batchsize, dev, rng
    )
    opt = OptimiserChain(NAdam(config.lr), WeightDecay(config.wd))
    ts = Training.TrainState(m.chain, ps, st, opt)

    return m,
    Dict(
        :data => data,
        :train_state => ts,
        :scalers => scalers,
        :ad_backend => get_ad_backend(config.backend),
    )
end

"""
    fit(
        config::LearnerTypes,
        dtrain;
        feature_names,
        target_name,
        weight_name=nothing,
        offset_name=nothing,
        group_name=nothing,
        eval_group_name=group_name,
        deval=nothing,
        print_every_n=9999,
        verbosity=1,
    )

Training function of NeuroTabModels' internal API.

# Arguments

- `config::LearnerTypes`: The configuration object defining the model architecture, loss, and training hyperparameters.
- `dtrain`: The training data. Must be `<:AbstractDataFrame`.

# Keyword arguments

- `feature_names`: Required. A `Vector{Symbol}` or `Vector{String}` of the feature names to use.
- `target_name`: Required. A `Symbol` or `String`, or a vector of them for multiple targets.
  Predictions are then `(nobs, T)`, or `(nobs, 2T)` for `:gaussian_mle` (μ₁, σ₁, μ₂, σ₂, …).
  Not supported with `:mlogloss` or `ModernNCAConfig`.
- `weight_name=nothing`: Optional. A `Symbol` or `String` indicating the sample weights column.
  With `group_name`, weights must be non-negative and finite, and they act within each group: each step
  is normalised by its group's own weight sum.
- `offset_name=nothing`: Optional. One offset column added to every output, or a vector with one
  column per output, in prediction order (for `:gaussian_mle`, μ₁, σ₁, μ₂, σ₂, … on the log-σ scale).
- `group_name=nothing`: Optional. Column used to group training data in the dataloader.
- `eval_group_name=group_name`: Optional. Column used to group evaluation data when computing metrics.
  Defaults to `group_name`. Set independently to compute groupby eval metrics while training on the
  regular (ungrouped) dataloader.
- `deval=nothing`: Optional. Evaluation data (`<:AbstractDataFrame`) for tracking metrics and early stopping.
  The returned model is the one from the round with the best eval metric.
- `print_every_n=9999`: Integer. Logs training progress to the console every `N` epochs.
- `verbosity=1`: Integer. Controls the logging level (`0` for silent, `>0` for info).

Metric, early stopping, and device (`device`, `gpuID`) are taken from `config`, not from `fit` kwargs.
"""
function fit(
    config::LearnerTypes,
    dtrain;
    feature_names,
    target_name,
    weight_name=nothing,
    offset_name=nothing,
    group_name=nothing,
    eval_group_name=group_name,
    deval=nothing,
    print_every_n=9999,
    verbosity=1,
)
    m, cache = init(config, dtrain; feature_names, target_name, weight_name, offset_name, group_name)
    m.info[:eval_group_name] = isnothing(eval_group_name) ? nothing : Symbol(eval_group_name)
    target_name = m.info[:target_name]

    logger = nothing
    if !isnothing(deval)
        cb = CallBack(
            config, deval, cache, m; feature_names, target_name, weight_name, offset_name, eval_group_name
        )
        logger = init_logger(config)
        cb(logger, 0, cache[:train_state])
        _sync_params_to_model!(m, cache)
        (verbosity > 0) && @info "Init training" metric = logger[:metrics][end]
    else
        (verbosity > 0) && @info "Init training"
    end

    while m.info[:nrounds] < config.nrounds
        fit_iter!(m, cache)
        iter = m.info[:nrounds]
        if !isnothing(logger)
            cb(logger, iter, cache[:train_state])
            logger[:best_iter] == iter && _sync_params_to_model!(m, cache)
            if verbosity > 0 && iter % print_every_n == 0
                @info "iter $iter" metric = logger[:metrics][:metric][end]
            end
            (logger[:iter_since_best] >= logger[:early_stopping_rounds]) && break
        else
            (verbosity > 0 && iter % print_every_n == 0) && @info "iter $iter"
        end
    end
    isnothing(logger) && _sync_params_to_model!(m, cache)
    m.info[:logger] = logger
    return m
end

function _sync_params_to_model!(m, cache)
    ts = cache[:train_state]
    cdev = cpu_device()
    # `cpu_device` hands back CPU arrays as they are, and training updates them in place
    m.info[:ps] = deepcopy(cdev(ts.parameters))
    m.info[:st] = deepcopy(cdev(Lux.testmode(ts.states)))
end

function _single_train_step!(device::Symbol, ad_backend, lux_loss, d, ts)
    _single_train_step!(Val(device), ad_backend, lux_loss, d, ts)
end
function _single_train_step!(::Val{D}, ad_backend, lux_loss, d, ts) where {D}
    Training.single_train_step!(ad_backend, lux_loss, d, ts)
end

function fit_iter!(m, cache)
    ts = cache[:train_state]
    ad_backend = cache[:ad_backend]
    for d in cache[:data]
        _, loss, _, ts = _single_train_step!(m.info[:backend], ad_backend, m.loss, d, ts)
    end
    # Reactant device buffers are released by Julia finalizers. Since `ConcreteRArray`s
    # are tiny host objects, Julia's GC is not triggered by device memory pressure and
    # dead buffers accumulate in the fixed-size XLA pool until it is exhausted (OOM).
    # GC to forces finalization and returns the buffers to the pool.
    m.info[:backend] == :reactant && GC.gc(false)
    cache[:train_state] = ts
    m.info[:nrounds] += 1
    return nothing
end

end