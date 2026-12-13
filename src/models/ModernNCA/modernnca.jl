module ModernNCA

export ModernNCAConfig

import ..Models
import ..Models: Architecture, NeuroTabModel
import ..Losses: LossType, MSE, MAE, Huber, LogLoss, MLogLoss, GaussianMLE
import ...Data: feature_matrix

using Lux
using Lux: Functors
using ReactantCore: @trace, Periodic
using LuxCore
using NNlib: relu
using Random: randperm, AbstractRNG
using StatsBase: sample
using DataFrames: AbstractDataFrame
using CategoricalArrays

"""
    ModernNCAConfig(; d_embedding=128, n_blocks=2, d_block=256,
                     dropout=0.1, temperature=1.0, sample_rate=0.5,
                     distance=:euclidean, corpus_chunk_size=2048, eps=1f-8)

Hyperparameters for ModernNCA. Pass as the `arch` argument to `NeuroTabRegressor`
or `NeuroTabClassifier`.

# Arguments
- `d_embedding`: encoder output dimension.
- `n_blocks`, `d_block`: number and hidden width of MLP blocks after the linear layer.
- `dropout`: dropout rate inside each block; skipped when `<= 0`.
- `temperature`: softmax temperature on negative pairwise distances.
- `distance`: `:euclidean` (the paper's default) or `:cosine`, which L2-normalises the
  encoder output and scores by cosine distance. Cosine scores span `[-2/T, 0]`, so
  `temperature` must be retuned with it (TALENT searches 1e-5 to 1).
- `sample_rate`: fraction of the batch complement sampled as candidates per
  training step (Stochastic Neighborhood Sampling). `1.0` uses the full complement.
- `corpus_chunk_size`: keys encoded and attended per chunk, in training and
  inference. This is the memory knob.
- `eps`: numerical floor under `sqrt` and as a `temperature` lower bound.
"""
struct ModernNCAConfig <: Architecture
    d_embedding::Int
    n_blocks::Int
    d_block::Int
    dropout::Float32
    temperature::Float32
    sample_rate::Float32
    distance::Symbol
    corpus_chunk_size::Int
    eps::Float32
end

function ModernNCAConfig(;
    d_embedding::Int=128, n_blocks::Int=2, d_block::Int=256,
    dropout::Real=0.1, temperature::Real=1.0, sample_rate::Real=0.5,
    distance::Symbol=:euclidean, corpus_chunk_size::Int=2048, eps::Real=1.0f-8,
)
    corpus_chunk_size > 0 || throw(ArgumentError("corpus_chunk_size must be positive"))
    distance in (:euclidean, :cosine) ||
        throw(ArgumentError("distance must be :euclidean or :cosine (got :$distance)"))
    return ModernNCAConfig(d_embedding, n_blocks, d_block, Float32(dropout),
        Float32(temperature), Float32(sample_rate), distance, corpus_chunk_size, Float32(eps))
end

include("model.jl")

"""
    (cfg::ModernNCAConfig)(; ins, outsize, loss=MSE)

Build a `ModernNCAModel` with a `NoOpLayer` embedding. Prefer
`Models.build_chain` so the real feature embedding lives inside the model.

# Arguments
- `ins`: number of input features after embedding (or raw features if `NoOpLayer`).
- `outsize`: output size (`1` for MSE/MAE/Huber/LogLoss, `2` for GaussianMLE, `K` for MLogLoss).
- `loss`: `MSE`, `MAE`, `Huber`, `LogLoss`, `MLogLoss`, or `GaussianMLE`.
"""
(cfg::ModernNCAConfig)(; ins, outsize, loss::LossType=MSE(), kwargs...) =
    _build_model(cfg, NoOpLayer(), ins, outsize, loss)

"""
    Models.build_chain(cfg::ModernNCAConfig, embedding; ins, outsize, loss)

Build `ModernNCAModel` with `embedding` inside the Lux container so query and
corpus rows share one encoder.

# Arguments
- `cfg`: ModernNCA config.
- `embedding`: feature-embedding layer.
- `ins`: embedding output dimension (encoder input size).
- `outsize`: output size (`1` for MSE/MAE/Huber/LogLoss, `2` for GaussianMLE, `K` for MLogLoss).
- `loss`: `MSE`, `MAE`, `Huber`, `LogLoss`, `MLogLoss`, or `GaussianMLE`.
"""
Models.build_chain(cfg::ModernNCAConfig, embedding; ins, outsize, loss, kwargs...) =
    _build_model(cfg, embedding, ins, outsize, loss)

"""
    ModernNCALoader

Training iterator yielding `((x, cand_x, cand_y, y), y)`. Query rows follow a
shuffled epoch permutation; `n_cand` candidates are resampled every step from
the complement of the query batch and delivered chunk-major: `cand_x`
`(ins, chunk, n_cand ÷ chunk)`, `cand_y` `(chunk, n_cand ÷ chunk)`.

# Arguments
- `full_x`: feature matrix `(ins, N)`.
- `full_y`: encoded targets of length `N`.
- `batchsize`: query rows per step.
- `n_cand`: candidate rows sampled from the batch complement; a multiple of `chunk`.
- `chunk`: `corpus_chunk_size`.
- `rng`: sampler for the epoch permutation and candidate indices.
- `corpus_dev`: where `full_x`/`full_y` live; index vectors are moved there.
- `batch_dev`: moves each gathered batch to the training device.
"""
struct ModernNCALoader{X,Y,R<:AbstractRNG,DC,DB}
    full_x::X
    full_y::Y
    batchsize::Int
    n_cand::Int
    chunk::Int
    rng::R
    corpus_dev::DC
    batch_dev::DB
end

function _gather(l::ModernNCALoader, idx)
    idx = l.corpus_dev(idx)
    return l.full_x[:, idx], l.full_y[idx]
end

Base.length(l::ModernNCALoader) = fld(size(l.full_x, 2), l.batchsize)

"""
    Base.iterate(l::ModernNCALoader, state=nothing)

One training step. `state = (perm, start)`. Candidates are drawn from `perm`
outside the window `start:stop` with an index skip, so the complement is never
materialised.

# Arguments
- `l`: loader.
- `state`: `(perm, start)` after the first call; `nothing` starts a new epoch.
"""
function Base.iterate(l::ModernNCALoader, state=nothing)
    n = size(l.full_x, 2)
    perm, start = state === nothing ? (randperm(l.rng, n), 1) : state
    stop = start + l.batchsize - 1
    stop > n && return nothing

    x, y = _gather(l, perm[start:stop])

    if l.n_cand > 0
        js = sample(l.rng, 1:(n - l.batchsize), l.n_cand; replace=false)
        cand_x, cand_y = _gather(l, perm[@. ifelse(js < start, js, js + l.batchsize)])
    else
        cand_x, cand_y = similar(l.full_x, size(l.full_x, 1), 0), similar(l.full_y, 0)
    end
    k = l.n_cand ÷ l.chunk
    cand_x, cand_y = reshape(cand_x, size(cand_x, 1), l.chunk, k), reshape(cand_y, l.chunk, k)
    x, cand_x, cand_y, y = l.batch_dev((x, cand_x, cand_y, y))
    return ((x, cand_x, cand_y, y), y), (perm, stop + 1)
end

"""
    build_corpus(df, features, target_name, loss, scalers) -> (full_x, full_y)

Feature matrix `(ins, N)` as `Float32` and encoded targets.

# Arguments
- `df`: training data frame.
- `features`: feature layout from `m.info[:features]`.
- `target_name`: target column.
- `loss`: `MSE`, `MAE`, `Huber`, `LogLoss`, `MLogLoss`, or `GaussianMLE`.
- `scalers`: target mean/std for MSE/MAE/Huber/GaussianMLE, or `nothing`.
"""
function build_corpus(df::AbstractDataFrame, features, target_name,
    loss::LossType, scalers)
    full_x = feature_matrix(df, features)
    return full_x, _encode_targets(df, target_name, loss, scalers)
end

"""
    _encode_targets(df, target_name, loss, scalers)

MLogLoss: 1-based `UInt32` codes. LogLoss: `Float32` in `{0, 1}`.
MSE/MAE/Huber/GaussianMLE: `Float32`, scaled.
"""
_encode_targets(df, target_name, ::MLogLoss, _) =
    UInt32.(CategoricalArrays.levelcode.(df[!, target_name]))

function _encode_targets(df, target_name, ::LogLoss, _)
    col = df[!, target_name]
    eltype(col) <: CategoricalValue || return Float32.(col)
    length(CategoricalArrays.levels(col)) == 2 ||
        error("For `loss=:logloss`, target must have exactly 2 classes.")
    return Float32.(CategoricalArrays.levelcode.(col) .- 1)
end

function _encode_targets(df, target_name, ::Union{MSE,MAE,Huber,GaussianMLE}, scalers)
    y = Float32.(df[!, target_name])
    isnothing(scalers) || (y .= (y .- scalers.mu) ./ scalers.sigma)
    return y
end

"""
    Models.train_dataloader(cfg::ModernNCAConfig, ...)

Build `ModernNCALoader` and stash the raw corpus on `m.info[:nca_ref]`.
`n_cand = floor(sample_rate × (N − batchsize))`, rounded down to a multiple of
the chunk `min(n_cand, corpus_chunk_size)`. `sample_rate ≥ 1` uses the full
complement; `batchsize == N` gives `n_cand = 0`. Backends: `:zygote` and `:reactant`. Weights, offsets,
group padding, and multiple targets are rejected.

# Arguments
- `cfg`: ModernNCA config.
- `m`: fitted model wrapper.
- `df`: training data frame.
- `target_name`
- `loss`
- `scalers`
- `batchsize`
- `dev`: device
- `rng`
"""
function Models.train_dataloader(cfg::ModernNCAConfig, m::NeuroTabModel, ::Any, df;
    target_name, loss, scalers, batchsize, dev, rng,
    weight_name=nothing, offset_name=nothing, group_name=nothing, backend=:zygote, kwargs...)
    backend in (:zygote, :reactant) ||
        throw(ArgumentError("ModernNCA training supports :zygote or :reactant (got $backend)"))
    for (val, name) in
        ((weight_name, :weight_name), (offset_name, :offset_name), (group_name, :group_name))
        isnothing(val) || throw(ArgumentError("ModernNCA does not support `$name`"))
    end
    target_name isa Symbol || throw(ArgumentError("ModernNCA does not support multiple targets"))
    cx, cy = build_corpus(df, m.info[:features], target_name, loss, scalers)
    m.info[:nca_ref] = (cx=cx, cy=cy)
    n = size(cx, 2)
    batchsize = min(batchsize, n)
    pool = n - batchsize
    n_cand = pool == 0 ? 0 :
             cfg.sample_rate >= 1.0f0 ? pool :
             max(Int(floor(cfg.sample_rate * pool)), 1)
    chunk = clamp(n_cand, 1, cfg.corpus_chunk_size)
    n_cand = n_cand ÷ chunk * chunk
    # Reactant compiles every eager `getindex` on a device array, so gather on the host there.
    corpus_dev, batch_dev = dev isa Lux.ReactantDevice ? (identity, dev) : (dev, identity)
    return ModernNCALoader(corpus_dev(cx), corpus_dev(cy), batchsize, n_cand,
        chunk, rng, corpus_dev, batch_dev)
end

function _corpus(m::ModernNCAModel, info, dev, ps, st, backend)
    ref, chunk = info[:nca_ref], m.cfg.corpus_chunk_size
    x, y = dev(_stack(ref.cx, chunk)), dev(_stack(_target_layout(m.loss, ref.cy), chunk))
    encode = Models.compile_fn(Val(backend), _encode_all, m, x, ps, st)
    return Corpus(x, y, encode(m, x, ps, st)), encode
end

struct CorpusBatches{D,C,E}
    data::D
    corpus::C
    encode::E
end

Base.length(b::CorpusBatches) = length(b.data)

function Base.iterate(b::CorpusBatches, state...)
    next = iterate(b.data, state...)
    next === nothing && return nothing
    d, s = next
    return ((d[1], b.corpus), Base.tail(d)...), s
end

"""
    Models.eval_dataloader(m::ModernNCAModel, info, data, dev, ps, st)

Attach a [`Corpus`](@ref) to every eval batch `(x, y, ...)`; the encoding
refreshes per round through `Models.prepare_eval!`.

# Arguments
- `m`: ModernNCA model.
- `info`: fit metadata; must contain `:nca_ref` and `:backend`.
- `data`: default eval iterator of `(x, y, ...)`.
- `dev`: device.
- `ps`, `st`: parameters and states for the initial encoding.
"""
function Models.eval_dataloader(m::ModernNCAModel, info, data, dev, ps, st)
    corpus, encode = _corpus(m, info, dev, ps, st, info[:backend])
    return CorpusBatches(data, corpus, encode)
end

function Models.prepare_eval!(m::ModernNCAModel, b::CorpusBatches, ps, st)
    b.corpus.z = b.encode(m, b.corpus.x, ps, st)
    return nothing
end

"""
    Models.infer_dataloader(m::ModernNCAModel, info, data, dev, ps, st)

Attach a [`Corpus`](@ref) encoded once here to every inference batch. With
`grouped=true`, preserve each batch's row mask.

# Arguments
- `m`: ModernNCA model.
- `info`: fit metadata; must contain `:nca_ref`.
- `data`: default inference iterator.
- `dev`: device.
- `ps`, `st`: parameters and (test-mode) states used to encode the corpus.
- `backend`: AD backend; `:reactant` compiles the corpus encoding.
- `grouped`: if `true`, keep each batch's row mask.
"""
function Models.infer_dataloader(m::ModernNCAModel, info, data, dev, ps, st;
    backend=:zygote, grouped::Bool=false)
    corpus, _ = _corpus(m, info, dev, ps, st, backend)
    return grouped ?
           Iterators.map(d -> ((d[1], corpus), d[2]), data) :
           Iterators.map(x -> (x, corpus), data)
end

end
