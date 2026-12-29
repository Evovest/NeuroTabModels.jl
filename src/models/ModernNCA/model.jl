# Distance between encoded rows, chosen by `ModernNCAConfig.distance`.
struct Euclidean end
struct Cosine end

"""
    ModernNCAModel

Lux container holding the feature embedding and the backbone encoder. The
embedding lives inside the model (rather than in front of it as for other
architectures) because reference rows must go through the same pipeline as
queries.
"""
struct ModernNCAModel{E,B,M,L<:LossType} <: LuxCore.AbstractLuxContainerLayer{(:embedding, :backbone)}
    embedding::E
    backbone::B
    cfg::ModernNCAConfig
    metric::M
    outsize::Int
    loss::L
end

"""
    _backbone(cfg, ins)

Linear, then `n_blocks` × (BN, Dense(relu), Dropout, Dense), then BN.
"""
function _backbone(cfg::ModernNCAConfig, ins::Int)
    layers = Any[Dense(ins => cfg.d_embedding)]
    for _ in 1:cfg.n_blocks
        push!(layers, BatchNorm(cfg.d_embedding))
        push!(layers, Dense(cfg.d_embedding => cfg.d_block, relu))
        cfg.dropout > 0 && push!(layers, Dropout(cfg.dropout))
        push!(layers, Dense(cfg.d_block => cfg.d_embedding))
    end
    cfg.n_blocks > 0 && push!(layers, BatchNorm(cfg.d_embedding))
    return Chain(layers...)
end

function _build_model(cfg, embedding, ins, outsize, loss)
    loss isa Union{MSE,MAE,Huber,Pearson,Poisson,Tweedie,LogLoss,MLogLoss,GaussianMLE} ||
        throw(ArgumentError("ModernNCA does not support $(nameof(typeof(loss)))"))
    metric = cfg.distance === :cosine ? Cosine() : Euclidean()
    return ModernNCAModel(embedding, _backbone(cfg, ins), cfg, metric, Int(outsize), loss)
end

_temperature(m::ModernNCAModel) = max(m.cfg.temperature, m.cfg.eps)

# Chunk-major: `(rows, N)` becomes `(rows, chunk, N ÷ chunk)` plus a `(rows, N mod chunk)`
# tail, so chunk loops index with one scalar and trace to a `stablehlo.while` under Reactant.
# A NamedTuple input, as given with temporal or categorical columns, is laid out slot by slot.
function _stack(x, chunk::Int)
    n = fld(numobs(x), chunk) * chunk
    return _chunked(getobs(x, 1:n), chunk), getobs(x, (n + 1):numobs(x))
end
_stack(y::AbstractVector, chunk::Int) = _stack(reshape(y, 1, :), chunk)

_chunked(x::AbstractMatrix, chunk::Int) = reshape(x, size(x, 1), chunk, :)
_chunked(x::NamedTuple, chunk::Int) = map(v -> _chunked(v, chunk), x)

"""
    _pairwise_dist(metric, q, k, ϵ) -> Matrix

`(num_keys, batch)` distances between `q` `(d, batch)` and `k` `(d, num_keys)`.
Euclidean via ‖q‖² + ‖k‖² − 2qᵀk so the only heavy operation is one GEMM; cosine
distance `1 − kᵀq` of the unit vectors [`_encode`](@ref) produces.
"""
function _pairwise_dist(::Euclidean, q::AbstractMatrix, k::AbstractMatrix, ϵ::Float32)
    q2 = sum(abs2, q; dims=1)
    k2 = sum(abs2, k; dims=1)
    return sqrt.(max.(0.0f0, k2' .+ q2 .- 2.0f0 .* (k' * q)) .+ ϵ)
end
_pairwise_dist(::Cosine, q::AbstractMatrix, k::AbstractMatrix, ::Float32) = 1.0f0 .- k' * q

_diag_inf(i, j, d) = ifelse(i == j, typemax(typeof(d)), d)
_mask_diag(d::AbstractMatrix) =
    _diag_inf.(reshape(1:size(d, 1), :, 1), reshape(1:size(d, 2), 1, :), d)

"""
    _scores(m, q, k; mask_self=false) -> (d, s)

Distances `d` and scores `s = -d / temperature`, both `(num_keys, batch)`.
`mask_self` sends the diagonal to `-Inf` so a query cannot attend to itself
(training, where the batch is part of the key set). `d` is returned unmasked
because the backward needs it.
"""
function _scores(m::ModernNCAModel, q, k; mask_self::Bool=false)
    d = _pairwise_dist(m.metric, q, k, m.cfg.eps)
    return d, -(mask_self ? _mask_diag(d) : d) ./ _temperature(m)
end

"""
    _target_layout(loss, y)

Store targets per loss: a `(1, N)` row for regression/binary, class codes for
multiclass (a `(K, N)` one-hot is only built per chunk).
"""
_target_layout(::Union{MSE,MAE,Huber,Pearson,Poisson,Tweedie,LogLoss,GaussianMLE}, y) = reshape(y, 1, :)
_target_layout(::MLogLoss, y) = y

"""
    _targets(loss, y, outsize)

`(outsize, num_keys)` target block for a key block `y` in loss layout.
"""
_targets(::Union{MSE,MAE,Huber,Pearson,Poisson,Tweedie,LogLoss}, y, _) = y
_targets(::GaussianMLE, y, _) = vcat(y, y .^ 2)
_targets(::MLogLoss, y, n::Int) =
    ((k, c) -> ifelse(k == c, 1.0f0, 0.0f0)).(
        reshape(UInt32(1):UInt32(n), :, 1), reshape(y, 1, :))

_targets(m::ModernNCAModel, y) = _targets(m.loss, y, m.outsize)

"""
    _finalize(loss, p)

Map the weighted target average to what each loss expects: a mean (MSE), a
log-mean (Poisson), a probability (LogLoss), a class distribution (MLogLoss), or
a mean and log-scale (GaussianMLE, from the weighted mean and variance of the
targets).
"""
_finalize(::Union{MSE,MAE,Huber,Pearson}, p) = p
_finalize(::Union{Poisson,Tweedie}, p) = log.(max.(p, 1.0f-7))
_finalize(::LogLoss, p) = (p = clamp.(p, 1.0f-6, 1.0f0 - 1.0f-6); log.(p ./ (1.0f0 .- p)))
_finalize(::MLogLoss, p) = log.(clamp.(p, 1.0f-7, Inf32))
function _finalize(::GaussianMLE, p)
    μ = p[1:1, :]
    return vcat(μ, 0.5f0 .* log.(max.(p[2:2, :] .- μ .^ 2, 1.0f-6)))
end

_finalize(m::ModernNCAModel, p) = reshape(_finalize(m.loss, p), m.outsize, 1, :)

"""
    _softmax_acc(zq, outsize) -> (running_max, denominator, numerator)

Accumulator for a softmax-weighted target average, each `(·, batch)`, folded
one key block at a time.
"""
function _softmax_acc(zq, outsize::Int)
    B = size(zq, 2)
    return (fill!(similar(zq, 1, B), -Inf32), fill!(similar(zq, 1, B), 0.0f0),
        fill!(similar(zq, outsize, B), 0.0f0))
end

"""
    _softmax_fold(acc, s, yk)

Fold score block `s` `(num_keys, batch)` with key targets `yk`
`(outsize, num_keys)`. Rescales the accumulator whenever the running max moves,
so the result equals a dense softmax while only this block is live.
"""
function _softmax_fold(acc, s, yk)
    running_max, denominator, numerator = acc
    block_max = maximum(s; dims=1)
    w = exp.(s .- block_max)
    merged = max.(running_max, block_max)
    old_scale, new_scale = exp.(running_max .- merged), exp.(block_max .- merged)
    return (merged, denominator .* old_scale .+ sum(w; dims=1) .* new_scale,
        numerator .* old_scale .+ (yk * w) .* new_scale)
end

"""
    _softmax_result(acc) -> (p, lse)

Weighted target average and per-query log-sum-exp.
"""
function _softmax_result(acc)
    running_max, denominator, numerator = acc
    return numerator ./ denominator, running_max .+ log.(denominator)
end

_normalize(::Euclidean, z, ::Float32) = z
_normalize(::Cosine, z, ϵ::Float32) = z ./ sqrt.(sum(abs2, z; dims=1) .+ ϵ)

"""
    _encode(m, x, ps, st) -> (z, st)

Embedding then backbone, L2-normalised per row for the cosine metric. Returns `z`
`(d_embedding, batch)` and the new state.
"""
function _encode(m::ModernNCAModel, x, ps, st)
    x, st_embedding = m.embedding(x, ps.embedding, st.embedding)
    z, st_backbone = m.backbone(x, ps.backbone, st.backbone)
    return _normalize(m.metric, z, m.cfg.eps), (embedding=st_embedding, backbone=st_backbone)
end

"""
    _encode_all(m, (x3, xt), ps, st) -> (z3, zt)

Encode chunk-major `x` chunk by chunk into `(d_embedding, chunk, k)` plus the tail.
"""
function _encode_all(m::ModernNCAModel, (x3, xt), ps, st)
    d = m.cfg.d_embedding
    v = x3 isa NamedTuple ? first(x3) : x3
    z3 = similar(v, Float32, d, size(v, 2), size(v, 3))
    if size(z3, 3) > 0
        @trace track_numbers = false for k in 1:size(z3, 3)
            z3[:, :, k] = first(_encode(m, getobs(x3, k), ps, st))
        end
    end
    zt = numobs(xt) == 0 ? similar(z3, d, 0) : first(_encode(m, xt, ps, st))
    return z3, zt
end

"""
    Corpus(x, y, z)

The full reference set used as keys outside training: chunk-major features `x`
on device, targets `y` in loss layout, and their encoding `z`, refreshed by the
eval callback once per round and fixed during `infer`. Marked as a Functors leaf
so device moves of `(x, corpus)` batches leave the resident corpus alone.
"""
mutable struct Corpus{X,Y,Z}
    x::X
    y::Y
    z::Z
end

Functors.@leaf Corpus

function _attend_keys(m::ModernNCAModel, zq, (z3, zt), (y3, yt))
    acc = _softmax_acc(zq, m.outsize)
    if size(z3, 3) > 0
        @trace track_numbers = false for k in 1:size(z3, 3)
            acc = _softmax_fold(acc, last(_scores(m, zq, z3[:, :, k])), _targets(m, y3[:, :, k]))
        end
    end
    size(zt, 2) == 0 && return acc
    return _softmax_fold(acc, last(_scores(m, zq, zt)), _targets(m, yt))
end

"""
    (m::ModernNCAModel)((x, corpus::Corpus), ps, st)

Eval / inference forward: attend from the encoded query batch over the full
corpus, one chunk at a time.
"""
function (m::ModernNCAModel)((x, corpus)::Tuple{Any,Corpus}, ps, st)
    zq, st = _encode(m, x, ps, st)
    p, _ = _softmax_result(_attend_keys(m, zq, corpus.z, corpus.y))
    return _finalize(m, p), st
end

"""
    (m::ModernNCAModel)((x, cand_x, cand_y, y), ps, st)

Training forward: the query batch attends over `[itself (self-masked); candidates]`.
Candidates are encoded and attended per chunk inside [`_attend_train`](@ref),
which has a custom backward.
"""
function (m::ModernNCAModel)((x, cand_x, cand_y, y)::Tuple{Any,Any,Any,Any}, ps, st)
    zq, st = _encode(m, x, ps, st)
    p, st, _ = _attend_train(m, zq, vec(y), cand_x, cand_y, ps, st)
    return _finalize(m, p), st
end

_train_targets(m::ModernNCAModel, y) = _targets(m, _target_layout(m.loss, y))

"""
    _attend_train(m, zq, yq, cand_x, cand_y, ps, st; sts=nothing) -> (p, st, lse)

Online-softmax attention for training. Keys are `zq` itself (diagonal masked)
followed by `cand_x` encoded chunk by chunk with the current `ps` in train mode.
Also returns the per-query log-sum-exp; `sts`, if given, collects the layer state
captured before each chunk, which the rrule needs to recompute chunks exactly.
"""
function _attend_train(m::ModernNCAModel, zq, yq, cand_x, cand_y, ps, st; sts=nothing)
    acc = _softmax_acc(zq, m.outsize)
    acc = _softmax_fold(acc, _scores(m, zq, zq; mask_self=true)[2], _train_targets(m, yq))
    nfull = numobs(cand_x)
    if nfull > 0
        @trace track_numbers = false checkpointing = Periodic(nfull) for k in 1:nfull
            sts === nothing || push!(sts, st)
            zc, st = _encode(m, getobs(cand_x, k), ps, st)
            acc = _softmax_fold(acc, last(_scores(m, zq, zc)), _train_targets(m, cand_y[:, k]))
        end
    end
    p, lse = _softmax_result(acc)
    return p, st, lse
end
