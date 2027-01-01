module MaskTab

export MaskTabConfig

using Lux
using LuxCore
using NNlib: gelu, softmax, logsoftmax, batched_mul, batched_transpose
using Random: AbstractRNG, rand!
using Statistics: mean, std

import ..Models: Architecture, owns_embedding
import ...Embeddings: build_embedding_chain, _embed_affine_init, _missing_flag, _observed
import ...Embeddings: _MissingTokens, _CategoricalEmbeddings

"""
    MaskTabConfig(; kwargs...)

Configuration for a Transformer over per-feature tokens trained with masked reconstruction
alongside the task loss.

Tokens come from the embedding layer, so missing values take its `[MISS]` vectors
(`missing_token=true` for numerical features). Numerical and categorical features need the same
`d_embedding`, divisible by `nheads`. Temporal embeddings are not supported.

# Arguments
- `stack_size::Int`: Number of Transformer blocks (default `2`).
- `nheads::Int`: Number of attention heads (default `4`).
- `dropout::Float64`: Dropout in the Transformer blocks (default `0.0`).
- `mask_rate::Float64`: Masking rate of a row without missing values (default `0.3`).
- `mask_alpha::Float64`: How fast the masking rate falls with a row's missing ratio (default `1.0`).
- `recon_weight::Float64`: Weight of the reconstruction loss against the task loss, in `[0, 1)` (default `0.5`).
- `shared_weight::Float64`: Weight of the shared expert's reconstruction loss (default `1.0`).
- `routed_weight::Float64`: Weight of the routed experts' reconstruction loss (default `1.0`).
- `n_experts::Int`: Number of routed experts in the reconstruction head (default `4`).
- `top_k::Int`: Routed experts each token uses (default `2`).
"""
struct MaskTabConfig <: Architecture
    stack_size::Int
    nheads::Int
    dropout::Float64
    mask_rate::Float32
    mask_alpha::Float32
    recon_weight::Float32
    shared_weight::Float32
    routed_weight::Float32
    n_experts::Int
    top_k::Int
end

function MaskTabConfig(; kwargs...)
    args = Dict{Symbol,Any}(
        :stack_size => 2,
        :nheads => 4,
        :dropout => 0.0,
        :mask_rate => 0.3,
        :mask_alpha => 1.0,
        :recon_weight => 0.5,
        :shared_weight => 1.0,
        :routed_weight => 1.0,
        :n_experts => 4,
        :top_k => 2,
    )

    args_ignored = setdiff(keys(kwargs), keys(args))
    length(args_ignored) > 0 &&
        @warn "Following $(length(args_ignored)) provided arguments will be ignored: $(join(args_ignored, ", "))."

    args_default = setdiff(keys(args), keys(kwargs))
    length(args_default) > 0 &&
        @info "Following $(length(args_default)) arguments set to default: $(join(args_default, ", "))."

    for arg in intersect(keys(args), keys(kwargs))
        args[arg] = kwargs[arg]
    end

    1 <= args[:top_k] <= args[:n_experts] ||
        throw(ArgumentError("top_k=$(args[:top_k]) must be in 1:n_experts=$(args[:n_experts])"))
    0 <= args[:recon_weight] < 1 || throw(ArgumentError("recon_weight=$(args[:recon_weight]) must be in [0, 1)"))

    return MaskTabConfig(
        args[:stack_size],
        args[:nheads],
        args[:dropout],
        Float32(args[:mask_rate]),
        Float32(args[:mask_alpha]),
        Float32(args[:recon_weight]),
        Float32(args[:shared_weight]),
        Float32(args[:routed_weight]),
        args[:n_experts],
        args[:top_k],
    )
end

owns_embedding(::MaskTabConfig) = true

# Feature names plus embedded values, with `[MASK]` where `masked` is set.
struct FeatureTokens <: LuxCore.AbstractLuxLayer
    nfeats::Int
    d::Int
end

function LuxCore.initialparameters(rng::AbstractRNG, l::FeatureTokens)
    return (; name=_embed_affine_init(rng, l.d, l.nfeats), mask_token=_embed_affine_init(rng, l.d))
end

function (l::FeatureTokens)((values, masked)::Tuple, ps, st)
    return ps.name .+ values .+ masked .* (ps.mask_token .- values), st
end

# Cross-entropy of categorical level codes, scoring `h` against a learned vector per level.
struct LevelScores <: LuxCore.AbstractLuxLayer
    cardinalities::Vector{Int}
    d::Int
end

function LuxCore.initialparameters(rng::AbstractRNG, l::LevelScores)
    return (; levels=_embed_affine_init(rng, l.d, maximum(l.cardinalities), length(l.cardinalities)))
end

# features have different cardinalities, so levels are padded to the largest one
function LuxCore.initialstates(::AbstractRNG, l::LevelScores)
    kmax = maximum(l.cardinalities)
    pad = reshape(Float32[c <= k ? 0 : -1.0f9 for c in 1:kmax, k in l.cardinalities], kmax, 1, :)
    return (; pad, code=reshape(Int32.(1:kmax), :, 1, 1))
end

_pick(code, target, l) = ifelse(code == target, l, zero(l))

function (l::LevelScores)((h, target)::Tuple, ps, st)
    logits = batched_mul(batched_transpose(ps.levels), permutedims(h, (1, 3, 2)))
    logp = logsoftmax(logits .+ st.pad; dims=1)
    return permutedims(-sum(_pick.(st.code, target, logp); dims=1), (1, 3, 2)), st
end

struct MaskTabModel{M,T,N,E,H,S,R,G,SC,RC,L,Z} <: LuxCore.AbstractLuxContainerLayer{
    (:embedding, :tokens, :norm, :encoder, :head, :shared, :routed, :gate, :shared_cat, :routed_cat, :levels)
}
    embedding::M
    tokens::T
    norm::N
    encoder::E
    head::H
    shared::S
    routed::R
    gate::G
    shared_cat::SC
    routed_cat::RC
    levels::L
    target_scale::Z
    mask_rate::Float32
    mask_alpha::Float32
    recon_weight::Float32
    shared_weight::Float32
    routed_weight::Float32
    top_k::Int
end

_layers(m::MaskTabModel) = (;
    m.embedding, m.tokens, m.norm, m.encoder, m.head, m.shared, m.routed, m.gate, m.shared_cat, m.routed_cat, m.levels,
)

# `[MASK]` and every `[MISS]` start from the same vector, so what the encoder learns from masked
# values carries over to missing ones
function LuxCore.initialparameters(rng::AbstractRNG, m::MaskTabModel)
    ps = map(l -> LuxCore.initialparameters(rng, l), _layers(m))
    _init_missing!(m.embedding, ps.embedding, ps.tokens.mask_token)
    return ps
end

_init_missing!(l, ps, token) = nothing
_init_missing!(l::Union{Chain,Parallel}, ps, token) =
    foreach(k -> _init_missing!(l.layers[k], ps[k], token), keys(l.layers))
_init_missing!(::_MissingTokens, ps, token) = ps.token .= token
# a categorical feature's first row is its code 0
_init_missing!(l::_CategoricalEmbeddings, ps, token) = ps.table.weight[:, l.offsets] .= token

function LuxCore.initialstates(rng::AbstractRNG, m::MaskTabModel)
    children = map(l -> LuxCore.initialstates(rng, l), _layers(m))
    return (;
        children...,
        m.target_scale,
        rng=LuxCore.replicate(rng),
        eta_max=zeros(Float32, 1, 1, 1),
        aux_loss=zeros(Float32, 1, 1, 1),
        training=Val(true),
    )
end

_token_norm(d::Int) = LayerNorm((d, 1); dims=1)

# Pre-norm Transformer block, written out because nested `SkipConnection`s break Enzyme.
struct TransformerBlock{N,A,D,F} <: LuxCore.AbstractLuxContainerLayer{(:attn_norm, :attn, :attn_drop, :ff)}
    attn_norm::N
    attn::A
    attn_drop::D
    ff::F
end

function TransformerBlock(d::Int, nheads::Int, dropout::Float64)
    ff = Chain(_token_norm(d), Dense(d => 2d, gelu), Dropout(dropout), Dense(2d => d))
    return TransformerBlock(_token_norm(d), MultiHeadAttention(d; nheads), Dropout(dropout), ff)
end

function (b::TransformerBlock)(x, ps, st)
    h, st_n = b.attn_norm(x, ps.attn_norm, st.attn_norm)
    (a, _), st_a = b.attn(h, ps.attn, st.attn)
    a, st_d = b.attn_drop(a, ps.attn_drop, st.attn_drop)
    x = x .+ a
    f, st_f = b.ff(x, ps.ff, st.ff)
    return x .+ f, (; attn_norm=st_n, attn=st_a, attn_drop=st_d, ff=st_f)
end

"""
    (config::MaskTabConfig)(; outsize, features, embedding, x_train)

Build a MaskTab Lux model from `config`. Output shape is `(outsize, 2, batch)` in training and
`(outsize, 1, batch)` in test mode.

# Arguments
- `outsize::Int`: Number of output units.
- `features`: Input layout from `embedding_inputs`.
- `embedding::EmbeddingLayer`: Embedding config. The model runs the embedding itself, as it also needs the raw input.
- `x_train`: Training input, to standardize the numerical reconstruction targets.
"""
function (config::MaskTabConfig)(; outsize, features, embedding, x_train, kwargs...)
    kinds = features isa NamedTuple ? features : (; num=features)
    haskey(kinds, :temp) && throw(ArgumentError("MaskTab does not support temporal embeddings"))
    hasproperty(embedding.num, :d_embedding) || throw(ArgumentError(
        "MaskTab needs a numerical embedding with `d_embedding`, such as `LinearEmbeddings(; missing_token=true)`",
    ))
    d = embedding.num.d_embedding
    isnothing(embedding.cat) || embedding.cat.d_embedding == d || throw(ArgumentError(
        "categorical d_embedding=$(embedding.cat.d_embedding) must match the numerical d_embedding=$d",
    ))
    d % config.nheads == 0 || throw(ArgumentError("d_embedding=$d must be divisible by nheads=$(config.nheads)"))
    cardinalities = Int[length(levels) for (_, levels) in get(kinds, :cat, ())]
    nfeats = length(get(kinds, :num, ())) + length(cardinalities)

    e = config.n_experts
    has_cat = !isempty(cardinalities)
    blocks = [TransformerBlock(d, config.nheads, config.dropout) for _ in 1:config.stack_size]
    return MaskTabModel(
        build_embedding_chain(embedding, features; x_train),
        FeatureTokens(nfeats, d),
        _token_norm(d),
        Chain(blocks..., _token_norm(d)),
        Dense(d => outsize),
        Dense(d => 1),
        Dense(d => e),
        Dense(d => e; use_bias=false),
        has_cat ? Dense(d => d) : NoOpLayer(),
        has_cat ? Dense(d => d * e) : NoOpLayer(),
        has_cat ? LevelScores(cardinalities, d) : NoOpLayer(),
        _target_scale(first(_split(x_train))),
        config.mask_rate,
        config.mask_alpha,
        config.recon_weight,
        config.shared_weight,
        config.routed_weight,
        config.top_k,
    )
end

_mask_flag(u, rate, miss) = ifelse(u < rate, one(miss) - miss, zero(miss))
_below(s, t) = ifelse(s < t, s, -one(s))
_keep(s, t) = ifelse(s < t, zero(s), s)
_unseen(code) = ifelse(iszero(code), 1.0f0, 0.0f0)

_split(x::AbstractMatrix) = (x, nothing)
_split(x::NamedTuple) = (get(x, :num, nothing), get(x, :cat, nothing))

_flags(f, ::Nothing) = nothing
_flags(f, x) = reshape(f.(x), 1, size(x)...)

_join(a, b) = cat(a, b; dims=Val(2))
_join(a, ::Nothing) = a
_join(::Nothing, b) = b

_twin(clean, masked) = cat(clean, masked; dims=Val(3))

function _predict(m::MaskTabModel, hidden, k::Int, ps, st)
    pooled = dropdims(mean(hidden; dims=2); dims=2)
    y, _ = m.head(pooled, ps.head, st.head)
    return permutedims(reshape(y, size(y, 1), :, k), (1, 3, 2))
end

# softmax scores lie in [0, 1], so -1 excludes the ones already taken
function _topk(scores, k::Int)
    t = maximum(scores; dims=1)
    for _ in 2:k
        t = maximum(_below.(scores, t); dims=1)
    end
    return _keep.(scores, t)
end

_target_scale(::Nothing) = nothing
function _target_scale(x::AbstractMatrix)
    observed = [filter(!isnan, r) for r in eachrow(x)]
    mu = Float32[isempty(o) ? 0 : mean(o) for o in observed]
    sigma = Float32[length(o) > 1 ? max(std(o), 1.0f-6) : 1 for o in observed]
    return (; mu=reshape(mu, 1, :, 1), sigma=reshape(sigma, 1, :, 1))
end

# numerical tokens come first, as in the embedding layer
_num_recon(m::MaskTabModel, hidden, gates, ::Nothing, ps, st) = nothing
function _num_recon(m::MaskTabModel, hidden, gates, x, ps, st)
    n = 1:size(x, 1)
    hidden, gates = hidden[:, n, :], gates[:, n, :]
    target = (_flags(_observed, x) .- st.target_scale.mu) ./ st.target_scale.sigma
    shared, _ = m.shared(hidden, ps.shared, st.shared)
    experts, _ = m.routed(hidden, ps.routed, st.routed)
    routed = sum(gates .* experts; dims=1)
    return m.shared_weight .* abs2.(shared .- target) .+ m.routed_weight .* abs2.(routed .- target)
end

_cat_recon(m::MaskTabModel, hidden, gates, ::Nothing, ps, st) = nothing
function _cat_recon(m::MaskTabModel, hidden, gates, codes, ps, st)
    n = (size(hidden, 2) - size(codes, 1) + 1):size(hidden, 2)
    hidden, gates = hidden[:, n, :], gates[:, n, :]
    target = reshape(permutedims(codes), 1, size(codes, 2), :)
    shared, _ = m.shared_cat(hidden, ps.shared_cat, st.shared_cat)
    experts, _ = m.routed_cat(hidden, ps.routed_cat, st.routed_cat)
    experts = reshape(experts, size(hidden, 1), :, size(hidden, 2), size(hidden, 3))
    routed = dropdims(sum(reshape(gates, 1, size(gates)...) .* experts; dims=2); dims=2)
    loss_shared, _ = m.levels((shared, target), ps.levels, st.levels)
    loss_routed, _ = m.levels((routed, target), ps.levels, st.levels)
    return m.shared_weight .* loss_shared .+ m.routed_weight .* loss_routed
end

function _recon_loss(m::MaskTabModel, hidden, x, masked, ps, st)
    scores, _ = m.gate(hidden, ps.gate, st.gate)
    gates = _topk(softmax(scores; dims=1), m.top_k)
    num, codes = _split(x)
    err = _join(_num_recon(m, hidden, gates, num, ps, st), _cat_recon(m, hidden, gates, codes, ps, st))
    # averaged over masked cells, so its size doesn't grow with the number of features
    return sum(masked .* err; dims=(1, 2, 3)) ./ max.(sum(masked; dims=(1, 2, 3)), one(eltype(masked)))
end

(m::MaskTabModel)(x, ps, st) = _forward(m, x, ps, st, st.training)

# categorical code 0 is a missing or unseen level
function _embed(m::MaskTabModel, x, ps, st)
    embedded, st_emb = m.embedding(x, ps.embedding, st.embedding)
    num, codes = _split(x)
    miss = _join(_flags(_missing_flag, num), _flags(_unseen, codes))
    return reshape(embedded, :, size(miss, 2), size(embedded, 2)), miss, st_emb
end

function _sample_mask(m::MaskTabModel, miss, st)
    miss_ratio = mean(miss; dims=2)
    eta_max = max.(st.eta_max, maximum(miss_ratio; dims=3))
    T = eltype(miss_ratio)
    rate = m.mask_rate .* (one(T) .- miss_ratio ./ max.(eta_max, eps(T))) .^ m.mask_alpha
    rng = LuxCore.replicate(st.rng)
    return _mask_flag.(rand!(rng, similar(miss)), rate, miss), rng, eta_max
end

function _encode(m::MaskTabModel, values, masked, ps, st)
    tokens, _ = m.tokens((values, masked), ps.tokens, st.tokens)
    normed, st_norm = m.norm(tokens, ps.norm, st.norm)
    hidden, st_enc = m.encoder(normed, ps.encoder, st.encoder)
    return hidden, st_norm, st_enc
end

function _forward(m::MaskTabModel, x, ps, st, ::Val{false})
    values, miss, st_emb = _embed(m, x, ps, st)
    hidden, st_norm, st_enc = _encode(m, values, zero(miss), ps, st)
    st = merge(st, (; embedding=st_emb, norm=st_norm, encoder=st_enc, aux_loss=zero(st.aux_loss)))
    return _predict(m, hidden, 1, ps, st), st
end

function _forward(m::MaskTabModel, x, ps, st, ::Val{true})
    values, miss, st_emb = _embed(m, x, ps, st)
    masked, rng, eta_max = _sample_mask(m, miss, st)
    # clean and masked copies share one encoder pass
    hidden, st_norm, st_enc = _encode(m, _twin(values, values), _twin(zero(masked), masked), ps, st)
    y = _predict(m, hidden, 2, ps, st)
    recon = _recon_loss(m, hidden[:, :, (size(masked, 3) + 1):end], x, masked, ps, st)
    # added to the task loss at weight 1; the 1 / (1 - recon_weight) scale doesn't change Adam's updates
    aux_loss = m.recon_weight / (1 - m.recon_weight) .* recon
    return y, merge(st, (; embedding=st_emb, norm=st_norm, encoder=st_enc, rng, eta_max, aux_loss))
end

end
