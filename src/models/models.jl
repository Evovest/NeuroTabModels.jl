module Models

export NeuroTabModel, Architecture, uses_batch_mask, owns_embedding, MaskedModel
export MaskedBatchNorm, CarryMask, MaskSkip, GroupedDense, AttnResidual, ResidualScale
export Embeddings, EmbeddingLayer
export LinearEmbeddings, PeriodicEmbeddings, PiecewiseLinearEmbeddings
export BatchNormEmbeddings, LayerNormEmbeddings, TemporalEmbeddings, CategoricalEmbeddings, IdentityEmbedding
export AbstractNumericalEmbedding, AbstractTemporalEmbedding, AbstractCategoricalEmbedding, AbstractEmbedding
export NeuroTreeConfig, MLPConfig, MLPAttnConfig, NeuroTreeAttnConfig
export ResNetConfig, TabMConfig, MOETreeConfig, ModernNCAConfig, MaskTabConfig

using ..Losses
using Lux: Chain
using LuxCore: AbstractLuxContainerLayer
using NNlib

"""
    Architecture

Abstract type for architecture **configs** (`MLPConfig`, `ResNetConfig`, …).

A config holds hyperparameters. Calling `(config)(; ins, outsize)` instantiates
the Lux architecture: a `Chain` or other `AbstractLuxLayer`. Learners
(`NeuroTabRegressor`, `NeuroTabClassifier`) take the config, not the
instantiated layer.
"""
abstract type Architecture end

const activation_dict = Dict{Symbol,Function}(
    :relu => NNlib.relu, :gelu => NNlib.gelu, :sigmoid => NNlib.sigmoid_fast, :tanh => NNlib.tanh_fast
)

function get_activation(act::Symbol)
    haskey(activation_dict, act) ||
        error("Unknown activation: $act. Supported: $(sort(collect(keys(activation_dict))))")
    return activation_dict[act]
end

"""
    interleave_heads(μ, σ)

Combine the two heads of an `MLE_tree_split` model into rows μ₁, σ₁, μ₂, σ₂, …,
the per-target order `GaussianMLE` reads. With one target this equals `vcat(μ, σ)`.
"""
function interleave_heads(μ, σ)
    rest = Base.tail(size(μ))
    pair = vcat(reshape(μ, 1, size(μ, 1), rest...), reshape(σ, 1, size(σ, 1), rest...))
    return reshape(pair, 2 * size(μ, 1), rest...)
end

"""
    uses_batch_mask(layer) -> Bool

Whether `layer` consumes a `(x, mask)` tuple so padded group-buffer slots can be ignored
in batch-level attention. Default is `false`; architectures that mix across observations
override this.
"""
uses_batch_mask(::Any) = false
uses_batch_mask(c::Chain) = any(uses_batch_mask, c.layers)

"""
    owns_embedding(arch) -> Bool

Whether `arch` builds and runs the embedding itself, for models that also need the raw input.
Its builder then takes `embedding` (the embedding config), `features` and `x_train` instead of `ins`.
"""
owns_embedding(::Architecture) = false

"""
    MaskedModel(embed, core)

Assemble embeddings and a core backbone that may take an optional padding mask.

Embeddings still see only `x`. When the input is `(x, mask)`, this layer runs
`embed(x)` then `core((z, mask))`. Used instead of `Chain(embed, core)` when the
core mixes across observations and needs to ignore padded group-buffer slots.

Embeddings are per-observation maps, so a pad column cannot contaminate a
real column there; the mask is only required where the core reduces or mixes
across the batch (attention, `MaskedBatchNorm`). See the "Padding and masks"
design page.
"""
struct MaskedModel{E,C} <: AbstractLuxContainerLayer{(:embed, :core)}
    embed::E
    core::C
end

uses_batch_mask(::MaskedModel) = true

function (m::MaskedModel)(x::Union{AbstractArray,NamedTuple}, ps, st)
    z, st_e = m.embed(x, ps.embed, st.embed)
    y, st_c = m.core(z, ps.core, st.core)
    return y, (; embed=st_e, core=st_c)
end
function (m::MaskedModel)((x, mask)::Tuple, ps, st)
    z, st_e = m.embed(x, ps.embed, st.embed)
    y, st_c = m.core((z, mask), ps.core, st.core)
    return y, (; embed=st_e, core=st_c)
end

import ..Losses: masked_input
masked_input(::MaskedModel, xm::Tuple{Any,AbstractVector}) = xm

"""
    train_dataloader(arch, m, default, df; kwargs...)

Per-architecture hook: return the dataloader `fit` should use. Default returns
the tabular `default` unchanged; retrieval-style archs override to substitute
their own iterator (e.g. with a candidate corpus attached).

Overrides may write into `m.info` (e.g. to stash a corpus for inference).
"""
train_dataloader(::Architecture, ::Any, data, ::Any; kwargs...) = data

"""
    build_chain(arch, embed_chain; ins, outsize)

Assemble the Lux chain that `fit` will train: `MaskedModel(embed_chain, core)`
when the core consumes a batch mask, `Chain(embed_chain, core)` otherwise.
Architectures can override this when the embedding must be part of the model
itself.
"""
function build_chain(arch::Architecture, embed_chain; ins, outsize, kwargs...)
    core = arch(; ins, outsize, kwargs...)
    return uses_batch_mask(core) ? MaskedModel(embed_chain, core) : Chain(embed_chain, core)
end

"""
    infer_dataloader(chain, info, data, dev, ps, st)

Per-architecture hook: return the per-batch iterator `infer` should use.
Default returns `data` unchanged; retrieval-style archs override to wrap each
batch with extra inputs (e.g. a candidate corpus). Dispatched on
`typeof(m.chain)` so arch modules can override on their concrete model type.
"""
infer_dataloader(::Any, ::Any, data, ::Any, ::Any, ::Any; kwargs...) = data

"""
    compile_fn(::Val{backend}, f, args...) -> callable

`f` compiled for `args` on ahead-of-time backends; `f` itself elsewhere.
"""
compile_fn(::Val, f, args...) = f

"""
    eval_dataloader(chain, info, data, dev, ps, st)

Per-architecture hook: return the per-batch iterator the eval `CallBack` should
use. Default returns `data` unchanged; retrieval-style archs override to wrap
each batch's `x` with extra inputs (e.g. a candidate corpus) so that the eval
forward pass matches the training/inference signature. Dispatched on
`typeof(m.chain)`.
"""
eval_dataloader(::Any, ::Any, data, ::Any, ::Any, ::Any) = data

"""
    prepare_eval!(chain, data, ps, st)

Per-architecture hook run before each eval pass with the round's parameters.
"""
prepare_eval!(::Any, ::Any, ::Any, ::Any) = nothing

"""
    NeuroTabModel

The object containing the model and associated metadata.

# Fields

- `loss`: the loss functor used in training (`MSE()`, `Huber()`, `LogLoss()`, `MLogLoss()`, `GaussianMLE()`).
- `chain`: the underlying `Lux.Chain` neural network.
- `info`: a `Dict{Symbol,Any}` of metadata such as `:feature_names`, `:target_levels`,
  and `:device`, plus the fitted parameters (`ps`) and state (`st`).
"""
struct NeuroTabModel{L<:LossType,C}
    loss::L
    chain::C
    info::Dict{Symbol,Any}
end

import ..Layers
using ..Layers: MaskedBatchNorm, CarryMask, MaskSkip, GroupedDense, AttnResidual, ResidualScale
using ..Embeddings

include("MLP/mlp.jl")
using .MLP

include("ResNet/resnet.jl")
using .ResNet

include("NeuroTree/neurotrees.jl")
using .NeuroTrees

include("TabM/TabM.jl")
using .TabM

include("ModernNCA/modernnca.jl")
using .ModernNCA

include("MaskTab/masktab.jl")
using .MaskTab

end