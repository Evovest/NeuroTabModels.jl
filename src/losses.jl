module Losses

export LossType, MSE, MAE, Huber, LogLoss, MLogLoss, GaussianMLE, Tweedie, Poisson, Pearson
export masked_input

import Statistics: mean
import NNlib: logsigmoid, logsoftmax

"""
    LossType

Abstract supertype for training losses. Concrete subtypes are callable functors
compatible with Lux's training API:

```julia
loss(model, ps, st, data) -> (scalar, updated_state, NamedTuple())
```

`data` is `(x, y)`, `(x, y, w)`, or `(x, y, w, offset)`. A grouped loader passes
`x` as `(features, mask)` and always includes `w` (0 on pads). Construct from a symbol
with `LossType(:mse)` (returns `MSE()`), or use the structs directly (`MSE()`).
"""
abstract type LossType <: Function end

struct MSE <: LossType end
struct MAE <: LossType end
struct Huber <: LossType end
struct LogLoss <: LossType end
struct MLogLoss <: LossType end
struct GaussianMLE <: LossType end
struct Tweedie <: LossType end
struct Poisson <: LossType end
struct Pearson <: LossType end

LossType(loss::LossType) = loss
LossType(::Type{L}) where {L<:LossType} = L()
LossType(s::Symbol) = LossType(Val(s))
LossType(::Val{:mse}) = MSE()
LossType(::Val{:mae}) = MAE()
LossType(::Val{:huber}) = Huber()
LossType(::Val{:logloss}) = LogLoss()
LossType(::Val{:mlogloss}) = MLogLoss()
LossType(::Val{:gaussian_mle}) = GaussianMLE()
LossType(::Val{:tweedie}) = Tweedie()
LossType(::Val{:poisson}) = Poisson()
LossType(::Val{:pearson}) = Pearson()
function LossType(::Val{s}) where {s}
    error(
        "Unknown loss `:$s`. Supported: :mse, :mae, :huber, :logloss, :mlogloss, :gaussian_mle, :tweedie, :poisson, :pearson.",
    )
end

"""Number of model output channels. `MLogLoss` is the class count and is set in `fit`."""
noutputs(::LossType) = 1
noutputs(::GaussianMLE) = 2

"""Whether this loss standardises the target when `scale_target=true`."""
scales_target(::LossType) = false
scales_target(::Union{MSE,MAE,Huber,GaussianMLE,Pearson}) = true

_reshape_3d(x::AbstractVector) = reshape(x, 1, 1, :)
_reshape_3d(x::AbstractMatrix) = reshape(x, size(x, 1), 1, size(x, 2))
_reshape_3d(x::AbstractArray{T,3}) where {T} = x

# every model returns `(outsize, k, batch)`; checked by dispatch, as a type assert slows the gradient
_check_3d(pred::AbstractArray{<:Any,3}) = pred

function _forward(model, ps, st, x)
    pred, st_ = model(x, ps, st)
    return _check_3d(pred), st_
end

"""
    masked_input(model, x)

Input to pass into `model`. A grouped loader yields `x` as `(features, mask)`, with `mask`
false on padded slots; the default drops the mask. Architectures that mix across the
batch override to keep it.
"""
masked_input(::Any, x) = x
masked_input(::Any, (x, _)::Tuple{Any,AbstractVector}) = x

_model_x(model, data) = masked_input(model, data[1])

_target(data) = data[2]
_weight(data::Tuple{Any,Any}) = nothing
_weight(data::Tuple{Any,Any,Any}) = data[3]
_weight(data::Tuple{Any,Any,Any,Any}) = data[3]
_offset(data::Tuple{Any,Any}) = nothing
_offset(data::Tuple{Any,Any,Any}) = nothing
_offset(data::Tuple{Any,Any,Any,Any}) = data[4]

_apply_offset(pred, ::Nothing) = pred
_apply_offset(pred, offset) = pred .+ _reshape_3d(offset)

_reduce(loss) = mean(loss)
_reduce(loss, w) = sum(mean(loss; dims=(1, 2)) .* w) / sum(w)

_aggregate(loss, pred, y, ::Nothing) = _reduce(_pointwise(loss, pred, y))
_aggregate(loss, pred, y, w) = _reduce(_pointwise(loss, pred, y), _reshape_3d(w))

function (loss::LossType)(model, ps, st, data)
    pred, st_ = _forward(model, ps, st, _model_x(model, data))
    pred = _apply_offset(pred, _offset(data))
    return _aggregate(loss, pred, _reshape_3d(_target(data)), _weight(data)) + _aux_loss(st_), st_, NamedTuple()
end

# Training-only losses a layer reports as `aux_loss` in its state, e.g. MaskTab's reconstruction loss.
_aux_loss(_) = false
_aux_loss(st::NamedTuple) = mapreduce(_aux_loss, +, values(st); init=false) + _own_aux_loss(st)
_own_aux_loss(st::NamedTuple) = haskey(st, :aux_loss) ? sum(st.aux_loss) : false

_pointwise(::MSE, pred, y) = (pred .- y) .^ 2
_pointwise(::MAE, pred, y) = abs.(pred .- y)

# δ = 1 on the training scale (one standard deviation when `scale_target=true`).
# Quadratic inside δ, linear outside; the derivative is continuous at |r| = δ.
_huber(r, δ) = ifelse(abs(r) <= δ, (r * r) / 2, δ * (abs(r) - δ / 2))
_pointwise(::Huber, pred, y) = _huber.(pred .- y, one(eltype(pred)))
_pointwise(::LogLoss, pred, y) = (1 .- y) .* pred .- logsigmoid.(pred)

function _pointwise(::MLogLoss, pred, y)
    nclasses = size(pred, 1)
    classes = reshape(Int32(1):Int32(nclasses), :, 1, 1)
    y_idx = reshape(Int32.(y), 1, 1, :)
    lsm = logsoftmax(pred; dims=1)
    return -sum(ifelse.(classes .== y_idx, lsm, zero(eltype(lsm))); dims=1)
end

function _pointwise(::Tweedie, pred, y)
    rho = eltype(pred)(1.5)
    ep = exp.(pred)
    2 .* (y .^ (2 - rho) / (1 - rho) / (2 - rho) .- y .* ep .^ (1 - rho) / (1 - rho) .+ ep .^ (2 - rho) / (2 - rho))
end

# Poisson deviance with a log link: `η` is the log-mean. `y log y` is taken as 0 at `y = 0`.
_poisson_dev(η, y) = 2 * (y * log(max(y, oftype(y, 1e-30))) - y * η + exp(η) - y)

_pointwise(::Poisson, pred, y) = _poisson_dev.(pred, y)

# Rows interleave per target: μ₁, log-σ₁, μ₂, log-σ₂, …
function _pointwise(::GaussianMLE, pred, y)
    μ = pred[1:2:end, :, :]
    σ = pred[2:2:end, :, :]
    σ .+ (y .- μ) .^ 2 ./ (2 .* max.(eltype(σ)(2e-7), exp.(2 .* σ)))
end

# Mean correlation over targets, one per row.
function _pearson_mean(p, y, w)
    p, y = reshape(p, size(p, 1), :), reshape(y, size(y, 1), :)
    # normalised first so a single row has an exact zero gradient; mat-vec as broadcast sums are slow
    w = vec(w) ./ sum(w)
    dp = p .- p * w
    dy = y .- y * w
    cov = (dp .* dy) * w
    p_var = dp .^ 2 * w
    y_var = dy .^ 2 * w
    # A flat group (constant predictions or target, or a single row) scores 0. The floor keeps
    # sqrt off 0, so the gradient there stays finite and points along the target.
    ϵ = eltype(p)(1e-14)
    return mean(cov ./ (sqrt.(max.(p_var, ϵ)) .* sqrt.(max.(y_var, ϵ))))
end

_aggregate(l::Pearson, pred, y, ::Nothing) = _aggregate(l, pred, y, one.(view(pred, 1, 1, :)))
_aggregate(::Pearson, pred, y, w) = -_pearson_mean(mean(pred; dims=2), y, w)

end
