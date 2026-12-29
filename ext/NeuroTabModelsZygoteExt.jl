module NeuroTabModelsZygoteExt

using ChainRulesCore: ChainRulesCore, RuleConfig, HasReverseMode, NoTangent, ZeroTangent,
    rrule_via_ad, unthunk
using Lux: AutoZygote
using MLUtils: getobs, numobs
using NeuroTabModels
using NeuroTabModels.Models.ModernNCA: ModernNCAModel, Euclidean, Cosine, _attend_train, _encode,
    _scores, _temperature, _train_targets
using Zygote

import NeuroTabModels.Fit: get_ad_backend

get_ad_backend(::Val{:zygote}) = AutoZygote()

"""
    _score_grads(m, q, k, d, dS) -> (dq, dk)

Gradients of `s = -d/T` given `dS` `(num_keys, batch)`. Euclidean: `d = sqrt(‖q-k‖² + ε)`
with ∂d/∂q = (q-k)/d, the `max(0, ·)` clamp in `_pairwise_dist` treated as inactive.
Cosine: `d = 1 − kᵀq` with ∂d/∂q = −k; the normalisation is part of `_encode`.
"""
_score_grads(m::ModernNCAModel, q, k, d, dS) = _score_grads(m.metric, m, q, k, d, dS)
function _score_grads(::Euclidean, m::ModernNCAModel, q, k, d, dS)
    G = dS ./ (d .* _temperature(m))
    return k * G .- q .* sum(G; dims=1), q * G' .- k .* sum(G; dims=2)'
end
function _score_grads(::Cosine, m::ModernNCAModel, q, k, _, dS)
    G = dS ./ _temperature(m)
    return k * G, q * G'
end

"""
    ChainRulesCore.rrule(::typeof(_attend_train), ...)

FlashAttention-style backward: the forward kept only `p` and `lse`; each key
block is recomputed, `dS = P ∘ (Yᵀ dp − D)` with `D = rowsum(p ∘ dp)`, and
candidate chunks are pulled back through the encoder one at a time.
"""
function ChainRulesCore.rrule(cfg::RuleConfig{>:HasReverseMode}, ::typeof(_attend_train),
    m::ModernNCAModel, zq, yq, cand_x, cand_y, ps, st)
    sts = Any[]
    p, st_out, lse = _attend_train(m, zq, yq, cand_x, cand_y, ps, st; sts)
    function attend_train_pullback(Δ)
        dp = unthunk(Δ[1])
        D = sum(p .* dp; dims=1)

        d, s = _scores(m, zq, zq; mask_self=true)
        dS = exp.(s .- lse) .* (_train_targets(m, yq)' * dp .- D)
        dzq = .+(_score_grads(m, zq, zq, d, dS)...)

        dps = ZeroTangent()
        for k in 1:numobs(cand_x)
            cx = getobs(cand_x, k)
            zc, enc_pb = rrule_via_ad(cfg, p_ -> first(_encode(m, cx, p_, sts[k])), ps)
            d, s = _scores(m, zq, zc)
            dS = exp.(s .- lse) .* (_train_targets(m, cand_y[:, k])' * dp .- D)
            dq, dk = _score_grads(m, zq, zc, d, dS)
            dzq = dzq .+ dq
            dps = dps + enc_pb(dk)[2]
        end
        return NoTangent(), NoTangent(), dzq, NoTangent(), NoTangent(), NoTangent(), dps, NoTangent()
    end
    return (p, st_out, lse), attend_train_pullback
end

end
