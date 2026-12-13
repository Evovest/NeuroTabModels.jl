modernnca = NeuroTabModels.Models.ModernNCA

# Dense reference: full softmax over all keys, no chunking.
function dense_nca(model, zq, (z3, zt), y; mask_self=false)
    zk = hcat(reshape(z3, size(z3, 1), :), zt)
    _, s = modernnca._scores(model, zq, zk; mask_self)
    α = exp.(s .- maximum(s; dims=1))
    α = α ./ sum(α; dims=1)
    return modernnca._finalize(model, modernnca._train_targets(model, y) * α)
end

@testset "ModernNCA integration" begin
    rng = Xoshiro(123)
    x = randn(rng, Float32, 40, 4)
    df = DataFrame(x, :auto)
    df.y = x[:, 1] .- 0.5f0 .* x[:, 2]
    df.c = Float32.(rand(rng, 0:5, 40))
    dtrain, deval = df[1:32, :], df[33:end, :]
    features = names(df, r"x")

    # n_blocks=1 puts BatchNorm under tracing; chunk=7 gives multi-chunk loops and a corpus tail.
    for backend in (:zygote, :reactant), distance in (:euclidean, :cosine)
        arch = NeuroTabModels.ModernNCAConfig(; d_embedding=8, n_blocks=1, d_block=8, dropout=0.0,
            sample_rate=0.5, distance, corpus_chunk_size=7)
        learner = NeuroTabRegressor(arch;
            embedding_config=NeuroTabModels.LinearEmbeddings(; d_embedding=2),
            nrounds=5, early_stopping_rounds=5, batchsize=16,
            scale_target=false, backend, device=:cpu)
        model = NeuroTabModels.fit(
            learner, dtrain;
            feature_names=features, target_name=:y, deval, verbosity=0)

        @test size(model.info[:nca_ref].cx, 2) == nrow(dtrain)
        prediction = Array(model(deval))
        @test all(isfinite, prediction)
        metrics = model.info[:logger][:metrics][:metric]
        @test length(unique(metrics)) > 1
        @test sum(abs2, prediction .- deval.y) / nrow(deval) ≈ last(metrics) rtol=1f-4
        @test Array(model(deval; backend=:zygote)) ≈ Array(model(deval; backend=:reactant)) rtol=1f-4

        deval.group = repeat(1:2; inner=4)
        model.info[:group_name] = :group
        @test length(model(deval)) == nrow(deval)
        select!(deval, Not(:group))
    end

    # GaussianMLE predicts a mean and a scale from one target block.
    arch = NeuroTabModels.ModernNCAConfig(; d_embedding=8, n_blocks=0, sample_rate=0.5, corpus_chunk_size=7)
    learner = NeuroTabRegressor(arch; loss=:gaussian_mle, nrounds=2, batchsize=16, backend=:reactant, device=:cpu)
    model = NeuroTabModels.fit(learner, dtrain; feature_names=features, target_name=:y, deval, verbosity=0)
    prediction = Array(model(deval))
    @test size(prediction) == (nrow(deval), 2)
    @test all(isfinite, prediction) && all(>(0), prediction[:, 2])

    # Poisson predicts the log of the weighted mean count; inference maps it back with exp.
    learner = NeuroTabRegressor(arch; loss=:poisson, nrounds=2, batchsize=16, backend=:reactant, device=:cpu)
    model = NeuroTabModels.fit(learner, dtrain; feature_names=features, target_name=:c, deval, verbosity=0)
    prediction = Array(model(deval))
    @test length(prediction) == nrow(deval) && all(>(0), prediction)

    # Rejected configurations and training options.
    mse = NeuroTabModels.Losses.MSE()
    arch = NeuroTabModels.ModernNCAConfig(; d_embedding=8, n_blocks=0)
    @test_throws ArgumentError NeuroTabModels.ModernNCAConfig(; corpus_chunk_size=0)
    @test NeuroTabModels.ModernNCAConfig(; distance="cosine").distance === :cosine
    fitted = NeuroTabModels.Models.NeuroTabModel(mse, arch(; ins=4, outsize=1, loss=mse), Dict{Symbol,Any}())
    kw = (; feature_names=features, target_name=:y, loss=mse, scalers=nothing, batchsize=8, dev=identity, rng)
    for bad in ((; weight_name=:w), (; offset_name=:o), (; group_name=:g), (; backend=:enzyme),
        (; target_name=[:y, :x1]))
        @test_throws ArgumentError NeuroTabModels.Models.train_dataloader(
            arch, fitted, nothing, dtrain; merge(kw, bad)...)
    end
end

@testset "ModernNCA chunked equivalence" begin
    rng = Xoshiro(42)

    for (loss, outsize, make_y) in (
        (NeuroTabModels.Losses.MSE(), 1, n -> randn(rng, Float32, n)),
        (NeuroTabModels.Losses.GaussianMLE(), 2, n -> randn(rng, Float32, n)),
        (NeuroTabModels.Losses.Poisson(), 1, n -> Float32.(rand(rng, 0:5, n))),
        (NeuroTabModels.Losses.Tweedie(), 1, n -> abs.(randn(rng, Float32, n))),
        (NeuroTabModels.Losses.Pearson(), 1, n -> randn(rng, Float32, n)),
        (NeuroTabModels.Losses.LogLoss(), 1, n -> Float32.(rand(rng, 0:1, n))),
        (NeuroTabModels.Losses.MLogLoss(), 5, n -> UInt32.(rand(rng, 1:5, n))),
    ), distance in (:euclidean, :cosine)
        model = NeuroTabModels.ModernNCAConfig(;
            d_embedding=16, n_blocks=0, distance, corpus_chunk_size=777)(
            ; ins=16, outsize, loss)
        ps, st = Lux.setup(rng, model)
        st = Lux.testmode(st)
        y = make_y(5000)
        x = randn(rng, Float32, 16, 64)
        xk = modernnca._stack(randn(rng, Float32, 16, 5000), 777)
        corpus = modernnca.Corpus(xk, modernnca._stack(modernnca._target_layout(loss, y), 777),
            modernnca._encode_all(model, xk, ps, st))

        chunked, _ = model((x, corpus), ps, st)
        zq, _ = modernnca._encode(model, x, ps, st)
        @test chunked ≈ dense_nca(model, zq, corpus.z, y) rtol=1f-4
        distance == :cosine && @test vec(sum(abs2, zq; dims=1)) ≈ ones(Float32, 64) rtol=1f-4
    end

    # Candidates arrive chunk-major and without repeats.
    loader = modernnca.ModernNCALoader(
        randn(rng, Float32, 3, 20), randn(rng, Float32, 20), 4, 10, 5, rng, identity, identity)
    (_, cand_x, _, _), _ = first(loader)
    @test size(cand_x) == (3, 5, 2)
    @test size(unique(reshape(cand_x, 3, :); dims=2), 2) == 10

    # Device moves of a batch leave the corpus in place.
    corpus = modernnca.Corpus(randn(rng, Float32, 3, 4), randn(rng, Float32, 1, 4), randn(rng, Float32, 2, 4))
    @test last(Lux.cpu_device()((randn(rng, Float32, 3, 2), corpus))) === corpus
end
