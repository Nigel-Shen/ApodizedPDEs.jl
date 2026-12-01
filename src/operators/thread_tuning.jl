# --------------------------------------------------------------------------
# Measured FFTW / FINUFFT thread selection for the transfer operators
# --------------------------------------------------------------------------

function _thread_count(value)
    value isa Integer && !(value isa Bool) && 0 < value <= typemax(Cint) ||
        throw(ArgumentError("thread counts must be positive Cint values"))
    return Int(value)
end

function _thread_choice(value)
    if value isa Integer && !(value isa Bool)
        n = _thread_count(value)
        return (fftw=n, nufft=n)
    elseif value isa NamedTuple && length(value) == 2 &&
           haskey(value, :fftw) && haskey(value, :nufft)
        return (fftw=_thread_count(value.fftw), nufft=_thread_count(value.nufft))
    end
    throw(ArgumentError("threads must be :auto, a positive integer, or (fftw=..., nufft=...)"))
end

"""
    _thread_budget(max_threads)

Worker budget for automatic candidates: `Sys.CPU_THREADS`, capped by Linux task
affinity, FINUFFT's OpenMP runtime maximum and thread limit, and positive
`OMP_NUM_THREADS` / `OMP_THREAD_LIMIT` settings. Queries that are unavailable
are skipped; nothing global is changed. An explicit `max_threads` overrides.
"""
function _thread_budget(max_threads)
    max_threads === nothing || return _thread_count(max_threads)
    budget = max(1, Sys.CPU_THREADS)
    if Sys.islinux()
        affinity = zeros(UInt8, 1024)
        status = ccall(:sched_getaffinity, Cint, (Cint, Csize_t, Ptr{UInt8}),
                       0, length(affinity), affinity)
        if status == 0
            permitted = sum(count_ones, affinity)
            permitted > 0 && (budget = min(budget, permitted))
        end
    end
    # Read the OpenMP runtime used by FINUFFT, not Julia's own thread pool.
    native_max = try
        Int(ccall((:omp_get_max_threads, FINUFFT.libfinufft), Cint, ()))
    catch
        nothing
    end
    native_limit = try
        Int(ccall((:omp_get_thread_limit, FINUFFT.libfinufft), Cint, ()))
    catch
        nothing
    end
    requested = tryparse(Int, strip(first(split(get(ENV, "OMP_NUM_THREADS", ""), ','; limit=2))))
    limit = tryparse(Int, strip(get(ENV, "OMP_THREAD_LIMIT", "")))
    for cap in (native_max, native_limit, requested, limit)
        cap !== nothing && cap > 0 && (budget = min(budget, cap))
    end
    return budget
end

_thread_cost(choice) = (max(choice.fftw, choice.nufft), choice.fftw + choice.nufft,
                        choice.fftw, choice.nufft)

function _thread_candidates(values, budget)
    values isa Union{Tuple, AbstractVector} && !isempty(values) ||
        throw(ArgumentError("thread_candidates must be a non-empty tuple or vector"))
    # Validate every entry before filtering by the host budget.
    choices = [_thread_choice(value) for value in values]
    filter!(choice -> max(choice.fftw, choice.nufft) <= budget, choices)
    unique!(choices)
    isempty(choices) && throw(ArgumentError("no thread candidates fit max_threads=$budget"))
    # Descending worker order lets a single retained winner suffice: a later
    # candidate that lowers the best time also has fewer workers than all
    # earlier ones and therefore wins the tolerance comparison.
    sort!(choices; by=_thread_cost, rev=true)
    return choices
end

function _timing_median(samples)
    sorted = sort(samples)
    n = length(sorted)
    return isodd(n) ? sorted[(n + 1) ÷ 2] : (sorted[n ÷ 2] + sorted[n ÷ 2 + 1]) / 2
end

"""Index of the fewest-worker candidate whose median is within `tolerance` of the best."""
function _select_thread_measurement(measurements, tolerance)
    best = minimum(m -> m.median_seconds, measurements)
    eligible = findall(m -> m.median_seconds <= best * (1 + tolerance), measurements)
    return first(sort(eligible; by=i -> _thread_cost(measurements[i].threads)))
end

function _measure_threads(probe, trial, choice, sample_count)
    probe(trial)                      # compile and warm the exact operation
    GC.gc()
    samples = [(@elapsed probe(trial)) for _ in 1:sample_count]
    return (threads=choice, samples_seconds=samples, median_seconds=_timing_median(samples))
end

"""
    _tune_threads(build, probe; threads=:auto, thread_candidates=(1,2,4,8),
                 tuning_samples=3, tuning_tolerance=0.05, max_threads=nothing)
        -> (trial, report)

Construct `build(choice)` for each `choice = (fftw=..., nufft=...)` and time
`probe(trial)` after one warm-up. Returns the trial with the fewest workers
whose median time is within `tuning_tolerance` of the fastest, plus a report
`(; selected, measurements, best_seconds, method, max_threads, tolerance)`.
Only one trial besides the current winner is alive at a time.

An explicit `threads` (an integer, or `(fftw=, nufft=)`) skips the search.
Automatic candidates above the detected CPU/OpenMP budget are dropped.
"""
function _tune_threads(build, probe; threads=:auto, thread_candidates=(1, 2, 4, 8),
                      tuning_samples::Integer=3, tuning_tolerance::Real=0.05,
                      max_threads=nothing)
    tuning_samples > 0 || throw(ArgumentError("tuning_samples must be positive"))
    isfinite(tuning_tolerance) && 0 <= tuning_tolerance < 1 ||
        throw(ArgumentError("tuning_tolerance must be finite and lie in [0,1)"))
    budget = _thread_budget(max_threads)
    tolerance = Float64(tuning_tolerance)
    if threads !== :auto
        choice = _thread_choice(threads)
        max_threads !== nothing && max(choice.fftw, choice.nufft) > budget &&
            throw(ArgumentError("explicit thread choice exceeds max_threads=$budget"))
        report = (selected=choice, measurements=NamedTuple[], best_seconds=nothing,
                  method=:explicit, max_threads=budget, tolerance)
        return build(choice), report
    end
    measurements = NamedTuple[]
    retained, retained_index = nothing, 0
    for choice in _thread_candidates(thread_candidates, budget)
        GC.gc()   # drop the previous trial's native plans before planning again
        trial = build(choice)
        push!(measurements, _measure_threads(probe, trial, choice, Int(tuning_samples)))
        selected = _select_thread_measurement(measurements, tolerance)
        if selected == length(measurements)
            retained, retained_index = trial, selected
        elseif selected != retained_index
            error("thread candidate retention invariant violated")
        end
        trial = nothing
    end
    report = (selected=measurements[retained_index].threads, measurements,
              best_seconds=minimum(m -> m.median_seconds, measurements),
              method=:measured, max_threads=budget, tolerance)
    return retained, report
end
