#!/usr/bin/env julia
# --------------------------------------------------------------------------
# One-time setup for Apple Silicon optimization
#
# This script switches FFTW to use Apple's vDSP backend (Accelerate framework)
# instead of the default generic FFTW build. This is a persistent preference
# stored in LocalPreferences.toml and requires an artifact rebuild.
#
# Run once:
#   julia --project=. benchmarks/setup_apple_silicon.jl
#
# After running, restart Julia for the change to take effect.
# To revert:
#   julia --project=. -e 'using FFTW; FFTW.set_provider!("fftw")'
# --------------------------------------------------------------------------

using FFTW

println("Current FFTW provider info:")
println("  FFTW version: ", FFTW.version)
println()

println("Switching FFTW provider to Apple Accelerate (vDSP)...")
println("This will download the Accelerate-compatible FFTW artifact.")
println()

FFTW.set_provider!("accelerate")

println()
println("Done! FFTW is now configured to use Apple's Accelerate framework.")
println("Please restart Julia for the change to take effect.")
println()
println("To verify after restart:")
println("  julia --project=. -e 'using FFTW; println(FFTW.version)'")
println()
println("To revert to default FFTW:")
println("  julia --project=. -e 'using FFTW; FFTW.set_provider!(\"fftw\")'")
