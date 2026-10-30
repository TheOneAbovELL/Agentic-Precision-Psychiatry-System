# SYNTHETIC - long-recording benchmark (protocol montage)

A synthetic recording of protocol length was generated at each input rate and run through the pipeline.
These are engineering timings on this machine, not clinical results.

Machine: 12 logical CPUs, Windows-11-10.0.26300-SP0 · Python 3.13.3 · MNE 1.13.2 · NumPy 2.5.4 · profile `protocol_32ch` · 2026-10-31 03:00

| input | file | load + validate | filter + resample | bad channels | reference | ICA | epochs | spectral | nonlinear | connectivity | total | epochs kept | peak RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 Hz, 10 min, 32 ch | 38.4 MB | 1.2 s | 5.4 s | 0.6 s | 0.1 s | 64.0 s | 0.2 s | 0.5 s | 1.8 s | 3.3 s | **77.5 s** | 300/300 | 863 MB |
| 512 Hz, 10 min, 32 ch | 19.7 MB | 0.6 s | 2.4 s | 0.8 s | 0.1 s | 47.4 s | 0.1 s | 0.2 s | 1.0 s | 1.5 s | **54.3 s** | 300/300 | 893 MB |

Stage times come from the pipeline's own QC record and feature-artifact timing fields.
