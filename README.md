# Multi-Sensor Fusion Tracker

Real-time multi-object tracking system that fuses noisy radar and camera detections. Supports multiple filter backends (EKF, UKF, Particle Filter), handles non-Gaussian noise, sensor dropout, and runs under configurable compute budgets.

## What it does

- Simulates radar (range/bearing) and camera (position + classification) with configurable noise models
- Fuses both streams through swappable filter backends
- Tracks multiple targets using Hungarian assignment for data association
- Handles sensor dropout, latency mismatch, heavy clutter, non-Gaussian outliers, and crossing targets
- Benchmarks filter performance across all scenarios with timing and accuracy metrics

## Architecture

```
                    ┌─────────────┐
Radar Simulator ───>│             │
  (polar + noise)   │   Sensor    │     ┌──────────────┐     ┌─────────────┐
                    │   Fusion    │────>│ Multi-Object  │────>│ Track Output│
Camera Simulator ──>│   Engine    │     │   Tracker     │     │ + Metrics   │
  (latency buf)     │ (health/    │     │ (Hungarian +  │     └─────────────┘
                    │  budget)    │     │  M/N logic)   │
                    └─────────────┘     └──────┬───────┘
                                               │
                                    ┌──────────┴──────────┐
                                    │   Filter Backend    │
                                    │  EKF / UKF / PF /   │
                                    │    Robust EKF       │
                                    └─────────────────────┘
```

## Quickstart

```bash
pip install -r requirements.txt

# live visualization (any filter + scenario combo)
python main.py --mode live --filter ekf --scenario normal
python main.py --mode live --filter ukf --scenario crossing
python main.py --mode live --filter robust_ekf --scenario non_gaussian

# headless run with timing
python main.py --mode headless --filter pf --scenario stress_test

# headless with compute budget
python main.py --mode headless --filter ekf --scenario heavy_clutter --budget 2.0

# full benchmark: all filters x all scenarios
python benchmark.py
python benchmark.py --budget 5.0
```

## Filter backends

| Filter | How it works | Strengths | Weaknesses |
|--------|-------------|-----------|------------|
| **EKF** | Linearizes nonlinear transforms via Jacobian | Fast (~0.2ms/frame), well-understood | Breaks on highly nonlinear systems |
| **UKF** | Passes sigma points through actual nonlinear function | Better accuracy for nonlinear problems | ~2x slower than EKF |
| **Particle Filter** | Samples many hypotheses, reweights by likelihood | Handles arbitrary noise distributions | ~50x slower, struggles under compute budgets |
| **Robust EKF** | EKF + Mahalanobis-based outlier detection | Resilient to non-Gaussian spikes | Slightly conservative on valid edge measurements |

## Scenarios

| Scenario | What it tests |
|----------|--------------|
| `normal` | Baseline — 5 targets, Gaussian noise, standard clutter |
| `crossing` | Targets on collision courses — tests data association under ambiguity |
| `heavy_clutter` | 10x false alarm rate — tests false track suppression |
| `non_gaussian` | Heavy-tailed noise (5% chance of 8x outlier) — tests filter robustness |
| `degraded` | Student-t noise + 50% detection probability — worst-case sensor quality |
| `stress_test` | 8 crossing targets + heavy-tail noise + high clutter — everything at once |
| `dropout` | Radar goes offline t=20-35s — tests graceful degradation and recovery |

## Design decisions

**Filter-agnostic tracker**: The tracker doesn't know or care which filter it's using. All filters expose the same interface (`predict`, `update`, `innovation`, `pos`, `vel`, `pos_cov`). This lets you swap filters without touching any tracking logic.

**Robust EKF over vanilla EKF for non-Gaussian noise**: Instead of implementing a full heavy-tailed likelihood model, the Robust EKF checks the Mahalanobis distance of each innovation. If a measurement looks suspiciously far from the prediction (likely an outlier), it inflates the measurement covariance proportionally — effectively telling the filter "don't trust this one as much." Simple, effective, and nearly zero overhead.

**Why not just use the particle filter everywhere?** It's 50x slower. At 200 particles per track with 20 tracks, you're running 4000 state propagations per frame. Under a 5ms budget, the PF violates on every single frame in complex scenarios. The EKF runs at 0.2ms. For real-time embedded systems, that difference is everything.

**Radar covariance via Jacobian transform**: Radar measures (range, bearing) but we track in (x, y). The nonlinear polar-to-Cartesian conversion introduces range-dependent uncertainty geometry — a target at 400m has very different position uncertainty shape than one at 50m. The Jacobian captures this correctly.

**Camera latency as a buffer**: Real vision pipelines have inference latency. Rather than trying to compensate with timestamps and retroactive updates, the camera sensor buffers detections and delivers them delayed. The tracker handles this naturally since each measurement carries its own covariance.

**Track management (M/N logic)**: Require M hits to confirm (prevents false alarms from becoming persistent ghost tracks), drop after N consecutive misses (tolerates intermittent gaps without losing real targets). These thresholds directly control the false-positive vs detection-rate tradeoff.

**Classification by evidence accumulation**: Each camera detection contributes a weighted vote to the track's classification histogram. Over time, the correct class dominates even if individual frames are noisy. When sensors disagree, the accumulated evidence naturally resolves it.

**Compute budget enforcement**: When over budget with too many detections, the engine prioritizes radar (always processed) and closest camera detections. This is a deliberate tradeoff — radar gives position accuracy, camera gives classification. Under pressure, maintaining tracks matters more than classifying them.

## Edge cases

- **Sensor dropout**: Tracker continues with remaining sensor at degraded accuracy. Health monitor flags the state.
- **Non-Gaussian outliers**: Robust EKF inflates measurement covariance for suspicious readings instead of blindly trusting them.
- **Crossing targets**: Hungarian algorithm resolves measurement-to-track assignment globally, preventing greedy misassociations.
- **Heavy clutter**: Mahalanobis gating rejects implausible associations. M/N track initiation prevents false alarm promotion.
- **Latency mismatch**: Camera detections arrive late but each carries its own uncertainty estimate.
- **Compute overruns**: Detection prioritization drops low-priority measurements to stay within budget.

## Benchmark results (typical)

```
Scenario         Filter       Det.Rate  MeanErr  Avg ms/frame
normal           ekf            75.1%     8.5m     0.24
crossing         ukf            99.2%     6.5m     1.05
non_gaussian     robust_ekf     75.0%     8.3m     0.31
stress_test      pf             99.1%     6.5m    14.68
stress_test      robust_ekf     99.1%     6.0m     1.24
```

Key takeaway: Robust EKF matches particle filter accuracy at 1/12th the compute cost. The PF's theoretical advantage with non-Gaussian noise doesn't materialize here because the outliers are sparse — inflating covariance on detection handles them just as well.

## What I'd extend next

- **IMM (Interacting Multiple Model)**: Run parallel motion models (constant velocity + coordinated turn) and blend them based on likelihood. Handles maneuvering targets without cranking up process noise.
- **Track-to-track fusion**: Fuse tracks from distributed sensor nodes rather than raw detections. Required for multi-platform architectures.
- **RFS-based tracker (PHD/CPHD)**: Model the target set as a random finite set. Handles unknown, time-varying target count without explicit track management.
- **Proper MOT evaluation**: MOTA, MOTP, IDF1 metrics with standardized benchmarks.
- **GPU particle filter**: Move particle propagation and reweighting to GPU for real-time PF at scale.
