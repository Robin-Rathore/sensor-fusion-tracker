# Multi-Sensor Fusion Tracker

A real-time multi-object tracking system that fuses noisy radar and camera detections to produce robust target tracks with classification.

## What it does

- Simulates radar (range/bearing) and camera (position + class label) sensors with realistic noise models, missed detections, and false alarms
- Fuses both streams using an Extended Kalman Filter with proper covariance handling
- Tracks multiple targets simultaneously using the Hungarian algorithm for data association
- Classifies targets by accumulating evidence across sensor updates
- Handles sensor dropout, latency mismatch, and conflicting measurements gracefully
- Provides real-time visualization showing raw detections, fused tracks, uncertainty ellipses, and system health

## Architecture

```
Radar Simulator ──┐
                   ├──> Sensor Fusion ──> Multi-Object Tracker ──> Track Output
Camera Simulator ──┘         │                    │
   (with latency)      Gating &              Hungarian
                      Covariance            Assignment
                       Fusion
```

**Sensor layer** (`simulator.py`): Generates ground truth targets with maneuvering dynamics. Radar produces range/bearing with Gaussian noise and converts to Cartesian with proper Jacobian-based covariance. Camera produces position + noisy classification with configurable latency.

**Fusion layer** (`fusion.py`): Merges detections from both sensors into a unified measurement stream, monitors sensor health, tracks pipeline statistics.

**Tracking layer** (`tracker.py` + `kalman.py`): Extended Kalman Filter with constant-velocity motion model. Track initiation requires N consecutive hits, track deletion after M consecutive misses. Data association uses Mahalanobis distance gating + Hungarian algorithm.

**Metrics** (`metrics.py`): GOSPA-style evaluation comparing tracks to ground truth using optimal assignment.

## Quickstart

```bash
pip install -r requirements.txt

# live visualization
python main.py --mode live

# headless benchmark
python main.py --mode headless

# sensor dropout scenario (radar goes offline t=20-35s)
python main.py --mode dropout
```

## Design decisions

**Why EKF over particle filter?** For this problem (nearly-linear dynamics, Gaussian-ish noise), EKF is the right tradeoff — fast, well-understood, and sufficient. A particle filter would add complexity without meaningful gain here.

**Why Hungarian over GNN/JPDA?** Global nearest neighbor via Hungarian is O(n^3) but gives clean, deterministic associations. JPDA handles ambiguity better in dense scenarios but the added complexity isn't justified for this target count.

**Radar covariance in Cartesian**: Radar natively measures in polar (range, bearing). Rather than running the EKF in polar, I transform measurements to Cartesian and propagate uncertainty through the Jacobian. This keeps the state model simple while preserving measurement geometry.

**Camera latency modeling**: Camera detections are buffered and delivered with a configurable delay to simulate real pipeline latency (detection model inference time). The tracker handles this naturally since each update is processed with the measurement's own covariance.

**Track management**: M/N logic (require M hits to confirm, drop after N misses) prevents false alarms from spawning persistent ghost tracks while being tolerant of intermittent detection gaps.

**Classification fusion**: Rather than hard assignment, classification confidence is accumulated as a weighted sum across updates. This handles sensor disagreements — if radar-only frames don't contribute class info, the track's classification naturally reflects camera-derived evidence.

## Edge cases handled

- **Sensor dropout**: If radar or camera goes offline, the tracker continues with degraded accuracy using the remaining sensor. Health monitoring flags the degradation.
- **False alarms**: Gating (Mahalanobis distance threshold) rejects most clutter. Remaining false detections spawn tentative tracks that get pruned by the M/N logic before confirmation.
- **Crossing targets**: Hungarian assignment resolves measurement-to-track ambiguity globally rather than greedily.
- **Latency mismatch**: Camera detections arrive late but are fused correctly since each carries its own uncertainty estimate.
- **Maneuvering targets**: Process noise in the motion model absorbs moderate maneuvers. The constant-velocity model is a known limitation for high-g turns.

## What I'd add with more time

- IMM (Interacting Multiple Model) filter to handle both straight-line and turning motion
- Track-to-track fusion for distributed sensor architectures
- RFS-based tracker (PHD/CPHD) for unknown and varying target count
- Proper benchmark against MOT metrics (MOTA, MOTP, IDF1)
