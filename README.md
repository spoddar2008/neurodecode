# 🧠 NeuroDecode: Real-Time Neural Signal Processing and Intent Decoding Pipeline

**From spikes to intent: an end-to-end pipeline for brain-computer interface signal decoding.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Motivation

Brain-computer interfaces (BCIs) promise to restore communication and motor control for people with paralysis — but the gap between raw neural recordings and reliable real-time intent decoding remains a hard engineering problem. This project builds a **complete, modular pipeline** that takes continuous neural recordings through spike detection, sorting, feature extraction, and intent classification.

This is informed by hands-on experience: I built implantable motorized microdrives for chronic tetrode recordings in freely behaving animals at UCLA's Mehta Lab, performing the full pipeline from surgical implantation through spike sorting and population vector analysis. That work contributed to [Ravassard et al., Science 2013](https://doi.org/10.1126/science.1232655), which demonstrated how vestibular and proximal sensory inputs drive hippocampal place-cell coding — a finding directly relevant to BCI spatial decoding.

## What This Project Does

```
Raw Neural Signal → Preprocessing → Spike Detection → Spike Sorting
    → Feature Extraction → Neural State Estimation → Intent Decoding
        → Real-Time Output (cursor control / discrete selection)
```

Each stage is implemented as a modular, testable component with clear interfaces — designed for both offline analysis of public BCI datasets and real-time streaming simulation.

## Project Structure

```
neurodecode/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
│
├── notebooks/
│   ├── 01_data_exploration.ipynb         # Explore public BCI datasets
│   ├── 02_spike_detection.ipynb          # Threshold-based and template-based detection
│   ├── 03_spike_sorting.ipynb            # Clustering and classification of units
│   ├── 04_feature_engineering.ipynb      # Neural feature extraction for decoding
│   ├── 05_decoder_comparison.ipynb       # Compare decoding algorithms
│   ├── 06_realtime_simulation.ipynb      # Simulate real-time streaming decode
│   └── 07_population_dynamics.ipynb      # Neural population trajectory analysis
│
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── filters.py               # Bandpass, notch, common average reference
│   │   ├── artifact_removal.py      # Motion artifact and stimulation artifact removal
│   │   └── whitening.py             # Spatial whitening for multi-electrode arrays
│   │
│   ├── spike_detection/
│   │   ├── __init__.py
│   │   ├── threshold.py             # Adaptive threshold detection (Quiroga et al.)
│   │   ├── template_matching.py     # Template-based spike detection
│   │   └── metrics.py               # Detection quality metrics
│   │
│   ├── spike_sorting/
│   │   ├── __init__.py
│   │   ├── features.py              # PCA, wavelet features for spike waveforms
│   │   ├── clustering.py            # GMM, DBSCAN, and HDBSCAN clustering
│   │   ├── classification.py        # Online spike classification
│   │   └── quality.py               # ISI violations, SNR, isolation metrics
│   │
│   ├── decoding/
│   │   ├── __init__.py
│   │   ├── kalman.py                # Kalman filter decoder (cursor velocity)
│   │   ├── wiener.py                # Wiener filter (linear regression baseline)
│   │   ├── rnn_decoder.py           # GRU/LSTM sequence decoder
│   │   ├── transformer_decoder.py   # Attention-based neural decoder
│   │   └── population_vectors.py    # Population vector analysis
│   │
│   ├── realtime/
│   │   ├── __init__.py
│   │   ├── stream.py                # Simulated real-time data streaming
│   │   ├── buffer.py                # Ring buffer for streaming processing
│   │   └── pipeline.py              # End-to-end real-time pipeline
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py               # R², bit rate, throughput, latency
│   │   └── visualization.py         # Decode accuracy plots, neural trajectories
│   │
│   └── data/
│       ├── __init__.py
│       ├── loaders.py               # Dataset loaders (NLB, Sabes, BrainGate)
│       └── synthetic.py             # Synthetic neural data generator for testing
│
├── configs/
│   ├── preprocessing.yaml
│   ├── spike_sorting.yaml
│   └── decoding.yaml
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_spike_detection.py
│   ├── test_spike_sorting.py
│   ├── test_decoders.py
│   └── test_realtime.py
│
├── results/
│   └── .gitkeep
│
└── blog/
    └── post_1_from_tetrodes_to_transformers.md
```

## Datasets

This project works with publicly available BCI datasets:

| Dataset | Source | Signal Type | Task |
|---------|--------|-------------|------|
| [Neural Latents Benchmark](https://neurallatents.github.io/) | Multiple labs | Sorted spikes | Reaching, cycling |
| [Sabes Lab](https://zenodo.org/record/583331) | Stanford | Utah array | Center-out reaching |
| [BCI Competition](https://www.bbci.de/competition/) | Multiple | EEG/ECoG | Motor imagery |

```bash
# Download Neural Latents Benchmark data
python -m src.data.loaders download --dataset nlb_maze --output data/raw/
```

## Technical Approach

### Stage 1: Preprocessing & Spike Detection

Bandpass filtering (300–6000 Hz for spikes, 0.1–300 Hz for LFP), common average referencing, and adaptive threshold detection using the median absolute deviation estimator (Quiroga et al., 2004):

```
threshold = -4 × median(|x|) / 0.6745
```

### Stage 2: Spike Sorting

Feature extraction via PCA on aligned spike waveforms, followed by clustering (Gaussian Mixture Models with BIC-based model selection). Quality metrics include ISI violation rate, signal-to-noise ratio, and isolation distance.

### Stage 3: Decoding

Multiple decoder architectures compared on the same data:

- **Kalman Filter**: Standard linear-Gaussian state-space model. Fast, interpretable, and the clinical BCI workhorse (Gilja et al., 2012).
- **Wiener Filter**: Linear regression baseline mapping binned spike counts to kinematics.
- **GRU/LSTM**: Recurrent networks that capture temporal dependencies in firing patterns.
- **Transformer Decoder**: Self-attention over neural time series — can the architecture that revolutionized NLP also decode neural intent?

### Stage 4: Real-Time Simulation

A streaming pipeline that processes data in chunks (matching real-time constraints), including latency measurement and jitter analysis. The goal: decode cursor velocity from neural activity with < 50ms latency.

## Getting Started

```bash
git clone https://github.com/spoddar2008/neurodecode.git
cd neurodecode
pip install -r requirements.txt

# Generate synthetic data and run a quick test
python -m src.data.synthetic --n_neurons 50 --duration 60 --output data/raw/synthetic/
pytest tests/ -v

# Run the exploration notebook
jupyter notebook notebooks/01_data_exploration.ipynb
```

## Key Design Decisions

**Why modular?** Each pipeline stage has a clear input/output interface. This mirrors real BCI engineering where you need to swap components (different spike sorters, different decoders) without rewriting the pipeline.

**Why include a transformer decoder?** Attention-based architectures are showing promise in neural decoding (Ye & Bhatt, 2023). Comparing them against the Kalman filter baseline on the same data tells you whether the additional complexity is justified.

**Why real-time simulation?** A decoder that works offline but can't meet latency constraints is useless for a real BCI. The streaming pipeline enforces realistic timing.

## Connection to Neuroscience Research

My work at UCLA's Mehta Lab showed that hippocampal place cells encode spatial information differently in virtual reality versus the real world — with dramatic reduction in spatially tuned neurons in VR (Ravassard et al., Science 2013). This experience with neural population coding, recording hardware design, and the gap between controlled experiments and real behavior directly informs how this pipeline handles variability, drift, and noise in neural signals.

At Kite Pharma, I've applied similar pattern-recognition thinking to biological data: identifying which features in high-dimensional multi-omics data causally predict clinical outcomes. The statistical rigor transfers — a biomarker that predicts CAR T-cell response and a neural feature that predicts intended movement are both low-dimensional signals extracted from high-dimensional noise.

## Author

**Soumya Poddar, PhD**
Principal Scientist, Translational Medicine | Kite Pharma (Gilead)
MS Computer Science (AI) | Georgia Institute of Technology

Background: Built implantable neural recording hardware, performed in vivo electrophysiology, designed and run EEG experiments. 22 publications, 6 patents. Currently leading biomarker strategy for CAR T-cell clinical trials while pursuing deep ML foundations.

- [LinkedIn](https://www.linkedin.com/in/soumyapoddar-2805/)
- [Publications](https://www.ncbi.nlm.nih.gov/myncbi/1hiyil5CaQh5l/bibliography/public/)
- [GitHub](https://github.com/spoddar2008)

## References

- Ravassard et al. (2013). "Multisensory control of hippocampal spatiotemporal selectivity." Science.
- Quiroga et al. (2004). "Unsupervised spike detection and sorting." Neural Computation.
- Gilja et al. (2012). "A high-performance neural prosthesis enabled by control algorithm design." Nature Neuroscience.
- Ye & Bhatt (2023). "Neural Data Transformer." NeurIPS.

## License

MIT License. See [LICENSE](LICENSE) for details.

---

*This project is independent research and is not affiliated with or endorsed by Neuralink, Kite Pharma, or Gilead Sciences.*
