# Panda Roll

Panda Roll is an event-driven, spiking-neuron research prototype for exploring local learning, temporal memory, memory replay, concept formation, continual learning, and traceable cognitive experiments.

The project keeps the neuron and decision path local. A remote language model may be used as a natural-language interface or advisory component, but it does not replace the local neural core, hard constraints, or experiment records.

> **Project status:** This is an active research prototype, not a production-ready system. Benchmark results are tied to specific probes, hardware, seeds, and configurations. They should not be interpreted as end-to-end performance claims for every module.

## Highlights

- Event-driven execution with a local LIF-based neural core.
- Memory replay, concept binding, continual-learning probes, and temporal causal-chain experiments.
- Structured JSON outputs and experiment-oriented evidence collection.
- Optional remote language shell for parsing natural-language instructions and generating state-grounded descriptions.
- Optional CUDA backend for native core scale tests.
- MIT-licensed source code for research and experimentation.

## Quick Start

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/panda-roll.git
cd panda-roll

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
cd panda_roll
python main.py
```

Windows users can also double-click:

- `run_demo.bat` — run the main demonstration.
- `train_small.bat` — run a small curriculum-training pass.
- `train_large.bat` — run one large curriculum-training pass.

## Curriculum Training

```bash
cd panda_roll

# Small baseline, one round
python train_curriculum.py --scale small --rounds 1

# Larger configuration, one round
python train_curriculum.py --scale large --rounds 1

# Small and large comparison
python train_curriculum.py --scale both

# Custom seed and multiple curriculum rounds
python train_curriculum.py --scale large --seed 7 --rounds 3
```

Generated reports, logs, visualizations, and model checkpoints are written to `panda_roll/outputs/`. Binary checkpoints are not stored in Git and should be distributed through Releases.

## 300,000-Neuron Core Stress Test

The native GPU probe can run a fixed-topology LIF core stress test:

```bash
pip install -r requirements-gpu.txt
cd panda_roll

python probe_730_native_scale.py scale 300000 40 64 0.0005 1
```

Argument order:

```text
scale N TICKS FANOUT DRIVE_RATE PLASTICITY
```

One reference run on a GTX 1650 with CUDA 12.4 and PyTorch 2.6.0+cu124 completed 40/40 ticks at 300,000 neurons and 19,200,000 allocated synapses. Peak allocated GPU memory was about 1.00 GB, with mean time around 631 ms/tick.

This result applies to the **fixed-topology native LIF core probe**. It is not yet an end-to-end real-time result for the complete high-level system, including all concept, curriculum, working-memory, output, and maintenance modules.

## Remote Language Shell

The language shell is an interface layer, not the learning core. It can translate natural language into structured requests or describe facts returned by the local system.

Configure an OpenAI-compatible gateway with environment variables:

```bash
cp config/language-gateway.example.env .env
```

```text
PANDA_LANGUAGE_GATEWAY_URL=http://127.0.0.1:8787
PANDA_LANGUAGE_MODEL=your-model-name
PANDA_LANGUAGE_API_KEY=your-token
```

Never commit real API keys, private proxy URLs, or `.env` files.

An offline shell probe is available:

```bash
cd panda_roll
python probe_717_shell.py
```

## Repository Layout

```text
panda-roll/
├─ panda_roll/            # Main program, training entry, probes, and modules
├─ tenn_complete_model/   # Frozen base-model dependency
├─ tenn_core_v2/          # Core neuron and structure dependency
├─ docs/                  # Training, language shell, GPU, and evidence docs
├─ config/                # Configuration templates
└─ *.bat                  # Windows launch scripts
```

The internal `tenn_*` module and package names are retained for import compatibility and existing checkpoint support. The public project name is **Panda Roll**.

## Documentation

- [Training and curriculum](docs/training.md)
- [Remote language shell](docs/language-shell.md)
- [GPU and scale testing](docs/scale-gpu.md)
- [Experiment evidence and outputs](docs/evidence.md)
- [Release notes and checkpoint checksum](docs/release-notes.md)

## Model Checkpoint

The public checkpoint is distributed through the Release page. Place it at:

```text
panda_roll/outputs/tenn_roll_scale_512_320_b3_final.pkl
```

Pickle files can execute code during loading. Load only checkpoints from the official project Release or files you trust.

## License

The source code is released under the [MIT License](LICENSE). Model weights, visual assets, trademarks, and third-party dependencies may have separate terms.
