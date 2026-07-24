# Methodology scope and limitations

- The detector is trained and tested on InSDN flow records.
- Train/validation/test separation is group-aware; Phase 2A repeats grouped holdout validation across five seeds.
- Source/destination ports and protocol are explicitly ablated.
- CKKS fidelity is measured with real TenSEAL encrypted inference.
- The final targeted CKKS confirmation uses 256 threshold-focused samples and 15 timing repetitions.
- Adaptive evaluation uses workload replay. Scenario arrival processes are synthetic, while test flows, labels, model logits, CKKS signed-error samples, measured latency, and ciphertext sizes are experiment-derived.
- No live Mininet, Ryu/OS-Ken, Open vSwitch, or physical 6G deployment was performed.
- Five-seed Wilcoxon tests have limited power; report means, confidence intervals, and operational trade-offs rather than statistically significant superiority.
- The square-activation S16 model is a nonlinear CKKS feasibility ablation, not the operational detector.
- CKKS context acceptance by TenSEAL/SEAL defaults is implementation evidence, not an independent cryptographic proof.
