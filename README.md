# TopGen

Source code accompanying **Bridging Cellular Signatures and Molecular Structures: Transcriptomic Signature-Guided Generation with Instruction-Guided Refinement**.

TopGen combines transcriptomic and molecular textual conditions for molecular generation (Phase I) with instruction-guided molecular refinement (Phase II).

## Repository contents

- `improved-diffusion/train.py`: Phase I training entry point.
- `improved-diffusion/text_sample.py`: Phase I sampling entry point.
- `improved-diffusion/process_text.py`: precomputation of molecular textual representations.
- `improved-diffusion/improved_diffusion/`: diffusion, Transformer, VQ-VAE, and training utilities.
- `improved-diffusion/scripts/`: auxiliary and legacy experiment scripts.
- `requirements.txt`: dependency list supplied with the research code.

## Environment and required assets

The supplied scripts require Python, PyTorch, Transformers and the packages listed in `requirements.txt`. The dependency list records the supplied environment; a clean installation has not been independently validated.

Training data, cached text embeddings, tokenizer vocabulary, pretrained model files, VQ-VAE checkpoints and molecular-refinement checkpoints are **not included**. Configure their paths before using the scripts, including placeholder paths such as `/.../`.

For Phase I, the root dataset loader expects a CSV and cached textual representations. The code uses 978-dimensional gene-expression vectors and molecular token sequences padded or truncated to length 256. Check the loader and preprocessing file names when supplying local assets.

## Release scope

This repository publishes the available research source files. Historical training logs and experimental checkpoints are not included, and the exact correspondence between this organized source snapshot and the reported experimental runs has not been independently established. The entry points have not been validated end to end as a self-contained reproduction package.

W&B credentials are not distributed. Configure authentication outside the source files if using online experiment tracking.
