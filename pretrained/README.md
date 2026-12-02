# Pretrained weights

[Back to TokenDrive](../README.md) | [Evaluation guide](../docs/USAGE.md#4-closed-loop-evaluation)

The TokenDrive V3 inference checkpoint and configuration are available at [Yunseong6/TokenDrive on Hugging Face](https://huggingface.co/Yunseong6/TokenDrive). This release contains the epoch-index 19 checkpoint from training seed 42, used for the three reported Bench2Drive runs with Traffic Manager seeds 1, 2, and 3.

## Download

From the repository root, with the Hugging Face CLI (`hf`) available:

```bash
bash pretrained/download.sh
```

To download and verify the same pinned release manually:

```bash
hf download Yunseong6/TokenDrive \
  .hydra/config.yaml SHA256SUMS checkpoints/best.ckpt/latest \
  checkpoints/best.ckpt/checkpoint/mp_rank_00_model_states.pt \
  --revision a82d6c2b82a185ddc70a53b2f729b519203e2158 \
  --local-dir pretrained
(cd pretrained && sha256sum -c SHA256SUMS)
```

## Expected layout

```text
pretrained/
|-- .hydra/
|   `-- config.yaml
|-- SHA256SUMS
`-- checkpoints/
    `-- best.ckpt/
        |-- latest
        `-- checkpoint/
            `-- mp_rank_00_model_states.pt
```

Pass the `best.ckpt` **directory** to the evaluator. The agent reads the weights from `checkpoint/mp_rank_00_model_states.pt` within that directory and finds `.hydra/config.yaml` two levels above it. The release includes the encoder tensors and is intended for inference. The model wrapper initializes `OpenGVLab/InternViT-300M-448px` before loading those tensors, so the upstream model and its custom code must be downloadable or available in the local Hugging Face cache.

From the repository root:

```bash
export TOKENDRIVE_CHECKPOINT="$PWD/pretrained/checkpoints/best.ckpt"
```

See the [evaluation guide](../docs/USAGE.md#4-closed-loop-evaluation) for simulator, benchmark, and SLURM prerequisites. Weight binaries are excluded from Git by `.gitignore`.
