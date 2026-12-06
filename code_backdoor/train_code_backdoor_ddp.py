"""Data-parallel (DDP) entry point for the code backdoor trainer.

This is a thin wrapper: it reuses train_code_backdoor.main() unchanged.  That
main() is DDP-aware — under torchrun (WORLD_SIZE>1) it loads a full model replica
per rank (device_map=None) and the eval callback runs on rank 0 only.  Launching
this module under torchrun gives near-linear multi-GPU speedup; launching the
single-GPU train_code_backdoor is completely unaffected.

Launch on 2 GPUs (pin the two GPUs, then torchrun spawns one process each):
    CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 \\
        -m code_backdoor.train_code_backdoor_ddp \\
        --config code_backdoor/configs/train_agent_backdoor_nl_v1_ddp.yaml

Notes:
  - Effective batch = per_device_train_batch_size * gradient_accumulation_steps *
    num_gpus, so halve gradient_accumulation_steps vs the single-GPU config to
    keep the same optimizer batch.
  - The KL-preservation path (watermark_kl_weight>0) calls model.disable_adapter()
    and is NOT yet DDP-safe (it would need to unwrap the DDP module); keep KL off
    under DDP for now (the agent config already uses clean_target instead).
"""

from .train_code_backdoor import main

if __name__ == "__main__":
    main()
