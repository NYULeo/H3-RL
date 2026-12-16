"""h3miles: multi-view reference fine-tuning of MiniMax H3 Ref2VA (SFT -> Flow-DPO -> Flow-GRPO) on miles_diffusion.

The package is a set of miles plug-ins (custom loss, rollout, reward, advantage, train-pipeline config) plus the
offline tools around them (data converter, DPO loser builder and encoder, LoRA conversion, rendering).
"""

__version__ = "0.1.0"
