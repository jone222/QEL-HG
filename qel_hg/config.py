"""Model configuration and parameter validation."""
import math
from dataclasses import replace
from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    hidden_dim: int = 128
    projection_dim: int = 64
    interaction_rank: int = 64
    message_layers: int = 2
    attention_heads: int = 4
    support_facts: int = 32
    retrieval_reservoir: int = 64
    dropout: float = 0.1

    def validate(self):
        if self.hidden_dim % self.attention_heads:
            raise ValueError('Hidden dimension must be divisible by attention heads')
        if not 0 < self.support_facts <= self.retrieval_reservoir:
            raise ValueError('Invalid fact budget')
        if self.message_layers < 1 or not 0 <= self.dropout < 1:
            raise ValueError('Invalid model configuration')


@dataclass
class LatentConfig(ModelConfig):
    variant: str = 'V4'
    slots_per_relation: int = 4
    lambda_topo: float = 1.0
    deduplicate_relations: bool = True
    relation_masking: str = 'fact'
    ablation: str = 'none'
    evidence_readout: str = 'pre_feedback'
    topology_bias: str = 'additive'
    topology_smoothing: float = 0.05
    slot_coupling: str = 'none'
    slot_coupling_strength: float = 1.0
    checkpoint_latent: bool = False

    def validate(self):
        super().validate()
        if self.ablation not in ('none', 'wo_qeh', 'wo_qil', 'wo_qc'):
            raise ValueError('Unknown architectural ablation')
        if self.ablation != 'none' and self.variant != 'V4':
            raise ValueError('Architectural ablations use the V4 backbone')
        if self.variant not in ('V0', 'V1', 'V2', 'V3', 'V4'):
            raise ValueError('Unknown QIL variant')
        if self.message_layers != 2:
            raise ValueError('QIL replaces the second of exactly two layers')
        if self.slots_per_relation not in (2, 4, 8):
            raise ValueError('Use 2, 4 or 8 slots per relation')
        if not math.isfinite(self.lambda_topo) or self.lambda_topo < 0:
            raise ValueError('Topology strength must be finite and nonnegative')
        if self.relation_masking not in ('fact', 'strict_dm_ms'):
            raise ValueError('Unknown support masking protocol')
        if self.evidence_readout not in ('pre_feedback', 'post_feedback'):
            raise ValueError('Unknown evidence readout position')
        if self.topology_bias not in ('additive', 'log_prior'):
            raise ValueError('Unknown topology bias')
        if not math.isfinite(self.topology_smoothing) or not 0 < self.topology_smoothing <= 1:
            raise ValueError('Topology smoothing must be in (0,1]')
        if self.slot_coupling not in ('none', 'shared_microbe'):
            raise ValueError('Unknown slot coupling')
        if not math.isfinite(self.slot_coupling_strength) or self.slot_coupling_strength < 0:
            raise ValueError('Slot coupling strength must be finite and nonnegative')
        mechanism_changed = (self.evidence_readout != 'pre_feedback' or self.topology_bias != 'additive'
                             or self.slot_coupling != 'none')
        if mechanism_changed and (self.variant != 'V4' or self.ablation != 'none'):
            raise ValueError('Mechanism experiments require the intact V4 backbone')


@dataclass
class QELConfig(LatentConfig):
    hidden_dim: int = 256
    projection_dim: int = 64
    interaction_rank: int = 32
    attention_heads: int = 2
    slots_per_relation: int = 8
    relation_masking: str = 'strict_dm_ms'
    evidence_readout: str = 'post_feedback'
    checkpoint_latent: bool = True

    def validate(self):
        if self.variant != 'V4' or self.ablation not in ('none','wo_qeh','wo_qil'):
            raise ValueError('Only intact V4 and single propagation-layer bypasses are supported')
        if self.relation_masking != 'strict_dm_ms':
            raise ValueError('Strict relation masking is fixed')
        # Validate post-feedback readout and propagation settings.
        LatentConfig.validate(replace(self, ablation='none'))
