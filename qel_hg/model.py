import math
import time

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .core import TCHyperNet, gather_nodes, network
from .routing import exchange_slots, shared_microbe_coupling, topology_log_prior


def masked_softmax(logits, mask):
    mask = mask.expand_as(logits)
    maximum = logits.masked_fill(~mask, -torch.inf).amax(-1, keepdim=True)
    maximum = torch.where(torch.isfinite(maximum), maximum, 0)
    mass = torch.exp(logits.masked_fill(~mask, -torch.inf) - maximum)
    return mass / mass.sum(-1, keepdim=True).clamp_min(torch.finfo(mass.dtype).tiny)


def relation_bank(nodes, incidence, valid, first, second, encoder, deduplicate=True):
    batch, count = valid.shape
    node_count = nodes.shape[1]
    endpoints = incidence[:, :, [first, second]]
    keys = endpoints[:, :, 0] * node_count + endpoints[:, :, 1]
    sentinel = node_count * node_count
    ordered_keys, permutation = keys.masked_fill(~valid, sentinel).sort(dim=1, stable=True)
    if deduplicate:
        starts = torch.cat((torch.ones_like(ordered_keys[:, :1], dtype=torch.bool),
                            ordered_keys[:, 1:] != ordered_keys[:, :-1]), 1)
        group = starts.long().cumsum(1) - 1
    else:
        group = torch.arange(count, device=nodes.device).expand(batch, -1)
    inverse = torch.empty_like(group).scatter(1, permutation, group)
    packed_keys = torch.full_like(keys, sentinel).scatter_reduce(
        1, group, ordered_keys, reduce='amin', include_self=True)
    relation_valid = packed_keys != sentinel
    packed_endpoints = torch.stack((packed_keys // node_count, packed_keys % node_count), -1)
    packed_endpoints = packed_endpoints.masked_fill(~relation_valid[:, :, None], 0)
    vectors = gather_nodes(nodes, packed_endpoints).reshape(batch, count, 2, -1)
    left, right = vectors.unbind(2)
    tokens = encoder(torch.cat((left, right, left * right), -1)) * relation_valid[:, :, None]
    return {'tokens': tokens, 'valid': relation_valid, 'endpoints': packed_endpoints,
            'fact_to_relation': inverse.masked_fill(~valid, -1)}


def incidence_feedback(attention, endpoints, relation_valid, node_count):
    batch, heads, slots, relations = attention.shape
    values = attention.transpose(-1, -2) * relation_valid[:, None, :, None]
    accumulated = attention.new_zeros(batch, heads, node_count, slots)
    degree = attention.new_zeros(batch, node_count)
    relation_mass = relation_valid.to(degree.dtype)
    for role in range(endpoints.shape[-1]):
        indices = endpoints[:, :, role]
        accumulated.scatter_add_(2, indices[:, None, :, None].expand(batch, heads, relations, slots), values)
        degree.scatter_add_(1, indices, relation_mass)
    return accumulated / degree[:, None, :, None].clamp_min(1), degree


class LatentFactLayer(nn.Module):
    def __init__(self, config, fact_encoder):
        super().__init__()
        self.config = config
        self.hidden = config.hidden_dim
        self.heads = config.attention_heads
        self.fact_encoder = fact_encoder
        banks = 1 if config.variant == 'V1' else 2
        slots = config.slots_per_relation * (2 if banks == 1 else 1)
        self.slot_queries = nn.ParameterList([
            nn.Parameter(torch.randn(slots, self.hidden) / math.sqrt(self.hidden)) for _ in range(banks)])
        self.condition = nn.ModuleList([nn.Linear(self.hidden, self.hidden) for _ in range(banks)]) if config.variant in ('V3', 'V4') else nn.ModuleList()
        self.relation_encoders = nn.ModuleList([
            network(3 * self.hidden, 2 * self.hidden, self.hidden, config.dropout, True)
            for _ in range(2)]) if banks == 2 else nn.ModuleList()
        self.stage1_query = nn.ModuleList([nn.Linear(self.hidden, self.hidden, bias=False) for _ in range(banks)])
        self.stage1_key = nn.ModuleList([nn.Linear(self.hidden, self.hidden, bias=False) for _ in range(banks)])
        self.stage1_value = nn.ModuleList([nn.Linear(self.hidden, self.hidden, bias=False) for _ in range(banks)])
        self.stage1_output = nn.ModuleList([nn.Linear(self.hidden, self.hidden) for _ in range(banks)])
        self.stage2_query = nn.Linear(self.hidden, self.hidden, bias=False)
        self.stage2_key = nn.ModuleList([nn.Linear(self.hidden, self.hidden, bias=False) for _ in range(banks)])
        self.stage2_value = nn.ModuleList([nn.Linear(self.hidden, self.hidden, bias=False) for _ in range(banks)])
        self.output = nn.Linear(self.hidden, self.hidden)
        self.dropout = nn.Dropout(config.dropout)
        self.norm = nn.LayerNorm(self.hidden)

    def split_heads(self, vectors):
        return vectors.reshape(vectors.shape[0], vectors.shape[1], self.heads, -1).transpose(1, 2)

    def conditioned_queries(self, bank_id, query):
        slot_query = self.slot_queries[bank_id][None].expand(query.shape[0], -1, -1)
        if self.condition:
            slot_query = slot_query + self.condition[bank_id](query)[:, None]
        return slot_query

    def relation_attention(self, logits, valid):
        attention = masked_softmax(logits, valid[:, None, None, :])
        return attention, attention

    def topology_correction(self, stage, bank, nodes, query):
        strength = self.config.lambda_topo if self.config.variant == 'V4' else 0.0
        return strength * stage['topology'], {}

    def encode_facts(self, nodes, incidence, query, match, valid):
        endpoints = gather_nodes(nodes, incidence).reshape(nodes.shape[0], incidence.shape[1], 3 * self.hidden)
        inputs = torch.cat((endpoints, query[:, None].expand(-1, incidence.shape[1], -1),
                            match.to(endpoints.dtype)), -1)
        return self.fact_encoder(inputs) * valid[:, :, None]

    def forward(self, nodes, incidence, query, match, valid, node_valid, types, trace=False):
        facts = None if self.config.evidence_readout == 'post_feedback' else self.encode_facts(nodes, incidence, query, match, valid)
        if self.config.variant == 'V1':
            banks = [{'tokens': facts, 'valid': valid, 'endpoints': incidence,
                      'fact_to_relation': torch.arange(valid.shape[1], device=nodes.device).expand_as(valid).masked_fill(~valid, -1)}]
        else:
            banks = [relation_bank(nodes, incidence, valid, first, second, encoder,
                                   self.config.deduplicate_relations)
                     for (first, second), encoder in zip(((0, 1), (1, 2)), self.relation_encoders)]
        logits_parts, value_parts, masks, traces, stages = [], [], [], [], []
        semantic_parts = []
        node_queries = self.split_heads(self.stage2_query(nodes))
        scale = math.sqrt(self.hidden // self.heads)
        for bank_id, bank in enumerate(banks):
            slot_query = self.conditioned_queries(bank_id, query)
            first_query = self.split_heads(self.stage1_query[bank_id](slot_query))
            keys = self.split_heads(self.stage1_key[bank_id](bank['tokens']))
            values = self.split_heads(self.stage1_value[bank_id](bank['tokens']))
            first_logits = (first_query.float() @ keys.float().transpose(-1, -2)) / scale
            attention, allocation = self.relation_attention(first_logits, bank['valid'])
            slots = (attention @ values.float()).transpose(1, 2).reshape(nodes.shape[0], -1, self.hidden)
            slots = self.stage1_output[bank_id](slots.to(nodes.dtype))
            topology, degree = incidence_feedback(allocation, bank['endpoints'], bank['valid'], nodes.shape[1])
            stages.append({'attention': attention, 'slots': slots, 'slot_queries': slot_query,
                           'allocation': allocation, 'topology': topology, 'degree': degree})
        coupling = None
        if self.config.slot_coupling == 'shared_microbe':
            coupling = shared_microbe_coupling(stages[0]['attention'], stages[1]['attention'],
                banks[0]['endpoints'], banks[1]['endpoints'], banks[0]['valid'], banks[1]['valid'], nodes.shape[1])
            exchanged = exchange_slots(self.split_heads(stages[0]['slots']).float(),
                self.split_heads(stages[1]['slots']).float(), coupling, self.config.slot_coupling_strength)
            for stage, slot_heads in zip(stages, exchanged):
                stage['slots'] = slot_heads.transpose(1, 2).reshape_as(stage['slots']).to(nodes.dtype)
        for bank_id, (bank, stage) in enumerate(zip(banks, stages)):
            slots = stage['slots']
            slot_keys = self.split_heads(self.stage2_key[bank_id](slots))
            slot_values = self.split_heads(self.stage2_value[bank_id](slots))
            second_logits = (node_queries.float() @ slot_keys.float().transpose(-1, -2)) / scale
            if trace:
                semantic_parts.append(second_logits)
            if self.config.topology_bias == 'additive':
                correction, details = self.topology_correction(stage, bank, nodes, query)
                second_logits = second_logits + correction
            else:
                details = {}
            allowed = node_valid & bank['valid'].any(1)[:, None]
            if self.config.variant in ('V3', 'V4'):
                allowed = allowed & (types != (2 if bank_id == 0 else 0))
            masks.append(allowed[:, None, :, None].expand_as(second_logits))
            logits_parts.append(second_logits)
            value_parts.append(slot_values.float())
            if trace:
                traces.append({**bank, 'stage1_attention': stage['attention'], 'topology': stage['topology'],
                               'stage1_allocation': stage['allocation'], **details,
                               'degree': stage['degree'], 'slot_queries': stage['slot_queries'], 'slots': slots,
                               'second_logits': second_logits})
        second_mask = torch.cat(masks, -1)
        second_logits = torch.cat(logits_parts, -1)
        prior = None
        if self.config.topology_bias == 'log_prior':
            log_prior, prior = topology_log_prior([stage['topology'] for stage in stages], masks,
                                                  self.config.topology_smoothing)
            second_logits = second_logits + self.config.lambda_topo * log_prior
        second_attention = masked_softmax(second_logits, second_mask)
        delta = (second_attention @ torch.cat(value_parts, 2)).transpose(1, 2).reshape_as(nodes)
        updated = self.norm(nodes + self.dropout(self.output(delta.to(nodes.dtype))))
        readable = second_mask.any(-1).any(1)
        updated = torch.where(readable[:, :, None], updated, nodes)
        updated = updated * node_valid[:, :, None]
        if self.config.evidence_readout == 'post_feedback':
            facts = self.encode_facts(updated, incidence, query, match, valid)
        information = {'relation_banks': traces, 'stage2_attention': second_attention,
                       'readable_nodes': readable} if trace else {}
        if trace:
            information.update({'slot_coupling': coupling, 'topology_prior': prior,
                                'stage2_logits': second_logits, 'fact_tokens': facts,
                                'stage2_semantic_logits': torch.cat(semantic_parts, -1),
                                'stage2_mask': second_mask})
        return updated, facts, information


class QELHG(TCHyperNet):
    def __init__(self, dimensions, sizes, facts, config):
        super().__init__(dimensions, sizes, facts, config)
        if config.variant != 'V0':
            self.layers[1] = LatentFactLayer(config, self.layers[1].fact_encoder)
        self.profile_events = None

    def mark_stage(self, name):
        if self.profile_events is not None:
            if self.facts.is_cuda:
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                self.profile_events.append((name, event))
            else:
                self.profile_events.append((name, time.perf_counter()))

    def legal_reservoir(self, queries, reservoir):
        if self.config.relation_masking != 'strict_dm_ms':
            return reservoir
        facts = self.facts[reservoir.long().clamp_min(0)]
        dm = (facts[:, :, :2] == queries[:, None, :2]).all(-1)
        ms = (facts[:, :, 1:] == queries[:, None, 1:]).all(-1)
        return reservoir.masked_fill(dm | ms, -1)

    def propagate(self, nodes, incidence, query, match, valid, node_valid, types, selected, trace):
        if self.config.variant == 'V0':
            return super().propagate(nodes, incidence, query, match, valid, node_valid, types, selected, trace)
        initial_nodes = nodes
        if self.config.ablation != 'wo_qeh':
            qeh_query = torch.zeros_like(query) if self.config.ablation == 'wo_qc' else query
            qeh_match = torch.zeros_like(match) if self.config.ablation == 'wo_qc' else match
            nodes, _ = self.layers[0](nodes, incidence, qeh_query, qeh_match, valid, node_valid)
        qeh_nodes = nodes
        if self.config.ablation == 'wo_qil':
            facts = self.layers[1].encode_facts(nodes, incidence, query, match, valid)
            information = {'initial_nodes': initial_nodes, 'qeh_nodes': qeh_nodes,
                           'second_layer_nodes': nodes, 'relation_banks': []} if trace else {}
            return nodes, facts, information
        if self.config.checkpoint_latent and self.training and not trace:
            def recompute(current_nodes, current_query):
                updated_nodes, fact_tokens, _ = self.layers[1](
                    current_nodes, incidence, current_query, match, valid, node_valid, types, False)
                return updated_nodes, fact_tokens

            nodes, facts = activation_checkpoint(recompute, nodes, query, use_reentrant=False, preserve_rng_state=True)
            information = {}
        else:
            nodes, facts, information = self.layers[1](nodes, incidence, query, match, valid, node_valid, types, trace)
        if trace:
            information['initial_nodes'] = initial_nodes
            information['qeh_nodes'] = qeh_nodes
            information['second_layer_nodes'] = nodes
            for bank in information['relation_banks']:
                bank['source_fact_ids'] = selected.masked_fill(~valid, -1)
        return nodes, facts, information
