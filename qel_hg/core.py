import math
from types import SimpleNamespace

import torch
from torch import nn

from .encoder import EntityEncoder
from .config import ModelConfig


def network(input_dim, hidden_dim, output_dim, dropout, normalized=False):
    modules = [nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, output_dim)]
    if normalized:
        modules.append(nn.LayerNorm(output_dim))
    return nn.Sequential(*modules)


def gather_nodes(nodes, indices):
    return nodes.gather(1, indices.reshape(indices.shape[0], -1).unsqueeze(-1).expand(-1, -1, nodes.shape[-1]))


class ConditionalFactLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_dim
        self.hidden = hidden
        self.heads = config.attention_heads
        self.fact_encoder = network(4 * hidden + 3, 2 * hidden, hidden, config.dropout, True)
        self.node_queries = nn.Linear(hidden, hidden, bias=False)
        self.fact_keys = nn.Linear(hidden, 3 * hidden, bias=False)
        self.fact_values = nn.Linear(hidden, 3 * hidden, bias=False)
        self.query_context = nn.Linear(hidden, hidden, bias=False)
        self.node_update = network(2 * hidden, 2 * hidden, hidden, config.dropout)
        self.node_norm = nn.LayerNorm(hidden)

    def encode_facts(self, nodes, incidence, query, match, valid):
        batch, count = incidence.shape[:2]
        endpoints = gather_nodes(nodes, incidence).reshape(batch, count, 3 * self.hidden)
        inputs = torch.cat((endpoints, query[:, None].expand(-1, count, -1), match.to(endpoints.dtype)), -1)
        return self.fact_encoder(inputs) * valid.unsqueeze(-1)

    def adjust_fact_logits(self, logits, incidence, valid):
        return logits

    def forward(self, nodes, incidence, query, match, valid, node_valid):
        batch, count = incidence.shape[:2]
        token = self.encode_facts(nodes, incidence, query, match, valid)
        positions = incidence.reshape(batch, -1)
        queries = gather_nodes(self.node_queries(nodes), positions).reshape(batch, count, 3, self.heads, -1)
        keys = self.fact_keys(token).reshape(batch, count, 3, self.heads, -1)
        logits = (queries * keys).sum(-1).float() / math.sqrt(self.hidden // self.heads)
        logits = self.adjust_fact_logits(logits, incidence, valid)
        logits = logits.reshape(batch, 3 * count, self.heads)
        edge_valid = valid[:, :, None].expand(-1, -1, 3).reshape(batch, -1)
        logits = logits.masked_fill(~edge_valid.unsqueeze(-1), -1e9)
        segment_indices = positions.unsqueeze(-1).expand(-1, -1, self.heads)
        maximum = torch.full((batch, nodes.shape[1], self.heads), -1e9, device=nodes.device)
        maximum.scatter_reduce_(1, segment_indices, logits, reduce='amax', include_self=True)
        mass = torch.exp(logits - maximum.gather(1, segment_indices)) * edge_valid.unsqueeze(-1)
        normalizer = torch.zeros_like(maximum).scatter_add_(1, segment_indices, mass)
        attention = mass / normalizer.gather(1, segment_indices).clamp_min(1e-12)
        values = self.fact_values(token).reshape(batch, 3 * count, self.heads, -1)
        weighted = (values.float() * attention.unsqueeze(-1)).reshape(batch, 3 * count, self.hidden)
        messages = torch.zeros((batch, nodes.shape[1], self.hidden), device=nodes.device)
        messages.scatter_add_(1, positions.unsqueeze(-1).expand(-1, -1, self.hidden), weighted)
        update = self.node_update(torch.cat((nodes, messages.to(nodes.dtype)), -1))
        updated = self.node_norm(nodes + update + self.query_context(query)[:, None])
        return updated * node_valid.unsqueeze(-1), token


class TCHyperNet(nn.Module):
    def __init__(self, dimensions, sizes, facts, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        self.config.validate()
        config = self.config
        hidden = config.hidden_dim
        self.hidden = hidden
        self.sizes = tuple(map(int, sizes))
        offsets = torch.tensor([0, self.sizes[0], self.sizes[0] + self.sizes[1]], dtype=torch.long)
        self.register_buffer('offsets', offsets, persistent=False)
        self.register_buffer('facts', torch.as_tensor(facts, dtype=torch.long), persistent=False)
        encoder_config = SimpleNamespace(feature_projection_dim=config.projection_dim,
                                         entity_hidden_dim=hidden, dropout=config.dropout)
        self.encoder = EntityEncoder(dimensions, encoder_config)
        self.interactions = nn.ModuleList([nn.Linear(hidden, config.interaction_rank, bias=False) for _ in range(3)])
        self.interaction_output = nn.Linear(config.interaction_rank, hidden)
        self.query_encoder = network(7 * hidden, 2 * hidden, hidden, config.dropout, True)
        self.type_embedding = nn.Embedding(3, hidden)
        self.query_role_embedding = nn.Parameter(torch.randn(3, hidden) / math.sqrt(hidden))
        self.condition = nn.Linear(hidden, hidden)
        self.initial_norm = nn.LayerNorm(hidden)
        self.layers = nn.ModuleList([ConditionalFactLayer(config) for _ in range(config.message_layers)])
        self.evidence_query = nn.Linear(hidden, hidden, bias=False)
        self.evidence_key = nn.Linear(hidden, hidden, bias=False)
        self.pair_encoders = nn.ModuleList([network(6 * hidden, 2 * hidden, hidden, config.dropout, True) for _ in range(3)])
        self.gate = network(hidden + 6, hidden, 1, config.dropout)
        self.decoder = nn.Sequential(nn.Linear(5 * hidden, 256), nn.GELU(), nn.Dropout(config.dropout),
                                     nn.Linear(256, 128), nn.GELU(), nn.Dropout(config.dropout))
        self.output = nn.Linear(128, 1)

    def encode(self, data):
        return torch.cat(self.encoder(data.features, data.masks), 0)

    def select_facts(self, reservoir, blocked=None):
        valid = reservoir >= 0
        if blocked is not None and blocked.numel():
            valid = valid & ~torch.isin(reservoir, blocked)
        positions = torch.arange(reservoir.shape[1], device=reservoir.device).expand_as(reservoir)
        priority = positions + (~valid) * reservoir.shape[1]
        selected = priority.topk(self.config.support_facts, dim=1, largest=False, sorted=True).indices
        selected_valid = valid.gather(1, selected)
        return reservoir.gather(1, selected).long().clamp_min(0), selected_valid

    def legal_reservoir(self, queries, reservoir):
        return reservoir

    def propagate(self, nodes, incidence, query, match, valid, node_valid, types, selected, trace):
        for layer in self.layers:
            nodes, _ = layer(nodes, incidence, query, match, valid, node_valid)
        return nodes, None, {}

    def mark_stage(self, name):
        pass

    def adjust_pool_logits(self, scores, incidence, valid):
        return scores

    def prepare_layout(self, queries, reservoir, blocked=None):
        reservoir = self.legal_reservoir(queries, reservoir)
        selected, valid = self.select_facts(reservoir, blocked)
        batch, count = selected.shape
        query_global = queries.long() + self.offsets
        raw_facts = self.facts[selected]
        fact_global = raw_facts + self.offsets
        sentinel = sum(self.sizes)
        fact_global = fact_global.masked_fill(~valid[:, :, None], sentinel)
        all_global = torch.cat((query_global, fact_global.reshape(batch, -1)), 1)
        ordered, permutation = all_global.sort(dim=1, stable=True)
        changes = torch.cat((torch.ones((batch, 1), device=queries.device, dtype=torch.long),
                             (ordered[:, 1:] != ordered[:, :-1]).long()), 1)
        group_ids = changes.cumsum(1) - 1
        local = torch.empty_like(group_ids).scatter_(1, permutation, group_ids)
        local_global = torch.full_like(ordered, sentinel)
        local_global.scatter_reduce_(1, group_ids, ordered, reduce='amin', include_self=True)
        node_valid = local_global != sentinel
        incidence = local[:, 3:].reshape(batch, count, 3)
        match = (raw_facts == queries[:, None]) & valid[:, :, None]
        return {'selected': selected, 'valid': valid, 'local': local[:, :3],
                'local_global': local_global, 'node_valid': node_valid,
                'incidence': incidence, 'match': match}

    def forward(self, queries, reservoir, encoded, blocked=None, trace=False, layout=None):
        self.mark_stage('start')
        if layout is None:
            layout = self.prepare_layout(queries, reservoir, blocked)
        elif self.training or blocked is not None:
            raise ValueError('Cached layouts are only allowed for fixed evaluation without batch masks')
        selected, valid = layout['selected'], layout['valid']
        local, local_global = layout['local'], layout['local_global']
        node_valid, incidence, match = layout['node_valid'], layout['incidence'], layout['match']
        query_global = queries.long() + self.offsets
        drug, microbe, disease = encoded[query_global].unbind(1)
        triple_interaction = self.interaction_output(self.interactions[0](drug) * self.interactions[1](microbe)
                                                      * self.interactions[2](disease))
        query = self.query_encoder(torch.cat((drug, microbe, disease, drug * microbe, microbe * disease,
                                             drug * disease, triple_interaction), -1))
        padded_encoded = torch.cat((encoded, encoded.new_zeros(1, self.hidden)), 0)
        nodes = padded_encoded[local_global]
        types = ((local_global >= self.sizes[0]).long() + (local_global >= self.sizes[0] + self.sizes[1]).long()).clamp_max(2)
        markers = (local_global[:, :, None] == query_global[:, None]).to(nodes.dtype)
        if getattr(self.config, 'ablation', 'none') == 'wo_qc':
            markers = torch.zeros_like(markers)
            initial_condition = torch.zeros_like(query)
        else:
            initial_condition = self.condition(query)
        role_vectors = markers @ self.query_role_embedding.to(nodes.dtype)
        nodes = self.initial_norm(nodes + self.type_embedding(types).to(nodes.dtype) + role_vectors
                                  + initial_condition[:, None]) * node_valid.unsqueeze(-1)
        self.mark_stage('local_graph_ready')
        nodes, fact_tokens, propagation_trace = self.propagate(
            nodes, incidence, query, match, valid, node_valid, types, selected, trace)
        self.mark_stage('messages_ready')
        if fact_tokens is None:
            fact_tokens = self.layers[-1].encode_facts(nodes, incidence, query, match, valid)
        scores = (self.evidence_query(query)[:, None] * self.evidence_key(fact_tokens)).sum(-1).float() / math.sqrt(self.hidden)
        scores = self.adjust_pool_logits(scores, incidence, valid)
        scores = scores.masked_fill(~valid, -1e9)
        attention = torch.softmax(scores, -1) * valid
        attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-12)
        evidence = (attention.unsqueeze(-1).to(fact_tokens.dtype) * fact_tokens).sum(1)
        quality = torch.stack((valid.float().mean(1), node_valid.float().mean(1),
                               (match[:, :, 0] & match[:, :, 1]).float().mean(1),
                               (match[:, :, 1] & match[:, :, 2]).float().mean(1),
                               (match[:, :, 0] & match[:, :, 2]).float().mean(1),
                               match.float().mean((1, 2))), -1)
        gate = torch.sigmoid(self.gate(torch.cat((query, quality.to(query.dtype)), -1)))
        gate = gate * valid.any(1, keepdim=True)
        evidence_residual = evidence * gate
        endpoints = gather_nodes(nodes, local[:, :3])
        final_drug, final_microbe, final_disease = endpoints.unbind(1)
        pairs = []
        for encoder, first, second, third in zip(self.pair_encoders,
                                               (final_drug, final_microbe, final_drug),
                                               (final_microbe, final_disease, final_disease),
                                               (disease, drug, microbe)):
            pairs.append(encoder(torch.cat((first, second, first * second, torch.abs(first - second), third, query), -1)))
        decoded = self.decoder(torch.cat((query, *pairs, evidence_residual), -1))
        with torch.autocast(device_type=queries.device.type, enabled=False):
            logits = self.output(decoded.float()).squeeze(-1)
        result = {'logits': logits, 'gate': gate.squeeze(-1), 'evidence_count': valid.sum(1),
                  'evidence_residual': evidence_residual, 'quality': quality}
        if trace:
            result.update({'selected_fact_ids': selected.masked_fill(~valid, -1), 'attention': attention,
                           'query': query, 'local_node_ids': local_global, 'incidence': incidence})
            result.update(propagation_trace)
        self.mark_stage('end')
        return result
