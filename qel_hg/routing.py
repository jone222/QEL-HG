import torch


def topology_log_prior(topologies, masks, smoothing):
    probabilities = []
    for topology, mask in zip(topologies, masks):
        uniform = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
        support = topology.float() * mask
        total = support.sum(-1, keepdim=True)
        conditional = torch.where(total > 0, support / total.clamp_min(1e-30), uniform)
        probabilities.append((1 - smoothing) * conditional + smoothing * uniform)
    probability = torch.cat(probabilities, -1)
    probability = probability / probability.sum(-1, keepdim=True).clamp_min(1e-30)
    log_probability = torch.where(probability > 0, probability.clamp_min(1e-30).log(), 0)
    return log_probability, probability


def shared_microbe_coupling(dm_attention, ms_attention, dm_endpoints, ms_endpoints,
                            dm_valid, ms_valid, node_count):
    support = []
    degrees = []
    for attention, endpoints, valid, microbe_role in (
            (dm_attention, dm_endpoints, dm_valid, 1),
            (ms_attention, ms_endpoints, ms_valid, 0)):
        batch, heads, slots, relations = attention.shape
        microbe = endpoints[:, :, microbe_role]
        values = attention.transpose(-1, -2) * valid[:, None, :, None]
        indices = microbe[:, None, :, None].expand(batch, heads, relations, slots)
        support.append(attention.new_zeros(batch, heads, node_count, slots).scatter_add(2, indices, values))
        degrees.append(attention.new_zeros(batch, node_count).scatter_add(1, microbe, valid.to(attention.dtype)))
    degree = degrees[0] + degrees[1]
    coupling = support[0].transpose(-1, -2) @ (support[1] / degree[:, None, :, None].clamp_min(1))
    return coupling


def exchange_slots(dm_slots, ms_slots, coupling, strength):
    dm_weights = coupling / coupling.sum(-1, keepdim=True).clamp_min(1e-30)
    reverse = coupling.transpose(-1, -2)
    ms_weights = reverse / reverse.sum(-1, keepdim=True).clamp_min(1e-30)
    return dm_slots + strength * (dm_weights @ ms_slots), ms_slots + strength * (ms_weights @ dm_slots)
