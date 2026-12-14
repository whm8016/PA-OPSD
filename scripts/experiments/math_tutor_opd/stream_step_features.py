"""Evaluate each step only after it arrives, reusing prior causal attention keys and values."""
import torch
from torch.nn import functional as F


@torch.inference_mode()
def stream_steps(reader, question, steps):
    if not isinstance(question,str) or not question.strip() or not steps:
        raise ValueError("expected a question and at least one step")
    cache = None
    hidden = []
    seen = 0
    for step in steps:
        if not isinstance(step,str) or "\n" in step or "\r" in step:
            raise ValueError("expected one step string at a time")
        ids, _, flags = reader.prepare(question, step, reader.tok, "\n")
        if seen:
            # The upstream step encoder tokenizes every step separately from the prompt.
            ids = ids[prompt_size:]
        else:
            prompt_size = len(reader.tok.encode(reader.tok.bos_token + question + "\n"))
        assert sum(flags)==1 and flags[-1] and ids
        seen += len(ids)
        if seen > reader.net.config.max_position_embeddings:
            raise ValueError("public input exceeds the published context length")
        value = reader.net(input_ids=torch.tensor([ids]),past_key_values=cache,use_cache=True)
        cache = value.past_key_values
        assert cache.get_seq_length()==seen
        hidden.append(value.last_hidden_state[0,-1].float().clone())
    h = torch.stack(hidden)
    return h, F.linear(h,reader.w,reader.b).flatten()
