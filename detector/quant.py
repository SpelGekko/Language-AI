import json

import torch
from safetensors.torch import load_file, save_file


GROUP = 64


def _q4_ok(t):
    return t.dim() == 2 and t.numel() >= 4096 and t.shape[1] % GROUP == 0


def _q4(t):
    w = t.reshape(t.shape[0], -1, GROUP)
    scale = (w.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-12)
    q = (torch.round(w / scale).clamp(-7, 7) + 8).to(torch.uint8).reshape(t.shape[0], -1)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), scale.half().reshape(t.shape[0], -1)


def _unpack4(packed):
    q = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.int8)
    q[:, 0::2] = (packed & 15).to(torch.int8) - 8
    q[:, 1::2] = (packed >> 4).to(torch.int8) - 8
    return q


def _dequant(q, s):
    if s.dim() == 1:
        return q.float().view(q.shape[0], -1).mul_(s.float()[:, None]).view(q.shape)
    return q.float().view(q.shape[0], -1, GROUP).mul_(s.float()[:, :, None]).view(q.shape)


def save_int8(model, path, bits=8):
    path.mkdir(parents=True, exist_ok=True)
    tensors, seen = {}, {}
    for name, t in model.state_dict().items():
        t = t.detach().float().cpu()
        key = t.data_ptr()
        if key in seen:
            tensors[name + "::tied"] = torch.zeros(0)
            seen_name = seen[key]
            tensors[name + "::tied"] = torch.tensor(list(seen_name.encode()), dtype=torch.uint8)
            continue
        seen[key] = name
        if bits == 4 and _q4_ok(t):
            tensors[name + "::q4"], tensors[name + "::s4"] = _q4(t)
        elif t.dim() >= 2 and t.numel() >= 4096:
            flat = t.reshape(t.shape[0], -1)
            scale = (flat.abs().amax(1, keepdim=True) / 127.0).clamp_min(1e-12)
            q = torch.round(flat / scale).clamp(-127, 127).to(torch.int8)
            tensors[name + "::q"] = q.reshape(t.shape).contiguous()
            tensors[name + "::s"] = scale.half().reshape(-1)
        else:
            tensors[name] = t.half().contiguous()
    save_file(tensors, str(path / "weights_int8.safetensors"))


def load_int8_state(path):
    raw = load_file(str(path / "weights_int8.safetensors"))
    state, tied = {}, {}
    for k, v in raw.items():
        if k.endswith("::q"):
            name = k[:-3]
            s = raw[name + "::s"].float()
            state[name] = (v.float().reshape(v.shape[0], -1) * s[:, None]).reshape(v.shape)
        elif k.endswith("::q4"):
            state[k[:-4]] = _dequant(_unpack4(v), raw[k[:-4] + "::s4"])
        elif k.endswith("::s") or k.endswith("::s4"):
            continue
        elif k.endswith("::tied"):
            tied[k[:-6]] = bytes(v.tolist()).decode()
        else:
            state[k] = v.float()
    for name, src in tied.items():
        state[name] = state[src]
    return state


@torch.no_grad()
def load_int8_into(model, path):
    from safetensors import safe_open
    targets = model.state_dict()
    with safe_open(str(path / "weights_int8.safetensors"), framework="pt") as f:
        keys = set(f.keys())
        used = set()
        for name, t in targets.items():
            if name + "::q" in keys:
                t.copy_(f.get_tensor(name + "::q"))
                s = f.get_tensor(name + "::s").float()
                t.view(t.shape[0], -1).mul_(s[:, None])
                used.update([name + "::q", name + "::s"])
            elif name + "::q4" in keys:
                t.copy_(_dequant(_unpack4(f.get_tensor(name + "::q4")), f.get_tensor(name + "::s4")))
                used.update([name + "::q4", name + "::s4"])
            elif name in keys:
                t.copy_(f.get_tensor(name).float())
                used.add(name)
            elif name + "::tied" in keys:
                used.add(name + "::tied")
            elif "position_ids" in name or "token_type_ids" in name:
                continue
            else:
                raise RuntimeError(f"no stored weights for {name}")
        unused = keys - used
        if unused:
            raise RuntimeError(f"stored weights not used by the model: {sorted(unused)[:5]}")


class Int8Linear(torch.nn.Module):

    def __init__(self, q, s, bias):
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("s", s.float())
        self.bias = None if bias is None else torch.nn.Parameter(bias, requires_grad=False)
        self.out_features, self.in_features = q.shape

    def forward(self, x):
        return torch.nn.functional.linear(x, _dequant(self.q, self.s), self.bias)


@torch.no_grad()
def load_int8_lowmem(model_class, path):
    from safetensors import safe_open
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(path)
    with torch.device("meta"):
        model = model_class.from_config(config)
    model.eval()
    with safe_open(str(path / "weights_int8.safetensors"), framework="pt") as f:
        keys = set(f.keys())
        used = set()

        def get(name):
            if name + "::q" in keys:
                used.update([name + "::q", name + "::s"])
                q = f.get_tensor(name + "::q")
                s = f.get_tensor(name + "::s").float()
                return (q.float().view(q.shape[0], -1) * s[:, None]).view(q.shape)
            if name + "::q4" in keys:
                used.update([name + "::q4", name + "::s4"])
                return _dequant(_unpack4(f.get_tensor(name + "::q4")), f.get_tensor(name + "::s4"))
            used.add(name)
            return f.get_tensor(name).float()

        for parent_name, parent in list(model.named_modules()):
            for child_name, child in list(parent.named_children()):
                name = f"{parent_name}.{child_name}" if parent_name else child_name
                if isinstance(child, torch.nn.Linear) and name + ".weight::q" in keys:
                    used.update([name + ".weight::q", name + ".weight::s"])
                    bias = get(name + ".bias") if child.bias is not None else None
                    setattr(parent, child_name, Int8Linear(
                        f.get_tensor(name + ".weight::q"), f.get_tensor(name + ".weight::s"), bias))
                elif isinstance(child, torch.nn.Linear) and name + ".weight::q4" in keys:
                    used.update([name + ".weight::q4", name + ".weight::s4"])
                    bias = get(name + ".bias") if child.bias is not None else None
                    setattr(parent, child_name, Int8Linear(
                        _unpack4(f.get_tensor(name + ".weight::q4")), f.get_tensor(name + ".weight::s4"), bias))
        for module_name, module in model.named_modules():
            for p_name, p in list(module._parameters.items()):
                if p is not None and p.is_meta:
                    name = f"{module_name}.{p_name}" if module_name else p_name
                    module._parameters[p_name] = torch.nn.Parameter(get(name), requires_grad=False)
            for b_name, b in list(module._buffers.items()):
                if b is not None and b.is_meta:
                    if b_name == "position_ids":
                        module._buffers[b_name] = torch.arange(b.shape[-1]).expand(b.shape)
                    elif b_name == "token_type_ids":
                        module._buffers[b_name] = torch.zeros(b.shape, dtype=torch.long)
                    else:
                        raise RuntimeError(f"cannot rebuild buffer {module_name}.{b_name}")
        unused = keys - used
        if unused:
            raise RuntimeError(f"stored weights not used by the model: {sorted(unused)[:5]}")
    return model


@torch.no_grad()
def int8_roundtrip_(model, bits=8):
    seen = set()
    for t in model.state_dict().values():
        if not t.is_floating_point() or t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        if bits == 4 and _q4_ok(t):
            packed, scale = _q4(t.detach().float().cpu())
            t.copy_(_dequant(_unpack4(packed), scale).to(t.device))
        elif t.dim() >= 2 and t.numel() >= 4096:
            flat = t.view(t.shape[0], -1)
            scale = (flat.abs().amax(1, keepdim=True) / 127.0).clamp_min(1e-12)
            q = torch.round(flat / scale).clamp(-127, 127)
            flat.copy_(q * scale.half().float())
        else:
            t.copy_(t.half().float())
