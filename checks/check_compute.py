# SPDX-License-Identifier: Apache-2.0
"""Compare the shared DiT fork and decoder buffer with the original arithmetic."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.nn import functional as F

from flash_hq import decoder, solver
from flash_hq._runtime.backend.pytorch import dit_tower as tower


def layer(attention):
    # Position-dependent mixers expose mistakes in reversed scans.
    item = SimpleNamespace(input_layernorm=Mock(side_effect=lambda x: x * .75),
                           refiner_key=torch.randn(3, 4), refiner_value=torch.randn(3, 4),
                           refiner_scale=torch.tensor(.125), post_attention_layernorm=torch.tanh,
                           mlp=lambda x: x * .25)
    if attention:
        item.self_attn = Mock(side_effect=lambda x, **kw: (x.roll(1, 1) * .1, None))
        item.self_attn.q_proj = nn.Linear(4, 8)
        item.self_attn.q_norm = nn.Identity()
        item.self_attn.head_dim = 4
    else:
        gdn = item.linear_attn = Mock(side_effect=lambda x: x.cumsum(1) * .1)
        gdn.key_dim = gdn.head_k_dim = 4
        gdn.in_proj_qkv = nn.Linear(4, 12, bias=False)
        gdn.conv1d = nn.Conv1d(4, 4, 1, groups=4)
        gdn.causal_conv1d_fn = None
    return item


def original(item, hidden, positions, reverse, start, enabled):
    norm = item.input_layernorm(hidden)
    if hasattr(item, "self_attn"):
        mixed, query = tower._attention_with_query(item.self_attn, norm, positions, None)
    else:
        mixed, query = tower._gdn_with_query(item.linear_attn, norm if reverse is None else norm[:, reverse])
        if reverse is not None:
            mixed, query = mixed[:, reverse], query[:, reverse]
    update = tower._refiner_attention(query[:, start:].transpose(1, 2), item.refiner_key[None],
                                      item.refiner_value[None], "sdpa").transpose(1, 2).flatten(2)
    scale = item.refiner_scale if enabled else item.refiner_scale * 0.
    audio = mixed[:, start:] + (scale * update).to(mixed.dtype)
    residual = hidden + torch.cat((mixed[:, :start], audio), dim=1)
    return residual + item.mlp(item.post_attention_layernorm(residual))


class Compute(unittest.TestCase):
    def same_bits(self, got, ref):
        self.assertEqual((got.shape, got.dtype), (ref.shape, ref.dtype))
        self.assertTrue(torch.equal(got.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)))

    @torch.inference_mode()
    def test_disabled_skips_query_attention_and_concatenation(self):
        h = torch.randn(1, 7, 4)
        positions = (torch.ones_like(h), torch.zeros_like(h))
        for attention, reverse in ((False, None), (False, torch.arange(6, -1, -1)), (True, None)):
            item = layer(attention)
            ref = original(item, h, positions, reverse, 3, False)
            with patch.object(tower, "_attention_with_query", side_effect=AssertionError), \
                 patch.object(tower, "_gdn_with_query", side_effect=AssertionError), \
                 patch.object(tower, "_refiner_attention", side_effect=AssertionError), \
                 patch.object(torch, "cat", side_effect=AssertionError):
                got = tower._refiner_layer(item, h, positions, None, reverse, 3, "sdpa", enabled=False)
            self.same_bits(got, ref)

    @torch.inference_mode()
    def test_layer_18_is_mixed_once_before_the_fork(self):
        layers = [lambda x, **kw: x] * 18 + [layer(i % 4 == 3) for i in range(18, 24)]
        tr = SimpleNamespace(layers=layers, norm=nn.Identity(), attention="sdpa")
        net = SimpleNamespace(transformer=tr, target_proj=nn.Linear(4, 2), proj_in=nn.Conv1d(4, 4, 1),
                              t_embed=lambda t: t.expand(1, 4), proj_out=nn.Conv1d(4, 4, 1), flow_head=nn.Identity())
        positions = (torch.ones(1, 7, 4), torch.zeros(1, 7, 4))
        reverse = torch.arange(6, -1, -1)
        prepared = (torch.randn(1, 2, 4), torch.randn(4, 2), torch.randn(4, 4), positions, reverse)
        entry = solver._stem(net, torch.randn(4, 4), torch.tensor([.5]), prepared)
        got = [solver._tail(net, entry, enabled) for enabled in (True, False)]
        self.assertEqual(layers[18].input_layernorm.call_count, 1)
        self.assertEqual(layers[18].linear_attn.call_count, 1)
        self.assertEqual(layers[19].self_attn.call_count, 2)
        self.assertFalse(torch.equal(*got))
        for enabled, actual in zip((True, False), got):
            h = entry[0]
            for i in range(18, 24):
                rev = reverse if i % 2 and hasattr(layers[i], "linear_attn") else None
                h = original(layers[i], h, positions, rev, 3, enabled)
            self.same_bits(actual, F.linear(h[0, -4:], net.proj_out.weight[:, :, 0].T, net.proj_out.bias))

    def test_real_endpoints_in_place(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for bins in (2, 11, 2049):
                x = torch.randn(2, 7, bins, dtype=torch.complex64, device=device).transpose(1, 2)
                x.real[:, -1] = -0.
                im = x.imag.clone()
                im[:, 0] = im[:, -1] = 0.
                ref = torch.complex(x.real, im)
                self.assertIs(decoder.real_endpoints(x, inplace=True), x)
                self.same_bits(x, ref)

    def test_decode_passes_the_owned_buffer_to_istft(self):
        spec = torch.full((2, 2049, 8), 1 + 2j)
        with patch.object(decoder, "ola", return_value=spec), \
             patch.object(decoder, "istft_center_true", return_value=torch.zeros(2, 3840)) as istft:
            decoder.decode(SimpleNamespace(device="cpu", window=None), torch.zeros(2, 128))
        self.assertIs(istft.call_args.args[0], spec)
        self.assertEqual(int(spec[:, [0, -1]].imag.count_nonzero()), 0)
