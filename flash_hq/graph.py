# SPDX-License-Identifier: Apache-2.0
# Modified for Flash HQ: explicit validation, per-instance resource checks, private runtime.
"""Replay the fixed-shape GDN blocks without changing the KV length, kernels or sampler.

One fresh unpadded Transformers DynamicCache per prefix. Clone the same 24 recurrent
and eight KV slots as Stage 1. Only the three consecutive GDN layers between full
attention layers use CUDA graphs. The two boundaries still use the released inject().
"""
import copy
from types import SimpleNamespace
from contextlib import contextmanager
import torch
from transformers import DynamicCache
from ._runtime.backend.pytorch.loop_boundary import inject
import logging

log = logging.getLogger(__name__).debug

class DecodeStep:
    def __init__(self, service, tick=None):
        self.tick = tick
        self.svc = service
        self.net = service.model
        self.model = self.net.model
        self.groups = []
        self.batch = None
        self.current = None
        self.checked = []
        self.full = self.net.forward
        self.calls = 0
        if not (len(self.model.layers)==32):
            raise RuntimeError("Incompatible CUDA graph, model or cache")
        if not (list(service.config.layer_types)==(["linear_attention"]*3+["full_attention"])*8):
            raise RuntimeError("Incompatible CUDA graph, model or cache")
        if not (service.config._attn_implementation in ("sdpa","eager")):
            raise RuntimeError("Incompatible CUDA graph, model or cache")

    @staticmethod
    def states(cache):
        for layer in cache.layers:
            if hasattr(layer,"conv_states"):
                if not (layer.has_previous_state[0] and not layer.record_past):
                    raise RuntimeError("Incompatible CUDA graph, model or cache")
                yield layer.conv_states[0]
                yield layer.recurrent_states[0]

    def _capture(self, cache, size):
        self.batch = size
        self.static = DynamicCache(config=self.svc.config)
        for j,layer in enumerate(cache.layers):
            if j%4!=3:
                self.static.layers[j]=copy.deepcopy(layer)
        if not (len(list(self.states(self.static)))==48):
            raise RuntimeError("Incompatible CUDA graph, model or cache")
        # All layers here ignore RoPE. Attention and the boundary position table
        # remain eager so they see the actual position and the actual KV length.
        def block(x,k):
            for j in range(k,k+3):
                layer=self.model.layers[j]
                if j in (8,16):
                    layer=layer.layer
                x=layer(x,position_embeddings=None,position_ids=None,attention_mask=None,
                        past_key_values=self.static,use_cache=True)
            return x
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for k in range(0,32,4):
                x=torch.zeros((size,1,self.svc.config.hidden_size),dtype=self.svc.dtype,device=self.svc.device)
                for _ in range(2):
                    block(x,k)
                g=torch.cuda.CUDAGraph()
                stream.synchronize()
                g.capture_begin()
                try:
                    out=block(x,k)
                finally:
                    g.capture_end()
                self.groups.append((g,x,out))
        torch.cuda.current_stream().wait_stream(stream)
        log("CUDA graphs for %d rows, dynamic attention", size)

    def attach(self, cache, size):
        if self.batch is None:
            self._capture(cache,size)
        if not (self.batch==size):
            raise RuntimeError("Incompatible CUDA graph, model or cache")
        if cache is self.current:
            return
        for dst,src in zip(self.states(self.static),self.states(cache),strict=True):
            if not (dst.shape==src.shape and dst.dtype==src.dtype):
                raise RuntimeError("Incompatible CUDA graph, model or cache")
            dst.copy_(src)
        for j in range(32):
            if j%4!=3:
                cache.layers[j]=self.static.layers[j]
        self.current=cache

    def step(self, inputs, cache):
        size=inputs.shape[0]
        if not (inputs.shape==(size,1)):
            raise RuntimeError("Incompatible CUDA graph, model or cache")
        self.attach(cache,size)
        past=cache.get_seq_length()
        x=self.model.embed_tokens(inputs)
        pos=(torch.arange(1,device=x.device)+past).view(1,1,1).expand(4,size,1)
        rope=self.model.rotary_emb(x,pos[1:])
        loop=self.net.loop_injection
        for j,(graph,buf,out) in enumerate(self.groups):
            if j==2:
                write=(x@loop.projection.T)*loop.scale
                x=inject(loop.initial_state[past:past+1].to(x.dtype),loop.decay,write,loop.ortho_eps)
            elif j==4:
                x=inject(x,loop.decay,write,loop.ortho_eps)
            buf.copy_(x)
            graph.replay()
            x=self.model.layers[4*j+3](out,position_embeddings=rope,position_ids=pos[0],
                    past_key_values=cache,use_cache=True,attention_mask=None)
        self.calls+=1
        return self.net.lm_head(self.model.norm(x))

    def checked_step(self,inputs,cache):
        # Use a clone for eager verification. Both paths see identical preceding state.
        other=copy.deepcopy(cache)
        ref=self.full(input_ids=inputs,**{self.svc.cache_keyword:other},use_cache=True,logits_to_keep=1).logits
        actual=self.step(inputs,cache)
        delta=(actual.float()-ref.float()).abs()
        gdn=all(torch.equal(a,b) for a,b in zip(self.states(other),self.states(cache),strict=True))
        kv=all(torch.equal(a.keys,b.keys) and torch.equal(a.values,b.values)
               for a,b in zip(other.layers[3::4],cache.layers[3::4]))
        result=dict(batch=inputs.shape[0],length=cache.get_seq_length(),max_abs=float(delta.max()),
                    gdn_exact=gdn,kv_exact=kv,logits_exact=torch.equal(actual,ref))
        self.checked.append(result)
        if not (result["logits_exact"] and gdn and kv):
            raise RuntimeError(f"CUDA graph differs from eager output: {result}")
        log("Verified against eager forward %s", result)
        return actual

    @contextmanager
    def use(self,verify=True):
        """Only intercept one-token calls after a fresh official prefill."""
        def forward(input_ids=None,**kwargs):
            cache=kwargs.get(self.svc.cache_keyword)
            if input_ids.shape[1]!=1 or cache is None or not cache.get_seq_length():
                self.current=None
                return self.full(input_ids=input_ids,**kwargs)
            if not (kwargs["use_cache"] and kwargs["logits_to_keep"]==1):
                raise RuntimeError("Incompatible CUDA graph, model or cache")
            if self.tick and self.calls % 32 == 0:
                self.tick()
            run=self.checked_step if verify and self.calls in (0,17,700) else self.step
            return SimpleNamespace(logits=run(input_ids,cache))
        try:
            self.net.forward=forward
            yield self
        finally:
            self.net.forward=self.full
            self.current=None
