"""
Text-generation endpoint for a Kev backbone (adapter off) on Modal, used as the step writer for kev_cot/run_chain.py.

  GEN_MODEL=Qwen/Qwen3.5-4B-Base modal deploy kev_cot/gen_modal.py
  -> https://<workspace>--kev-backbone-gen.<region>.modal.run   POST /generate
     {"prompt", "n", "sample", "max_new_tokens", "stop"} -> {"texts": [...]}

Bearer auth with the same Modal secret as the Kev endpoint (kev-serve-key / KEV_API_KEY). Versions are the Kev
lockfile's (transformers 5.17.0, torch 2.8.0) with the fla/triton pair that loads Qwen3.5 on Kev's own image.
Weights are cached on the kev-hf-cache volume. Scales to zero after 5 idle minutes.
"""

import os

import modal

GEN_MODEL = os.environ.get("GEN_MODEL", "Qwen/Qwen3.5-4B-Base")
GEN_APP = os.environ.get("GEN_APP", "kev-backbone")
GEN_MAX = os.environ.get("GEN_MAX", "8")                  # max GPU containers      # second model: GEN_APP=kev-teacher GEN_MODEL=Qwen/Qwen3.5-4B
image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install("torch==2.8.0", "transformers==5.17.0", "accelerate==1.15.0", "tokenizers==0.23.2",
                    "huggingface-hub==1.32.0", "fastapi[standard]")
    .uv_pip_install("flash-linear-attention==0.5.2", "triton==3.7.1")
    .env({"HF_HOME": "/hf", "GEN_MODEL": GEN_MODEL, "GEN_APP": GEN_APP, "GEN_MAX": GEN_MAX, "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
          "TRITON_CACHE_DIR": "/hf/triton-cache"})
)
app = modal.App(GEN_APP)
hf = modal.Volume.from_name("kev-hf-cache", create_if_missing=True)


@app.cls(image=image, gpu=os.environ.get("GEN_GPU", "L40S"), volumes={"/hf": hf}, timeout=600,
         scaledown_window=300, startup_timeout=900, max_containers=int(GEN_MAX), secrets=[modal.Secret.from_name("kev-serve-key")])
@modal.concurrent(max_inputs=1)   # HF generate serialises on one GPU: scale out instead
class Gen:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(GEN_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, dtype=torch.bfloat16).to("cuda").eval()
        hf.commit()

    @modal.asgi_app(label=f"{GEN_APP}-gen")
    def web(self):
        from fastapi import FastAPI, Header, HTTPException
        api = FastAPI()

        @api.get("/health")
        def health():
            return {"model": GEN_MODEL}

        @api.post("/generate")
        def generate(body: dict, authorization: str = Header(default="")):
            if authorization != f"Bearer {os.environ['KEV_API_KEY']}":
                raise HTTPException(401)
            n, sample = int(body.get("n", 1)), bool(body.get("sample", False))
            kw = dict(do_sample=True, temperature=0.8, top_p=0.95, num_return_sequences=n) if sample else dict(do_sample=False)
            ids = self.tok(body["prompt"], return_tensors="pt").to("cuda")
            with self.torch.no_grad():
                out = self.model.generate(**ids, max_new_tokens=int(body.get("max_new_tokens", 90)),
                                          pad_token_id=self.tok.eos_token_id, stop_strings=body.get("stop") or None,
                                          tokenizer=self.tok, **kw)
            L = ids["input_ids"].shape[1]
            return {"texts": [self.tok.decode(o[L:], skip_special_tokens=True) for o in out]}

        @api.post("/readout")
        def readout(body: dict, authorization: str = Header(default="")):
            """Reasoning-to-readout (arXiv 2610.03935): optionally reason first, then read p(label) at the token after
            'The correct answer is (', restricted to the option labels. chat=True uses the chat template
            (thinking on/off); chat=False uses the raw text (base models). n sampled chains are returned separately."""
            if authorization != f"Bearer {os.environ['KEV_API_KEY']}":
                raise HTTPException(401)
            torch, tok = self.torch, self.tok
            labels, think, n = body["labels"], bool(body.get("think", False)), int(body.get("n", 1))
            suffix = "The correct answer is ("
            if body.get("chat", True):
                prefix = tok.apply_chat_template([{"role": "user", "content": body["user"]}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=think)
            else:
                prefix = body["user"]
            label_ids = [tok.encode(l, add_special_tokens=False)[0] for l in labels]
            chains = [""] * n
            if think:
                ids = tok(prefix, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out = self.model.generate(**ids, max_new_tokens=int(body.get("max_new_tokens", 1536)), do_sample=True,
                                              temperature=0.6, top_p=0.95, top_k=20, num_return_sequences=n,
                                              pad_token_id=tok.eos_token_id, stop_strings=["</think>"], tokenizer=tok)
                L = ids["input_ids"].shape[1]
                chains = [tok.decode(o[L:], skip_special_tokens=False).replace(tok.eos_token or "", "").replace(tok.pad_token or "\0", "")
                          for o in out]
            res = []
            for c in chains:
                finished = "</think>" in c
                c = c.split("</think>")[0]
                text = prefix + (c + "\n</think>\n\n" if think else "") + suffix
                ids = tok(text, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    logits = self.model(**ids).logits[0, -1].float()
                p = torch.softmax(logits[label_ids], dim=0).tolist()
                res.append({"probs": p, "finished": finished, "chain_tokens": len(tok.encode(c)) if think else 0,
                            "chain": c if think else ""})   # full chain (was truncated to 1,500 chars)
            return {"chains": res}

        return api
