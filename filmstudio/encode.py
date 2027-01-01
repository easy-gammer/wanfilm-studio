import html
import json
import os
import re


def prompt_clean(text):
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except Exception:
        pass
    text = html.unescape(html.unescape(str(text)))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def encode_prompts(prompts, model_dir, out_path, batch_size=8, max_len=512):
    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel
    ids = list(prompts.keys())
    tok = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(model_dir, subfolder="text_encoder",
                                          torch_dtype=torch.float16, low_cpu_mem_usage=True)
    te = te.to("cuda").eval()
    out = {}
    with torch.no_grad():
        for i in range(0, len(ids), batch_size):
            chunk = ids[i:i + batch_size]
            texts = [prompt_clean(prompts[s]) for s in chunk]
            ti = tok(texts, padding="max_length", max_length=max_len, truncation=True,
                     add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
            input_ids, mask = ti.input_ids.cuda(), ti.attention_mask.cuda()
            seq_lens = mask.gt(0).sum(dim=1).long()
            emb = te(input_ids, mask).last_hidden_state.to(dtype=torch.float16)
            emb = [u[:v] for u, v in zip(emb, seq_lens)]
            emb = torch.stack([torch.cat([u, u.new_zeros(max_len - u.size(0), u.size(1))]) for u in emb], dim=0)
            assert emb.ndim == 3 and emb.shape[1] == max_len, "unexpected embed shape %s" % (tuple(emb.shape),)
            for s, e in zip(chunk, emb):
                out[s] = e.unsqueeze(0).to("cpu").contiguous()
    torch.save(out, out_path)
    del te
    torch.cuda.empty_cache()
    return out


def load_or_encode_prompts(prompts, model_dir, out_path, batch_size=8, max_len=512, log=print):
    import torch
    if os.path.exists(out_path):
        try:
            emb = torch.load(out_path, map_location="cpu", weights_only=True)
            if all(k in emb for k in prompts.keys()):
                log("embeds cached: %d prompts in %s" % (len(prompts), out_path))
                return emb
        except Exception as ex:
            log("embeds cache unreadable (%r), re-encoding" % (ex,))
    t0 = __import__("time").time()
    emb = encode_prompts(prompts, model_dir, out_path, batch_size=batch_size, max_len=max_len)
    shapes = list({tuple(v.shape) for v in emb.values()})
    log("encoded %d prompts in %.1fs shapes %s -> %s" % (len(emb), __import__("time").time() - t0, shapes, out_path))
    return emb
