---
title: "Quantizing Your Own Fine-Tuned Model with llama.cpp"
date: 2026-01-20
updated: 2026-02-05
tags:
  - machine-learning
  - llm
  - quantization
  - inference
categories:
  - Machine Learning
---

My fine-tuned TinyLlama took 2.1 GB as an FP16 GGUF and generated about 45 tokens per second on my M2 MacBook. Quantized to Q4_K_M, the file was 668 MB and generation went to about 85 tokens per second. Nobody uploads a Q4_K_M of your custom checkpoint to Hugging Face, so if you fine-tune, this is a step you do yourself. Here's the pipeline, the numbers, and the part I haven't measured yet.

<!-- more -->

<!-- toc -->

## What I'm quantizing

The model is the TinyLlama 1.1B checkpoint I merged in [the merging post](/2025/11/26/merging-lora-serving-locally/): a LoRA fine-tune that answers "Describe X in structured format." with a JSON object, saved as safetensors in `output/merged/` together with its tokenizer. If you want the theory behind the quantization types below, I covered it in [the previous post](/2026/01/05/quantization-making-small-models-smaller/). The short version: Q4_K_M stores most weights in 4 bits with a scale and minimum per small block, and keeps a few sensitive tensors at 6 bits.

The code for this post is at [github.com/mrrostam/blog-code/quantize](https://github.com/mrrostam/blog-code/tree/main/quantize).

## Setting up llama.cpp

You need the C++ tools for quantizing and benchmarking, and the Python dependencies for the converter:

```bash
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build          # Metal is on by default on Apple Silicon
# cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON   # on Linux with an NVIDIA GPU
cmake --build llama.cpp/build --config Release -j
pip install -r llama.cpp/requirements.txt
mkdir -p output/gguf
```

I build with `-S`/`-B` instead of `cd`-ing into the repo so every later command runs from the project root.

## Why start with an FP16 GGUF?

`llama-quantize` takes a GGUF file as input, not safetensors. So the first step only changes the container and casts weights to float16; nothing is quantized yet:

```bash
python llama.cpp/convert_hf_to_gguf.py output/merged/ \
    --outfile output/gguf/model-f16.gguf \
    --outtype f16
```

I used this FP16 file as the baseline for every comparison, and generated every quantized variant from it. That way, any difference between two variants comes from the quantization type alone, not from a different conversion path.

## Building seven quantized models

All seven variants come from the same FP16 file:

```bash
for quant in Q8_0 Q6_K Q5_K_M Q4_K_M Q4_0 Q3_K_M Q2_K; do
    ./llama.cpp/build/bin/llama-quantize \
        output/gguf/model-f16.gguf \
        "output/gguf/model-${quant}.gguf" \
        "$quant"
done
```

Each run took a few seconds for this 1.1B model. These quant types are round-to-nearest, so there's no calibration dataset and no GPU involved; it runs on the CPU. (llama.cpp can optionally use an importance matrix computed from sample text to improve low-bit quants, which I didn't use here.)

## How much smaller and faster?

| Quant | Size |
|-------|------|
| FP16 | 2.1 GB |
| Q8_0 | 1.1 GB |
| Q6_K | 893 MB |
| Q5_K_M | 782 MB |
| Q4_K_M | 668 MB |
| Q4_0 | 616 MB |
| Q3_K_M | 535 MB |
| Q2_K | 432 MB |

Q4_K_M is about 3x smaller than FP16, and Q2_K is nearly 5x smaller. Notice that Q4_K_M is bigger than Q4_0 even though both are "4-bit". That's the mixed precision: Q4_K_M upgrades some tensors to 6 bits.

For speed I benchmarked FP16 against Q4_K_M with `llama-bench`, processing a 512-token prompt and generating 128 tokens, with all layers offloaded to the GPU (`-ngl 99`):

```bash
for f in output/gguf/model-f16.gguf output/gguf/model-Q4_K_M.gguf; do
    echo "=== $(basename $f) ==="
    ./llama.cpp/build/bin/llama-bench -m "$f" -p 512 -n 128 -ngl 99
done
```

On my M2 MacBook:

| Quant | Prompt eval (tok/s) | Generation (tok/s) |
|-------|--------------------|--------------------|
| FP16 | ~350 | ~45 |
| Q4_K_M | ~800 | ~85 |

Those are two different workloads. Prompt evaluation processes all 512 tokens in parallel and went from about 350 to 800 tokens per second, roughly 2.3x. Generation produces one token at a time and went from about 45 to 85, roughly 1.9x. Generating a token means reading every weight once, so it's limited mostly by how fast weights come out of memory, and smaller weights help directly. Prompt processing does much more arithmetic per weight read, so the gain there also depends on how efficient the dequantizing kernels are. On different hardware, both ratios will change.

## Does it still produce correct JSON?

This is the question I care about, and I haven't measured it. The sizes and speeds above say nothing about whether the fine-tuning survived quantization.

It's also not enough to check that the output parses. The merged model (in fp32, before conversion) already answers "Describe Go" with `"features": ["dynamic typing", "interpreter"]`, which is valid JSON with the right fields and wrong facts. So a quantized model has three ways to get worse: stop producing JSON, produce JSON with missing or wrong fields, or produce well-formed JSON with different (possibly worse) values.

Here's the evaluation I'd run, as a sketch. It sends the same held-out prompts to each GGUF through `llama-cli` with greedy decoding and the training prompt template, and counts the three outcomes separately:

```python
# Sketch: compare quantized variants on held-out prompts
import json, subprocess

TEMPLATE = "### Instruction:\n{q}\n\n### Response:\n"
REQUIRED = {"name": str, "category": str, "features": list}

def run(model, question):
    out = subprocess.run(
        ["./llama.cpp/build/bin/llama-cli", "-m", model, "-p", TEMPLATE.format(q=question),
         "-n", "128", "--temp", "0", "-no-cnv"],  # flag names vary across llama.cpp versions
        capture_output=True, text=True).stdout
    return out.split("### Response:\n", 1)[-1].strip()

def score(text, reference):
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return "not_json"
    if not all(isinstance(obj.get(k), t) for k, t in REQUIRED.items()):
        return "bad_schema"
    return "correct" if obj == reference else "wrong_values"
```

Run that over a few dozen held-out topics for FP16 and each quant, and you have a table of parse rate, schema rate and exact-match rate against model size. The interesting result is the point where the counts start to drop. For a 1.1B model I'd expect Q8_0 to match FP16 and Q2_K to visibly degrade, but that's a guess until it's run, and small models can be more fragile under quantization than big ones.

## Which version would I actually use?

Going by size and speed alone, Q4_K_M: a third of the FP16 file and nearly twice the generation speed on my machine. Until I've run the quality check above, I'd treat that as provisional, and keep Q8_0 as the safe fallback.

To use it from Ollama, the Modelfile has to reproduce the training template. With only a `FROM` line, Ollama may wrap the prompt in a different format, and a format mismatch would look exactly like quantization damage:

```text
FROM ./output/gguf/model-Q4_K_M.gguf
TEMPLATE """### Instruction:
{{ .Prompt }}

### Response:
"""
PARAMETER temperature 0
```

```bash
ollama create my-json-model -f Modelfile
ollama run my-json-model "Describe Kafka in structured format."
```

Ollama also serves an HTTP API on `localhost:11434` (`/api/generate`), which is handy if you want to run the evaluation above against a live server instead of `llama-cli`.

## What's next

A JSON parser will happily accept an answer that says Go is dynamically typed, and that mistake was there before I touched quantization. Measuring whether a smaller model is worse needs evaluations that look at the answers, not loss curves or file sizes. That's the subject of the next post in this series, *Evaluating LLMs Beyond Loss Curves*.

## References

1. [llama.cpp](https://github.com/ggml-org/llama.cpp) and its [quantization README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
2. [Ollama Modelfile reference](https://docs.ollama.com/modelfile)
3. [GGUF format specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
