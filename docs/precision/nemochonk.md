# NemoChonk Nano fidelity and expert placement

The two measurements answer different questions. Full logits check the decoder's agreement with the source
weights. A separate set of requests checks which experts are useful to keep in VRAM. Neither measurement
scores whether an answer is correct.

## Credits and method

Credit to [danil-van](https://huggingface.co/danil-van) for publishing the paired
full-vocabulary comparison, the four holdout prompts and the four additional prompts.
The [holdout](https://huggingface.co/danil-van/NemoChonk-Nano-95B-A7B-MC-GGUF/blob/6899640ae6a3acf99de1b1b4def7f3c988c56ed0/holdout-fidelity.json)
and [extra check](https://huggingface.co/danil-van/NemoChonk-Nano-95B-A7B-MC-GGUF/blob/6899640ae6a3acf99de1b1b4def7f3c988c56ed0/metrics.json)
supply the inputs and expected position counts. The reference logits and all Basalt scores
were computed independently for this release. The conversion preserves native MXFP4 experts
and uses no MC scale search or MC weights.

The baseline is [devteapot's Mistral 5 CPU implementation in ds4 at 0454c459](https://github.com/devteapot/ds4/tree/0454c459cdbdb96d93840a2940fce86502085d61)
with BF16 dense matrices, native MXFP4 experts, and the converter's FP32 exceptions. It uses
[Mistral's original preview checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
The test follows [danil-van's paired test](https://huggingface.co/danil-van/NemoChonk-Nano-95B-A7B-MC-GGUF#quality).
It evaluates both decoders on the same token IDs, including the final position of every prompt.
It does not compare against the hosted API or a full-precision model with unquantized experts.

| Input set | Positions | BF16 cache top-1 | BF16 mean KL | FP8 cache top-1 | FP8 mean KL |
|---|---:|---:|---:|---:|---:|
| Published holdout | 125 | 124/125 | 0.000460 | 123/125 | 0.001936 |
| Published extra check | 62 | 62/62 | 0.000237 | 62/62 | 0.001133 |
| Additional inputs | 218 | 217/218 | 0.000128 | 212/218 | 0.001746 |
| All 16 inputs | 405 | 403/405 | 0.000247 | 397/405 | 0.001711 |

The published sets cover English, Russian, Python and JSON. Eight additional prompts cover German,
French, Spanish, Japanese, Chinese, arithmetic, SQL and tool arguments. The longest input is 34 tokens.
The KL direction is reference to Basalt, in nats, over all 262,144 tokens per row. The average gives
each row equal weight. The score uses FP64 log-softmax on the recorded FP32 logits.
The two cache modes use the same model weights. All prompts run without speculation. These short
checks do not exercise sparse selection beyond 2,048 positions, vision, sustained generation or tool use.
Rerunning BF16 with the shipped profile gave byte-identical FP32 logits across all 405 rows.
The V2 pack with only the embedded profile reproduced those logits byte for byte.

### Reproduce

From the repository root, use a test environment with Python 3.12 and NumPy. Keep the two JSON
files below in a working directory called `evaluation`. The inputs come from the pinned test files.
Only the text and expected row counts are used, never another build's predictions.

```sh
mkdir -p evaluation
from=https://huggingface.co/danil-van/NemoChonk-Nano-95B-A7B-MC-GGUF/raw/6899640ae6a3acf99de1b1b4def7f3c988c56ed0
curl -fLsS "$from/holdout-fidelity.json" -o evaluation/danil-holdout.json
curl -fLsS "$from/metrics.json" -o evaluation/danil-extra.json
git init evaluation/ds4
git -C evaluation/ds4 fetch --depth 1 https://github.com/devteapot/ds4.git 0454c459cdbdb96d93840a2940fce86502085d61
git -C evaluation/ds4 checkout --detach FETCH_HEAD
make -C evaluation/ds4 -j8 cpu
python tests/models/nemochonk/ds4_reference.py --ds4 evaluation/ds4 --checkpoint /models/Nano --out evaluation/reference.gguf
python tests/models/nemochonk/quality.py --work evaluation reference --ds4 evaluation/ds4/ds4 --gguf evaluation/reference.gguf --jobs 4
```

The ds4 build and reference execution use Linux or WSL. Its stock converter expects floating-point
expert input. The adapter in `ds4_reference.py` instead moves each E8M0 scale in front of its 32 E2M1
codes and changes the nibble pairing from adjacent values to the two 16-value halves. It checks the
mapping in reverse. The original codes and scales are preserved. The inference source is unchanged.
Allow 55.8 GiB for the temporary reference and about 1.2 GiB for the three sets of logits.

The reference step runs ds4's raw tokenizer and writes `tokens.tsv`. Basalt reads that exact manifest.
This avoids introducing a tokenizer difference into a numerical test. Run the following on the GPU host
with the same evaluation directory and a [test build](../models/nemochonk.md). On Linux drop `.exe`.

```sh
cmake --build build --target nemochonk_quality
build/nemochonk_quality.exe Nano.basalt evaluation/tokens.tsv evaluation/bf16.f32 bf16 -
build/nemochonk_quality.exe Nano.basalt evaluation/tokens.tsv evaluation/fp8.f32 fp8 -
python tests/models/nemochonk/quality.py --work evaluation score --logits evaluation/bf16.f32 --out evaluation/bf16.json
python tests/models/nemochonk/quality.py --work evaluation score --logits evaluation/fp8.f32 --out evaluation/fp8.json
```

Each GPU pass uses Basalt's native single-row decode, starting the state over for every input.
The last argument is an explicit expert profile or `-` to use the embedded ranking when available.
Without either, this test uses neutral placement. The scorer records
input and logit hashes, per-position top IDs and divergences, and per-prompt summaries.

## Expert profile

The shipped profile uses the first user turns of a deterministic sample of
[Basalt's public calibration corpus](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/e14d1967ab5158458babf2b79c894667b6df20f5).
The script decodes the corpus's existing token IDs with the matching Qwen vocabulary, then renders
user text and tool schemas with Nano's own chat template. It discards the original assistant turns.
Nano generates up to 96 greedy tokens per request. No generated tool requests are executed.

The sample includes 14 chat, 12 coding, 11 reasoning, 17 multilingual and 10 tool requests.
The 64 requests used 6,829 prompt tokens and produced 5,796 tokens. Frequency counts cover both
prompt and generated tokens. The profile ranks all 14,336 pairs globally, independently of initial placement.
The 16 held-out requests come from the same five categories with
distinct first turns. No quality-test text is used to tune the placement.

On an RTX 5090 at its 575 W limit, four fresh engine processes ran in A, B, B, A order.
A was the original round-robin placement and B loaded the shipped profile automatically.
Each run used BF16 KV, 4,480 device expert slots, no speculation and no swaps. This
isolates the initial order. All 768 generated token IDs matched across the four runs.

| Initial order | Decode expert hits | Decode tokens/s | Mean load time |
|---|---:|---:|---:|
| Round-robin | 31.11% | 29.37 | 26.82 s |
| Shipped profile | 65.72% | 46.46 | 27.40 s |

Rates pool the two runs per order. Load time includes engine startup, reported separately
from generation. Actual benefits depend on the prompt distribution, available VRAM and
how much the adaptive tier has already learned.

With live adaptation and MTP (`--spec 4`, 3,584 device slots), one additional pair of runs
measured 55.1% hits and 41.4 tokens/s with the original order, and 62.2% hits and 45.2 tokens/s
with the profile. The first request's hit rates were 28.8% and 65.7% respectively. The
generated token hashes matched for each prompt across all six runs.

### Reproduce the ranking

Use a fresh directory, a local full Basalt pack, and the fork's server environment. The vocabulary
files are data only. No external tokenizer code is loaded.

```sh
mkdir -p placement
curl -fLsS https://huggingface.co/datasets/jesdga/basalt-quality-v2/resolve/e14d1967ab5158458babf2b79c894667b6df20f5/qwen4-35b-a3b/corpus.jsonl -o placement/cal-source.jsonl
q=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8
curl -fLsS "$q/tiktoken.model" -o placement/tiktoken.model
curl -fLsS "$q/tokenizer_config.json" -o placement/tokenizer_config.json
python tests/models/nemochonk/calibrate.py --work placement --model Nano.basalt prepare
python tests/models/nemochonk/calibrate.py --work placement --model Nano.basalt learn
python tests/models/nemochonk/calibrate.py --work placement --model Nano.basalt prior
python tests/models/nemochonk/calibrate.py --work placement --model Nano.basalt profile
python tests/models/nemochonk/calibrate.py --work placement --model Nano.basalt auto
```

The `prior` run uses the initial round-robin order. The `profile` run loads the newly learned
`placement/nano.prof`. The `auto` run checks automatic discovery in `data/profiles`. The default
measurement pins 4,480 expert slots, turns adaptation off, and generates up to 48 tokens on each
held-out request. Add `--adapt` to measure with live swaps, and `--name` to keep each run separately.
Use the same budget for both sides. Check generated token hashes before comparing rates.
For the secondary check with MTP and live swaps, run `prior` and `auto` with
`--adapt --spec 4 --slots 128` and separate `--name` values.
