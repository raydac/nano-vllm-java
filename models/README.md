# External model weights (not packaged in the JAR / not committed)

## Qwen3-0.6B (default)

**Linux / macOS**

```bash
./models/download-qwen3-0.6b.sh
```

**Windows** (PowerShell or Command Prompt; needs `curl.exe`, included on Windows 10+)

```powershell
.\models\download-qwen3-0.6b.ps1
```

```bat
models\download-qwen3-0.6b.cmd
```

Creates `models/Qwen3-0.6B/` (~1.5GB). Used by default when no model path is set.

Qwen3 also loads from a **single `.gguf`** (`general.architecture=qwen3`). The script fetches the Q8_0 file from
[Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) (Apache 2.0, not gated, ~570MB):

```bash
./models/download-qwen3-0.6b-gguf.sh
```

Windows: `.\models\download-qwen3-0.6b-gguf.ps1` or `models\download-qwen3-0.6b-gguf.cmd`.

Creates `models/Qwen3-0.6B-Q8_0.gguf`. Pass that path to `LlmModelFactory.make`. Weights stay packed until a matmul
dequantizes a row.

## Jeff-Qwen3.5-0.8B (optional)

Text checkpoint of a Qwen3.5-0.8B fine-tune. Apache 2.0, ungated. The script skips the vision files
and the Jeff readout head. Chat and `toJev()` use the causal language model.

```bash
./models/download-jeff-qwen3.5-0.8b.sh
```

Windows: `.\models\download-jeff-qwen3.5-0.8b.ps1` or `models\download-jeff-qwen3.5-0.8b.cmd`.

Creates `models/Jeff-Qwen3.5-0.8B/` (~1.7GB).

Sample: `nano-vllm-java-samples` → `com.igormaznitsa.nanollvm.samples.RussianCheckersHelloWorld`
(Russian draughts: you pick a colour, this checkpoint plays the other).

## Gemma3-270M (optional)

Instruction-tuned text Gemma 3 (270M). **License-gated** on Hugging Face — accept terms at
https://huggingface.co/google/gemma-3-270m-it then authenticate (`huggingface-cli login` or `HF_TOKEN`).

```bash
export HF_TOKEN=hf_...   # if needed
./models/download-gemma3-270m.sh
```

Windows: `.\models\download-gemma3-270m.ps1` or `models\download-gemma3-270m.cmd`.

Creates `models/Gemma3-270M/`.

## EmbeddingGemma-300M (optional, embeddings)

[google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) — bidirectional Gemma 3 text encoder (300M) with mean pooling and two dense maps. The result is one L2-normalized vector (768 values). **License-gated** on Hugging Face — accept terms at that page, then authenticate (`huggingface-cli login` or `HF_TOKEN`). About **1.2 GB**.

```bash
export HF_TOKEN=hf_...   # if needed
./models/download-embeddinggemma-300m.sh
```

Windows: `.\models\download-embeddinggemma-300m.ps1` or `models\download-embeddinggemma-300m.cmd`.

Creates `models/EmbeddingGemma-300M/`.

```java
try (LlmModel model = LlmModelFactory.make(Path.of("models/EmbeddingGemma-300M"))) {
  LlmOutEmbedding query = model.generate(
    LlmInText.of("task: search result | query: hello world"), LlmModality.EMBEDDING);
  LlmOutEmbedding passage = model.generate(
    LlmInText.of("title: none | text: hello world"), LlmModality.EMBEDDING);
}
```

The library does not add those prefixes. Retrieval, clustering, and classification each have their own prefix in `config_sentence_transformers.json`. The first 512, 256, or 128 values can be kept and normalized again when a shorter vector is enough. Pass the folder to `EmbeddingsHelloWorld` to print a vector; that sample adds the search-query prefix when the folder name contains `embeddinggemma`.

## BitNet b1.58 2B (optional, chat)

[microsoft/bitnet-b1.58-2B-4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) — packed 1.58-bit chat weights (MIT, not gated). About **1.2 GB** on disk. Loading expands the ternary matrices to float32, so use about **12 GB** of heap. Chat turns use the Llama 3 header format from the tokenizer.

```bash
./models/download-bitnet-b1.58-2b-4t.sh
```

Windows: `.\models\download-bitnet-b1.58-2b-4t.ps1` or `models\download-bitnet-b1.58-2b-4t.cmd`.

Creates `models/bitnet-b1.58-2B-4T/`.

## BitNet embedding 0.6B (optional, embeddings)

[microsoft/bitnet-embedding-0.6b](https://huggingface.co/microsoft/bitnet-embedding-0.6b) — Qwen3-backbone BitNet embeddings in one I2_S GGUF (MIT, not gated). About **410 MB**. The vector is the last token, then L2-normalized (1024 values). Put the task prefix on a query yourself; documents do not need one. The library appends the end-of-sequence token. The Gemma-backbone 270M file is not loaded.

```bash
./models/download-bitnet-embedding-0.6b.sh
```

Windows: `.\models\download-bitnet-embedding-0.6b.ps1` or `models\download-bitnet-embedding-0.6b.cmd`.

Creates `models/bitnet-embeddings-0.6b-bf16-i2_s.gguf`.

## Gemma4-E2B-IT-QAT-Mobile (optional)

[google/gemma-4-E2B-it-qat-mobile-transformers](https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers)
— instruction-tuned Gemma 4 E2B, QAT mobile (`wNa8o8`) safetensors. Apache 2.0, ungated. About **2.3 GB**.
Default **16 GB heap** in [`.mvn/jvm.config`](../.mvn/jvm.config) is the intended headroom.

```bash
./models/download-gemma4-e2b-qat-mobile.sh
```

Windows: `.\models\download-gemma4-e2b-qat-mobile.ps1` or `models\download-gemma4-e2b-qat-mobile.cmd`.

Creates `models/Gemma4-E2B-IT-QAT-Mobile/`. Resume-safe (`curl -C -`). Optional `HF_TOKEN` if Hugging Face
rate-limits you.

`LlmModelFactory.make` loads this folder as **text-only** chat (packed QAT). Vision and audio towers in the
same checkpoint are unused.

## LFM2.5-2.6B GGUF (optional)

Hybrid Liquid LFM2 checkpoint as a single GGUF file. Weights stay packed in RAM (dequant on matmul); default
**~16 GB heap** in [`.mvn/jvm.config`](../.mvn/jvm.config) is safe headroom for KV / activations.

```bash
./models/download-lfm2.5-2.6b-gguf.sh
```

Windows: `.\models\download-lfm2.5-2.6b-gguf.ps1` or `models\download-lfm2.5-2.6b-gguf.cmd`.

Creates `models/LFM2.5-2.6B-Q4_K_M.gguf`.

## Ornith-1.5-9B GGUF (optional, smallest quant)

[AtomicChat/Ornith-1.5-9B-GGUF](https://huggingface.co/AtomicChat/Ornith-1.5-9B-GGUF) — Qwen3.5 text
(`general.architecture=qwen35`) plus a separate vision projector. MIT, not gated. The scripts fetch the
**smallest** file, `Ornith-1.5-9B-AD-IQ2_XXS-IQ1_M.gguf` (~2.8 GB). The model card measures about 54%
top-1 agreement with BF16 for that file; larger quants are in the same repository. The vision projector
(`mmproj-*.gguf`) is not downloaded.

```bash
./models/download-ornith-1.5-9b-gguf.sh
```

Windows: `.\models\download-ornith-1.5-9b-gguf.ps1` or `models\download-ornith-1.5-9b-gguf.cmd`.

Creates `models/Ornith-1.5-9B-AD-IQ2_XXS-IQ1_M.gguf`. `LlmModelFactory.make` loads that file as
Qwen3.5 text chat. The vision projector is not part of this file. Weights stay packed; the default
16 GB heap is the headroom used for this size.

## Tiny-LLM-ONNX (optional, Llama ONNX demo)

[onnx-community/Tiny-LLM-ONNX](https://huggingface.co/onnx-community/Tiny-LLM-ONNX) — ~10M Llama, ONNX weights under
`onnx/`. Tokenizer files are pulled from [arnir0/Tiny-LLM](https://huggingface.co/arnir0/Tiny-LLM). Uses fp32
`onnx/model.onnx` (quantized community files are ignored by the loader).

```bash
./models/download-tiny-llm-onnx.sh
```

Windows: `.\models\download-tiny-llm-onnx.ps1` or `models\download-tiny-llm-onnx.cmd`.

Creates `models/Tiny-LLM-ONNX/`.

Sample: `nano-vllm-java-samples` → `com.igormaznitsa.nanollvm.samples.NextTokenHelloWorld`
(encode a seed, print the next tokens, continue the text). Use `generate(LlmInText, TEXT)` /
`generateTokenIds`, not chat templates.

## SmolLM2-135M-Instruct-ONNX (optional, Llama ChatML ONNX)

[onnx-community/SmolLM2-135M-Instruct-ONNX](https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX) —
instruct-tuned SmolLM2 (~135M, ChatML). Downloads `onnx/model_fp16.onnx` (~270 MiB; quantized `*_q4*` /
`*_int8*` files are ignored). For plain completion (not chat), see
[onnx-community/SmolLM2-135M-ONNX](https://huggingface.co/onnx-community/SmolLM2-135M-ONNX) instead.

```bash
./models/download-smollm2-135m-instruct-onnx.sh
```

Windows: `.\models\download-smollm2-135m-instruct-onnx.ps1` or `models\download-smollm2-135m-instruct-onnx.cmd`.

Creates `models/SmolLM2-135M-Instruct-ONNX/`.

## gte-small GGUF (optional, embeddings)

[ChristianAzinn/gte-small-gguf](https://huggingface.co/ChristianAzinn/gte-small-gguf) — Alibaba GTE-small as GGUF
(**BERT embedding / feature extraction**, not a causal chat model). Scripts fetch the **smallest** quant
(`gte-small.Q2_K.gguf`, ~25 MB). MIT license; no HF gate.

```bash
./models/download-gte-small-gguf.sh
```

Windows: `.\models\download-gte-small-gguf.ps1` or `models\download-gte-small-gguf.cmd`.

Creates `models/gte-small.Q2_K.gguf`. Context length up to 512 tokens.

Load like any other model, then embed:

```java
try (LlmModel model = LlmModelFactory.make(Path.of("models/gte-small.Q2_K.gguf"))) {
  LlmOutEmbedding v = model.generate(LlmInText.of("hello world"), LlmModality.EMBEDDING);
}
```

Sample: pass this GGUF to `EmbeddingsHelloWorld` if you want a tiny English checkpoint instead of E5.
Prefer `LLM.builder` for the shared matmul pool; do not use chat.

## multilingual-e5-small ONNX (optional, embeddings)

[intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) — multilingual E5
(BERT encoder, XLM-RoBERTa Unigram tokenizer, 94 languages). Hugging Face **safetensors BERT is not
loaded** by this library; the scripts fetch `onnx/model.onnx` (fp32, ~470 MB) plus tokenizer sidecars.
MIT license; no HF gate. Skip quantized `*_qint8*` / OpenVINO files.

```bash
./models/download-multilingual-e5-small.sh
```

Windows: `.\models\download-multilingual-e5-small.ps1` or `models\download-multilingual-e5-small.cmd`.

Creates `models/multilingual-e5-small/`. Context length up to 512 tokens. E5 expects prefixes
`query: …` and `passage: …`.

```java
try (LlmModel model = LlmModelFactory.make(Path.of("models/multilingual-e5-small"))) {
  LlmOutEmbedding v = model.generate(LlmInText.of("query: hello world"), LlmModality.EMBEDDING);
}
```

Prefer `LLM.builder` for the shared matmul pool; do not use chat. Sample:
`nano-vllm-java-samples` → `com.igormaznitsa.nanollvm.samples.EmbeddingsHelloWorld`
(default folder; non-retrieval texts get `query: `).

## xlm-roberta-base ONNX (optional, embeddings)

[FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) — multilingual
XLM-RoBERTa encoder (94 languages, fill-mask checkpoint). Hugging Face **safetensors is not
loaded**; the scripts fetch Hub `model.onnx` (~1.9 GB fp32) and save it as `onnx/model.onnx` so
the folder matches other ONNX layouts. MIT license; no HF gate. Optional `HF_TOKEN` if Hugging Face
rate-limits the large file.

```bash
./models/download-xlm-roberta-base.sh
```

Windows: `.\models\download-xlm-roberta-base.ps1` or `models\download-xlm-roberta-base.cmd`.

Creates `models/xlm-roberta-base/`. Context length up to 512 tokens. Mean-pooled embeddings via
`generate(LlmInText, EMBEDDING)` — not a dedicated sentence-embedding model like E5 (no
`query:` / `passage:` prefixes). Raw cosine between unrelated strings is often ~0.99
(anisotropy). In `Example`, pick **Classify** after load, teach `label | text` (or `/demo` /
`/load nano-vllm-java-samples/classify-labels.example.txt`), then predict — a centered prototype
probe, not a sequence-classification head.

```java
try (LlmModel model = LlmModelFactory.make(Path.of("models/xlm-roberta-base"))) {
  LlmOutEmbedding v = model.generate(LlmInText.of("hello world"), LlmModality.EMBEDDING);
}
```

Prefer `LLM.builder` for the shared matmul pool; do not use chat.

## whisper-base / whisper-tiny (optional, speech-to-text)

[openai/whisper-base](https://huggingface.co/openai/whisper-base) (~290 MB) and
[openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) (~150 MB) — Hugging Face
**safetensors** Whisper (`config.json` + `model.safetensors` + tokenizer). MIT license; no HF gate.
CTranslate2 / faster-whisper `model.bin`, Whisper GGUF, and Whisper ONNX are not loaded.

```bash
./models/download-whisper-base.sh
```

Windows: `.\models\download-whisper-base.ps1` or `models\download-whisper-base.cmd`.

Tiny: `./models/download-whisper-tiny.sh` (or `.ps1` / `.cmd`). Creates `models/whisper-base/` or
`models/whisper-tiny/`. Audio is uncompressed WAV or 16 kHz mono PCM. Greedy multilingual decode;
optional language; 30 s chunking. No MP3, VAD, beam search, or word timestamps.

```java
try (LlmModel model = LlmModelFactory.make(Path.of("models/whisper-base"))) {
  LlmOutText text = model.generate(LlmInSound.ofWav(Files.readAllBytes(Path.of("clip.wav"))), LlmModality.TEXT);
}
```

Prefer `LLM.builder` for the shared matmul pool; do not use chat. Sample:
`nano-vllm-java-samples` → `com.igormaznitsa.nanollvm.samples.TranscribeHelloWorld`.
Four-kind desk (mic or WAV → STT → mood of the transcript → chat → TTS, then Java Sound playback):
`VoiceReplyHelloWorld`.

## fasttext-lid-176 (optional, language identification)

[Meta fastText language identification](https://fasttext.cc/docs/en/language-identification.html)
— supervised classifier for **176** languages. This script downloads the denser
[`lid.176.bin`](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin) (~126 MB,
CC-BY-SA 3.0), which Meta describes as slightly more accurate (and faster) than the compressed
[`lid.176.ftz`](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz) (~917 KB).
The `.ftz` still loads if you place it in the same folder (`.bin` is preferred when both exist).

```bash
./models/download-fasttext-lid-176.sh
```

Windows: `.\models\download-fasttext-lid-176.ps1` or `models\download-fasttext-lid-176.cmd`.

Creates `models/fasttext-lid-176/lid.176.bin`. Pure Java load (no JNI). Input is UTF-8 text;
output is ranked `__label__xx` codes with probabilities.

```java
try (LlmModel model = LlmModelFactory.make(Path.of("models/fasttext-lid-176"));
     LLM llm = LLM.builder(model).build()) {
  LlmOutLabels labels = llm.generate(
    LlmInText.of("Bonjour, comment allez-vous ?"), LlmModality.LABELS);
  System.out.println(labels.topLabel() + " " + labels.top().score());
}
```

Sample: `nano-vllm-java-samples` → `com.igormaznitsa.nanollvm.samples.LanguageIdHelloWorld`.

## piper-en-lessac-medium (optional, English text-to-speech)

[rhasspy/piper-voices Lessac medium](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/medium)
— US English Piper VITS (`*.onnx` + `*.onnx.json`, ~63 MB) plus espeak-ng-data
(`lang/` and `dictsource/` list+rules). Same load path as Irina.

```bash
./models/download-piper-en-lessac-medium.sh
```

Windows: `.\models\download-piper-en-lessac-medium.ps1` or `models\download-piper-en-lessac-medium.cmd`.

Creates `models/piper-en-lessac-medium/`.

```java
try (LlmModel model = LlmModelFactory.open(Path.of("models/piper-en-lessac-medium"))
    .optionalData(LlmOptionalData.ESPEAK_DATA, Path.of("models/piper-en-lessac-medium/espeak-ng-data"))
    .make()) {
  LlmOutSoundData wav = model.generate(LlmInText.of("Hello world"), LlmModality.AUDIO);
}
```

Sample: `nano-vllm-java-samples` → `SynthesizeHelloWorld` (uses Lessac when that folder exists).
In `Example`, pick the Lessac row, then at `tts?>` type `Hello world`.

## piper-ru-irina-medium (optional, text-to-speech)

[rhasspy/piper-voices Irina medium](https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU/irina/medium)
— Piper VITS voice (`*.onnx` + `*.onnx.json`, ~63 MB) plus espeak-ng-data (GPL data, downloaded
next to the voice, not in the library JAR: `lang/` plus `dictsource/` lists and rules). Not a chat model. Not ONNX Runtime.

```bash
./models/download-piper-ru-irina-medium.sh
```

Windows: `.\models\download-piper-ru-irina-medium.ps1` or `models\download-piper-ru-irina-medium.cmd`.

Creates `models/piper-ru-irina-medium/`. Point espeak-ng-data with typed load extras (or keep the
default `{model}/espeak-ng-data`):

```java
try (LlmModel model = LlmModelFactory.open(Path.of("models/piper-ru-irina-medium"))
    .optionalData(LlmOptionalData.ESPEAK_DATA, Path.of("models/piper-ru-irina-medium/espeak-ng-data"))
    .make()) {
  LlmOutSoundData wav = model.generate(LlmInText.of("Привет, мир"), LlmModality.AUDIO);
}
```

Prefer `LLM.builder` for the shared matmul pool; do not use chat. Sample:
`nano-vllm-java-samples` → `com.igormaznitsa.nanollvm.samples.SynthesizeHelloWorld`.

## tiny-voca (optional, English text-to-speech)

[n4ze3m/tiny-voca](https://huggingface.co/n4ze3m/tiny-voca) — 24 kHz source-filter voice
(`config.json`, f16 GGUF, and `phonemizer/lexicon.tsv`, about 19 MB). Voices `F2` and `M2`.
Not a chat model. Not ONNX Runtime. The `.pt` pickle is not loaded.

```bash
./models/download-tiny-voca.sh
```

Windows: `.\models\download-tiny-voca.ps1` or `models\download-tiny-voca.cmd`.

```java
try (LlmModel model = LlmModelFactory.open(Path.of("models/tiny-voca"))
    .optionalData(LlmOptionalData.SYNTHESIS_VOICE, "F2")
    .optionalData(LlmOptionalData.SYNTHESIS_SPEED, 1f)
    .optionalData(LlmOptionalData.SYNTHESIS_PITCH, 0f)
    .optionalData(LlmOptionalData.SYNTHESIS_RANGE, 1f)
    .make()) {
  LlmOutSoundData wav = model.generate(LlmInText.of("Hello"), LlmModality.AUDIO);
}
```

In `Example`, pick the tiny-voca row and choose `F2` or `M2` before the model loads.

## tiny-voca-ru (optional, Russian text-to-speech)

[egnch/tiny-voca-ru](https://huggingface.co/egnch/tiny-voca-ru) — the same graph, Russian phones
(`config.json` + `model.safetensors`, about 18 MB). Voices `F` and `M`. Stress is the last vowel
unless `phonemizer/stress.txt` is added next to the checkpoint (`+` before a vowel and `ё` also mark stress).

```bash
./models/download-tiny-voca-ru.sh
```

Windows: `.\models\download-tiny-voca-ru.ps1` or `models\download-tiny-voca-ru.cmd`.

```java
try (LlmModel model = LlmModelFactory.open(Path.of("models/tiny-voca-ru"))
    .optionalData(LlmOptionalData.SYNTHESIS_VOICE, "F")
    .make()) {
  LlmOutSoundData wav = model.generate(LlmInText.of("Привет"), LlmModality.AUDIO);
}
```

## YOLO26 nano (optional, images)

Seven tasks: detect, instance segmentation, semantic segmentation, depth, classification, pose,
and oriented boxes. Nano through extra-large use the same call. The download script fetches nano.
P2, P6, YOLOE, and `.pt` files are refused. The files come from the Ultralytics assets release.

```bash
./models/download-yolo26n.sh
```

Windows: `.\models\download-yolo26n.ps1` or `models\download-yolo26n.cmd`.

Creates `models/YOLO26n/<task>/`. Detect example:

```java
try (LlmModel model = LlmModelFactory.make(Path.of("models/YOLO26n/detect/yolo26n.onnx"))) {
  LlmOutObjects found = model.generate(
      new LlmInImage(new ArgbImage(width, height, pixels)), LlmModality.IMAGE);
}
```

`pixels` are row-major `0xAARRGGBB`. `new LlmInImage(raster, 0.4f)` sets the lowest object score; omit it for `0.25`. `LlmInImage.builder(raster).addClass("person", 0.6f)` uses `0.6` for that class and the lowest score for every other class. The name is a line from `classes.txt`. A renamed file opens with `LlmModelFactory.open(path, LlmModelType.YOLO_DETECT)`. `open(path)` detects the kind and calls that same load. Put `classes.txt` (one name per line) in the same folder as every ONNX file except depth. Each object carries that list's index. `classNames()` returns the loaded lines, and the picture read does not look the name up. The library does not guess a dataset.
Those lists ship in `models/YOLO26n/<task>/classes.txt`. The download script fetches only the ONNX files. Replace `classes.txt` when a head was trained on another list.
`YoloStreetHelloWorld` marks people, bicycles, and cars on a bundled street photo, paints each semantic surface, writes the top classification labels, uses a parking-lot
photo for oriented boxes, and writes each score onto a PNG.

## Selecting a model

| Mechanism          | Example                                                                                           |
|--------------------|---------------------------------------------------------------------------------------------------|
| CLI arg            | `… Example models/Gemma3-270M`, `… Example models/LFM2.5-2.6B-Q4_K_M.gguf`, or `… Example models/Ornith-1.5-9B-AD-IQ2_XXS-IQ1_M.gguf` |
| System property    | `-Dnanollvm.model=models/Gemma3-270M`                                                             |
| Force architecture | `-Dnanollvm.arch=gemma3` or `gemma4` (must match the checkpoint)                              |
| Env                | `NANOLLVM_MODEL=models/Gemma3-270M`                                                               |
| Models root        | `-Dnanollvm.models.dir=/other/models` or `NANOLLVM_MODELS_DIR` (default loads `<dir>/Qwen3-0.6B`) |

Architecture is detected exactly from `config.json` / GGUF `general.architecture` (`ModelSupport`).
`-Dnanollvm.arch` may only confirm a matching family (`qwen3`, `qwen3_5`, `gemma3`, `gemma4`, `llama`, `lfm2`, `bert`, `whisper`, `piper`);
look-alike checkpoints fail with `UnsupportedModelException`.
