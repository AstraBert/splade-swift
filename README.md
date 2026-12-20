# splade-swift

macOS-native inference for SPLADE sparse models, built on [MLX](https://github.com/ml-explore/mlx-swift). It runs on the Apple GPU and turns text into sparse vectors: a list of vocabulary ids with a weight for each.

On the Mac GPU it is faster than PyTorch: about 1.25x on `splade-v3`, 1.4x on `sparseup-v2` and 1.5x on `granite-30m`. See `pages/` for the numbers and what was measured.

> Work in progress.

## Supported models

| Name in code | CLI name | Model |
|---|---|---|
| `.spladev3` | `spladev3` | SPLADE v3 |
| `.ibmGranite30mSparse` | `granite` | IBM Granite 30M Sparse |
| `.sparseupv2` | `sparseupv2` | [Linkup SPARSEUP v2](https://huggingface.co/Linkup-Platform/linkup-sparseup-embed-v2) |

The two SPLADE models use `SPLADEModel`. SPARSEUP is built differently (ModernBERT backbone), so it has its own `SparseUpModel`.

## Setup

You need macOS 14 or later and Swift 6.1.

A model folder must hold `model.safetensors`, `config.json` and the tokenizer files. If you have a PyTorch checkpoint, `scripts/convert-to-safetensors.py` converts it.

Build with `xcodebuild`, not `swift build`: MLX needs it to build its GPU shaders. Use `-configuration Release` for real speed. Debug builds are many times slower.

```
xcodebuild -scheme splade_cli -configuration Release -destination 'platform=macOS' \
  -derivedDataPath .build/xcode -clonedSourcePackagesDirPath .build/xcode/SourcePackages
```

## Use it

As a library:

```swift
import splade_swift

var model = try SPLADEModel(modelPath: "./splade-v3-safetensors", modelName: .spladev3)
let vectors = try await model.embed(texts: ["hello world"], strategy: .document)
print(vectors[0].indices, vectors[0].values)
```

For SPARSEUP, use `SparseUpModel(modelPath:modelName: .sparseupv2)`. It adds the `[Q]` or `[D]` prefix for you, so give it plain text. The `strategy` (`.query` or `.document`) picks the prefix. The SPLADE models ignore it.

`embed` sorts the texts by length, encodes them in small batches to waste little padding, and returns the vectors in the order you gave. You can tune this with `maxLength`, `maxBatchTexts` and `maxBatchTokens` on the model.

From the command line:

```
splade_cli [--json] [--query] [--precision float32|float16|bfloat16] <spladev3|granite|sparseupv2> <model_path> <texts...>
```

## Scripts

| Script | What it does |
|---|---|
| `scripts/check-vectors.py` | Compares our vectors with sentence-transformers |
| `scripts/benchmark-python.py` | Speed of PyTorch, to compare with `splade_bench` |
| `scripts/parquet-to-jsonl.py` | Turns a BEIR parquet corpus into the input of the benchmarks |

## Tests

Run them with `xcodebuild test`, not `swift test`, for the same reason as the build. Tests that need a real model are skipped unless you set `TEST_RUNNER_SPLADE_SPLADEV3_PATH` or `TEST_RUNNER_SPLADE_SPARSEUP_PATH` to a model folder.

## Good to know

- Precision: the SPLADE models run in float16 by default, SPARSEUP in bfloat16. Half precision changes a few terms near the cutoff, more for SPARSEUP. Pass `workingPrecision: .float32` (or `--precision float32`) to match full-precision PyTorch. `scripts/check-vectors.py` does that check.
- Texts longer than `maxLength` are cut: 512 for the SPLADE models, 8192 for SPARSEUP.
