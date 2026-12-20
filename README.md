# splade-swift

macOS-native inference for SPLADE sparse models, built on [MLX](https://github.com/ml-explore/mlx-swift). It runs on the Apple GPU and turns text into sparse vectors: a list of vocabulary ids with a weight for each.

On the Mac GPU it is as fast as Hugging Face transformers on `splade-v3`, and a bit faster on `granite-30m`. See `pages/` for the numbers.

> Work in progress.

## Supported models

| Name in code | CLI name | Model |
|---|---|---|
| `.spladev3` | `spladev3` | SPLADE v3 |
| `.ibmGranite30mSparse` | `granite` | IBM Granite 30M Sparse |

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
let vectors = try await model.embed(texts: ["hello world"])
print(vectors[0].indices, vectors[0].values)
```

`embed` sorts the texts by length, encodes them in small batches to waste little padding, and returns the vectors in the order you gave. You can tune this with `maxLength`, `maxBatchTexts` and `maxBatchTokens` on the model.

From the command line:

```
splade_cli [--json] <spladev3|granite> <model_path> <texts...>
```

## Scripts

| Script | What it does |
|---|---|
| `scripts/check-vectors.py` | Compares our vectors with sentence-transformers |
| `scripts/benchmark-python.py` | Speed of sentence-transformers, to compare with `splade_bench` |
| `scripts/parquet-to-jsonl.py` | Turns a BEIR parquet corpus into the input of the benchmarks |

## Good to know

- The model runs in half precision. Vectors are very close to full-precision transformers (cosine similarity above 0.99 in our checks), but not identical.
- Texts longer than `maxLength` (512 by default) are cut.
