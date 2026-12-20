import splade_swift
import Foundation
import MLX

// Texts per embed() call: embed() sorts them by length and splits them into batches itself
let textsPerCall = 64
// Batch size for the stage timing below, which runs the model directly
let batchSize = 16
let datasetNames = ["scidocs", "fiqa", "trec-covid"]

// MARK: - Data

struct Document: Decodable {
    let text: String
}

// Reads a .jsonl file made by scripts/parquet-to-jsonl.py
func loadTexts(path: String) throws -> [String] {
    let content = try String(contentsOfFile: path, encoding: .utf8)
    var texts: [String] = []
    for line in content.split(separator: "\n") {
        let document = try JSONDecoder().decode(Document.self, from: Data(line.utf8))
        texts.append(document.text)
    }
    return texts
}

func toSeconds(_ duration: Duration) -> Double {
    Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
}

// MARK: - Benchmark 1: load time

enum BenchmarkError: Error {
    case unrecognizedNameError
}

// Loads the tokenizer and the weights, and returns the ready model with the time it took.
func benchmarkLoad(name: String, path: String) async throws -> (model: any SparseModel, seconds: Double) {
    let clock = ContinuousClock()
    let start = clock.now
    var model: any SparseModel = switch name {
        case "spladev3":
            try SPLADEModel(modelPath: path, modelName: SPLADEModelName.spladev3)
        case "granite":
            try SPLADEModel(modelPath: path, modelName: SPLADEModelName.ibmGranite30mSparse)
        case "sparseupv2":
            try SparseUpModel(modelPath: path, modelName: SparseUpModelName.sparseupv2)
        default:
            throw BenchmarkError.unrecognizedNameError
    }
    try await model.load()
    return (model, toSeconds(start.duration(to: clock.now)))
}

// MARK: - Benchmark 2: encoding speed

struct EncodeResult {
    let documentsPerSecond: Double
    let meanCallMilliseconds: Double
    let slowestCallMilliseconds: Double
}

func benchmarkEncode(model: inout any SparseModel, texts: [String]) async throws -> EncodeResult {
    // Warm-up: the first call pays one-time costs (GPU setup), so we leave it out of the numbers.
    _ = try await model.embed(texts: Array(texts.prefix(textsPerCall)), strategy: EmbeddingStrategy.document)

    // The texts stay in file order: sorting them by length is embed()'s job.
    let clock = ContinuousClock()
    var callSeconds: [Double] = []
    var start = 0
    while start < texts.count {
        let chunk = Array(texts[start..<min(start + textsPerCall, texts.count)])
        let callStart = clock.now
        _ = try await model.embed(texts: chunk, strategy: EmbeddingStrategy.document)
        callSeconds.append(toSeconds(callStart.duration(to: clock.now)))
        start += textsPerCall
    }

    let total = callSeconds.reduce(0, +)
    return EncodeResult(
        documentsPerSecond: Double(texts.count) / total,
        meanCallMilliseconds: total / Double(callSeconds.count) * 1000,
        slowestCallMilliseconds: callSeconds.max()! * 1000
    )
}

// MARK: - Benchmark 3: where the time goes

struct StageResult {
    let tokenizeMilliseconds: Double
    let encoderMilliseconds: Double  // the transformer layers
    let headMilliseconds: Double     // scoring against the vocabulary + building the sparse vectors
}

// Same batches as benchmarkEncode, but each stage is timed apart (mean per batch).
func benchmarkStages(model: inout any SparseModel, texts: [String]) async throws -> StageResult {
    let sortedTexts = texts.sorted { $0.count < $1.count }
    let clock = ContinuousClock()
    var tokenizeSeconds = 0.0
    var encoderSeconds = 0.0
    var headSeconds = 0.0
    var batchCount = 0
    var start = 0
    while start < sortedTexts.count {
        let batch = Array(sortedTexts[start..<min(start + batchSize, sortedTexts.count)])

        let tokenizeStart = clock.now
        let encoded = try await model.batchEncode(texts: batch)
        tokenizeSeconds += toSeconds(tokenizeStart.duration(to: clock.now))

        let encoderStart = clock.now
        let hidden = try model.hiddenStates(input_ids: encoded.input_ids, attention_mask: encoded.mask)
        eval(hidden)  // MLX is lazy: this makes the GPU do the work now, so we time it here
        encoderSeconds += toSeconds(encoderStart.duration(to: clock.now))

        let headStart = clock.now
        _ = try model.sparseVectors(hidden: hidden, attention_mask: encoded.mask, strategy: EmbeddingStrategy.document)
        headSeconds += toSeconds(headStart.duration(to: clock.now))

        batchCount += 1
        start += batchSize
    }
    return StageResult(
        tokenizeMilliseconds: tokenizeSeconds / Double(batchCount) * 1000,
        encoderMilliseconds: encoderSeconds / Double(batchCount) * 1000,
        headMilliseconds: headSeconds / Double(batchCount) * 1000
    )
}

// MARK: - Main

func main() async throws {
    let args = CommandLine.arguments
    if args.count < 5 {
        print("Usage: splade_bench <data_dir> <granite_path> <spladev3_path> <sparseup_path>")
        print("<data_dir> must contain scidocs.jsonl, fiqa.jsonl and trec-covid.jsonl")
        exit(EX_USAGE)
    }
    let dataDir = args[1]
    let models: [(label: String, name: String, path: String)] = [
        ("granite-30m", "granite", args[2]),
        ("splade-v3", "spladev3", args[3]),
        ("sparseup-v2", "sparseupv2", args[4]),
    ]

    for entry in models {
        print("== \(entry.label) ==")
        let loaded = try await benchmarkLoad(name: entry.name, path: entry.path)
        var model = loaded.model
        print("load (model + tokenizer): \(String(format: "%.2f", loaded.seconds)) s")

        for dataset in datasetNames {
            let texts = try loadTexts(path: "\(dataDir)/\(dataset).jsonl")
            let result = try await benchmarkEncode(model: &model, texts: texts)
            print("\(dataset) (\(texts.count) docs, \(textsPerCall) per embed call):")
            print("  throughput:    \(String(format: "%.1f", result.documentsPerSecond)) docs/s")
            print("  mean call:     \(String(format: "%.0f", result.meanCallMilliseconds)) ms")
            print("  slowest call:  \(String(format: "%.0f", result.slowestCallMilliseconds)) ms")
            // benchmarkStages calls the model steps directly, so embed()'s prefix is not added: do it here
            let stageTexts = entry.name == "sparseupv2" ? texts.map { "[D] " + $0 } : texts
            let stages = try await benchmarkStages(model: &model, texts: stageTexts)
            print("  per batch, tokenizing: \(String(format: "%.0f", stages.tokenizeMilliseconds)) ms")
            print("  per batch, encoder:    \(String(format: "%.0f", stages.encoderMilliseconds)) ms")
            print("  per batch, head:       \(String(format: "%.0f", stages.headMilliseconds)) ms")
        }
    }
}

try await main()
