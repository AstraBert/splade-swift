import splade_swift
import Foundation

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

// Loads the tokenizer and the weights, and returns the ready model with the time it took.
func benchmarkLoad(name: SPLADEModelName, path: String) async throws -> (model: SPLADEModel, seconds: Double) {
    let clock = ContinuousClock()
    let start = clock.now
    var model = try SPLADEModel(modelPath: path, modelName: name)
    try await model.load()
    return (model, toSeconds(start.duration(to: clock.now)))
}

// MARK: - Benchmark 2: encoding speed

struct EncodeResult {
    let documentsPerSecond: Double
    let meanBatchMilliseconds: Double
    let slowestBatchMilliseconds: Double
}

func benchmarkEncode(model: inout SPLADEModel, texts: [String]) async throws -> EncodeResult {
    // Warm-up: the first batch pays one-time costs (GPU setup), so we leave it out of the numbers.
    _ = try await model.embed(texts: Array(texts.prefix(batchSize)))

    // Texts of similar length go in the same batch, so short texts are not padded to the length of a long one.
    let texts = texts.sorted { $0.count < $1.count }

    let clock = ContinuousClock()
    var batchSeconds: [Double] = []
    var start = 0
    while start < texts.count {
        let batch = Array(texts[start..<min(start + batchSize, texts.count)])
        let batchStart = clock.now
        _ = try await model.embed(texts: batch)
        batchSeconds.append(toSeconds(batchStart.duration(to: clock.now)))
        start += batchSize
    }

    let total = batchSeconds.reduce(0, +)
    return EncodeResult(
        documentsPerSecond: Double(texts.count) / total,
        meanBatchMilliseconds: total / Double(batchSeconds.count) * 1000,
        slowestBatchMilliseconds: batchSeconds.max()! * 1000
    )
}

// MARK: - Main

func main() async throws {
    let args = CommandLine.arguments
    if args.count < 4 {
        print("Usage: splade_bench <data_dir> <granite_path> <spladev3_path>")
        print("<data_dir> must contain scidocs.jsonl, fiqa.jsonl and trec-covid.jsonl")
        exit(EX_USAGE)
    }
    let dataDir = args[1]
    let models: [(label: String, name: SPLADEModelName, path: String)] = [
        ("granite-30m", .ibmGranite30mSparse, args[2]),
        ("splade-v3", .spladev3, args[3]),
    ]

    for entry in models {
        print("== \(entry.label) ==")
        let loaded = try await benchmarkLoad(name: entry.name, path: entry.path)
        var model = loaded.model
        print("load (model + tokenizer): \(String(format: "%.2f", loaded.seconds)) s")

        for dataset in datasetNames {
            let texts = try loadTexts(path: "\(dataDir)/\(dataset).jsonl")
            let result = try await benchmarkEncode(model: &model, texts: texts)
            print("\(dataset) (\(texts.count) docs, batch size \(batchSize)):")
            print("  throughput:    \(String(format: "%.1f", result.documentsPerSecond)) docs/s")
            print("  mean batch:    \(String(format: "%.0f", result.meanBatchMilliseconds)) ms")
            print("  slowest batch: \(String(format: "%.0f", result.slowestBatchMilliseconds)) ms")
        }
    }
}

try await main()
