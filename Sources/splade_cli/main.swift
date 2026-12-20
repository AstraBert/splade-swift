import splade_swift
import Foundation

enum SPLADECLIError: Error {
    case unrecognizedModelName
    case unrecognizedPrecision
}

func parsePrecision(_ s: String) throws -> WorkingPrecision {
    switch s {
        case "float32": return .float32
        case "float16": return .float16
        case "bfloat16": return .bfloat16
        default: throw SPLADECLIError.unrecognizedPrecision
    }
}

func convertNameToModel(s: String, path: String, precision: WorkingPrecision?) throws -> any SparseModel {
    switch s {
        case "spladev3":
            return try SPLADEModel(modelPath: path, modelName: SPLADEModelName.spladev3, workingPrecision: precision)
        case "granite":
            return try SPLADEModel(modelPath: path, modelName: SPLADEModelName.ibmGranite30mSparse, workingPrecision: precision)
        case "sparseupv2":
            return try SparseUpModel(modelPath: path, modelName: SparseUpModelName.sparseupv2, workingPrecision: precision)
        default:
            throw SPLADECLIError.unrecognizedModelName
    }
}

struct VectorOutput: Encodable {
    let indices: [Int32]
    let values: [Float32]
}

func main() async throws {
    var args = Array(CommandLine.arguments.dropFirst())
    var jsonOutput = false
    var isQuery = false
    var precision: WorkingPrecision? = nil
    // flags come first, in any order
    while let flag = args.first, flag.hasPrefix("--") {
        args.removeFirst()
        switch flag {
            case "--json":
                jsonOutput = true
            case "--query":
                isQuery = true
            case "--precision":
                guard !args.isEmpty, let parsed = try? parsePrecision(args.removeFirst()) else {
                    print("--precision must be followed by 'float32', 'float16' or 'bfloat16'")
                    exit(EX_USAGE)
                }
                precision = parsed
            default:
                print("Unknown flag \(flag)")
                exit(EX_USAGE)
        }
    }
    if args.count < 3 {
        print("Usage: splade_cli [--json] [--query] [--precision float32|float16|bfloat16] <model_name: 'spladev3' or 'granite' or 'sparseupv2'> <model_path> <texts...>")
        exit(EX_USAGE)
    }
    let modelName = args[0]
    let modelPath = args[1]
    var model: (any SparseModel)? = nil
    do {
        model = try convertNameToModel(s: modelName, path: modelPath, precision: precision)
    } catch SPLADECLIError.unrecognizedModelName {
        print("Unrecognized model name \(modelName). Valid names are: 'spladev3', 'granite' and 'sparseupv2'")
        exit(EX_USAGE)
    }
    try await model!.load()
    let texts = Array(args[2...])
    let strategy = if isQuery {
        EmbeddingStrategy.query
    } else {
        EmbeddingStrategy.document
    }
    let vectors = try await model!.embed(texts: texts, strategy: strategy)
    if jsonOutput {
        // one entry per text, in order: used by scripts/check-vectors.py
        let output = vectors.map { VectorOutput(indices: $0.indices, values: $0.values) }
        let data = try JSONEncoder().encode(output)
        print(String(decoding: data, as: UTF8.self))
    } else {
        for v in 0..<vectors.count {
            print("Vector \(v) has \(vectors[v].indices.count) non-zero terms")
        }
    }
}

try await main()
