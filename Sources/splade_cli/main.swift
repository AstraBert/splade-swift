import splade_swift
import Foundation

enum SPLADECLIError: Error {
    case unrecognizedModelName
}

func convertNameToModelName(s: String) throws -> SPLADEModelName {
    switch s {
        case "spladev3":
            return SPLADEModelName.spladev3
        case "granite":
            return SPLADEModelName.ibmGranite30mSparse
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
    let jsonOutput = args.first == "--json"
    if jsonOutput {
        args.removeFirst()
    }
    if args.count < 3 {
        print("Usage: splade_cli [--json] <model_name: 'spladev3' or 'granite'> <model_path> <texts...>")
        exit(EX_USAGE)
    }
    let modelName = args[0]
    var name = SPLADEModelName.spladev3
    do {
        name = try convertNameToModelName(s: modelName)
    } catch SPLADECLIError.unrecognizedModelName {
        print("Unrecognized model name \(modelName). Valid names are: 'spladev3' and 'granite'")
        exit(EX_USAGE)
    }
    let modelPath = args[1]
    var model = try SPLADEModel(modelPath: modelPath, modelName: name)
    try await model.load()
    let texts = Array(args[2...])
    let vectors = try await model.embed(texts: texts)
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
