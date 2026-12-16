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

func main() async throws {
    let args = CommandLine.arguments.dropFirst()
    if args.count < 3 {
        print("Usage: splade_cli <model_name: 'spladev3' or 'granite'> <model_path> <texts...>")
        exit(EX_USAGE)
    }
    let modelName = args[1]
    var name = SPLADEModelName.spladev3
    do {
        name = try convertNameToModelName(s: modelName)
    } catch SPLADECLIError.unrecognizedModelName {
        print("Unrecognized model name \(modelName). Valid names are: 'spladev3' and 'granite'")
        exit(EX_USAGE)
    }
    let modelPath = args[2]
    var model = try SPLADEModel(modelPath: modelPath, modelName: name)
    try await model.load()
    let texts = Array(args[3...])
    let vectors = try await model.embed(texts: texts)
    for v in 0..<vectors.count {
        print("Vector \(v) has \(vectors[v].indices.count) non-zero terms")
    }
}

try await main()
