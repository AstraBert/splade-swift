import Foundation
import Tokenizers
import MLX

public func loadTokenizer(path: String) async throws -> Tokenizer {
    let modelFolder = URL(fileURLWithPath: path)
    let tokenizer = try await AutoTokenizer.from(modelFolder: modelFolder)
    return tokenizer
}

public enum SPLADEInferenceError: Error {
    case noTextsToEncode
}

public enum SPLADEModelName: Sendable {
    case ibmGranite30mSparse
    case spladev3
}

public struct SPLADEModelConfig: Sendable {
    var padId: Int
    var sepId: Int
    var clsId: Int

    init(padId: Int, sepId: Int, clsId: Int) {
        self.padId = padId
        self.sepId = sepId
        self.clsId = clsId
    }
}

public let ModelConfig = [
    SPLADEModelName.ibmGranite30mSparse: SPLADEModelConfig(padId: 1, sepId: 2, clsId: 0),
    SPLADEModelName.spladev3: SPLADEModelConfig(padId: 0, sepId: 102, clsId: 101)
]

public struct SPLADEModel {
    var tokenizer: Tokenizer? = nil
    var maxLength: Int = 512
    let modelPath: String
    let modelConfig: SPLADEModelConfig

    init(modelPath: String, modelName: SPLADEModelName, maxLength: Int? = nil) {
        self.modelPath = modelPath
        if maxLength != nil {
            self.maxLength = maxLength!
        }
        self.modelConfig = ModelConfig[modelName]!
    }

    mutating func _ensureTokenizer() async throws {
        if tokenizer == nil {
            tokenizer = try await loadTokenizer(path: modelPath)
        }
    }

    mutating func batchEncode(texts: [String]) async throws -> (input_ids: MLXArray, mask: MLXArray) {
        if texts.count == 0 {
            throw SPLADEInferenceError.noTextsToEncode
        }
        try await _ensureTokenizer()
        var all_ids: [[Int]] = []
        for text in texts {
            var ids = tokenizer!.encode(text: text)
            if ids.count > maxLength {
                let sepToken = ids.last!
                ids = Array(ids.prefix(maxLength - 1))
                ids.append(sepToken)
            }
            all_ids.append(ids)
        }
        let longest = all_ids.max(by: { $0.count > $1.count })!.count
        var input_ids: [[Int32]] = []
        var attention_mask: [[Float]] = []
        for ids in all_ids {
            let padding = longest - ids.count
            var row_ids = ids
            var mask_ids = [Float](repeating: 1, count: ids.count)
            if padding > 0 {
                row_ids.append(contentsOf: [Int](repeating: modelConfig.padId, count: padding))
                mask_ids.append(contentsOf: [Float](repeating: 0, count: padding))
            }
            input_ids.append(row_ids.map({Int32($0)}))
            attention_mask.append(mask_ids)
        }
        let flat_ids = input_ids.flatMap({$0})
        let flat_mask = attention_mask.flatMap({$0})
        let mlx_ids = MLXArray(flat_ids, [texts.count, longest])
        let mlx_mask = MLXArray(flat_mask, [texts.count, longest])
        return (mlx_ids, mlx_mask)
    }
}
