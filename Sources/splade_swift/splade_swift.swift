import Foundation
import Tokenizers
import MLX

public func loadTokenizer(path: String) async throws -> Tokenizer {
    let modelFolder = URL(fileURLWithPath: path)
    let tokenizer = try await AutoTokenizer.from(modelFolder: modelFolder)
    return tokenizer
}

public func loadModel(path: String) throws -> [String: MLXArray] {
    let modelFile = if path.hasSuffix("/") {
        "\(path)model.safetensors"
    } else {
        "\(path)/model.safetensors"
    }
    let modelPath = URL(fileURLWithPath: modelFile)
    let arrays = try MLX.loadArrays(url: modelPath)
    return arrays
}

public enum SPLADEInferenceError: Error {
    case noTextsToEncode
    case layerMappingNotFound
}

public enum SPLADEModelName: Sendable {
    case ibmGranite30mSparse
    case spladev3
}

public struct SPLADEModelDetails: Decodable, Sendable {
    enum HiddenAct: String, Decodable {
        case gelu, relu
    }

    let hidden_act: HiddenAct
    let pad_token_id: Int
    let layer_norm_eps: Float
    let num_attention_heads: Int

    init(hiddenAct: HiddenAct, padTokenId: Int, layerNormEps: Float, numAttentionHeads: Int) {
        self.hidden_act = hiddenAct
        self.layer_norm_eps = layerNormEps
        self.num_attention_heads = numAttentionHeads
        self.pad_token_id = padTokenId
    }
}

public func loadModelDetails(path: String) throws -> SPLADEModelDetails {
    let configFile = if path.hasSuffix("/") {
        "\(path)config.json"
    } else {
        "\(path)/config.json"
    }
    let text = try String(contentsOfFile: configFile, encoding: .utf8)
    let data = text.data(using: .utf8)!
    let modelDetails: SPLADEModelDetails = try! JSONDecoder().decode(SPLADEModelDetails.self, from: data)
    return modelDetails
}

struct ModelLayer: Sendable {
    let name: String
    let shape: [Int]
}

public struct SPLADEModelLayerMapping: Sendable {
    let word_table: ModelLayer
    let position_table: ModelLayer
    let type_table: ModelLayer
    let embedding_layernorm: ModelLayer
    let embedding_layernorm_bias: ModelLayer
    let wq: [ModelLayer]
    let wk: [ModelLayer]
    let wv: [ModelLayer]
    let wq_bias: [ModelLayer]
    let wk_bias: [ModelLayer]
    let wv_bias: [ModelLayer]
    let wo: [ModelLayer]
    let wo_bias: [ModelLayer]
    let attention_layernorm: [ModelLayer]
    let attention_layernorm_bias: [ModelLayer]
    let w1_expand: [ModelLayer]
    let w1_expand_bias: [ModelLayer]
    let w2_shrink: [ModelLayer]
    let w2_shrink_bias: [ModelLayer]
    let feed_forward_layernorm: [ModelLayer]
    let feed_forward_layernorm_bias: [ModelLayer]
    let mlm_dense: ModelLayer
    let mlm_dense_bias: ModelLayer
    let mlm_layernorm: ModelLayer
    let mlm_layernorm_bias: ModelLayer
    let mlm_output_bias: ModelLayer
    let layer_count: Int
    let hidden_size: Int
    let intermediate_size: Int
    let vocab_size: Int

    public init(
        layerCount: Int,
        hiddenSize: Int,
        intermediateSize: Int,
        vocabSize: Int,
        maxPositions: Int,
        typeVocabSize: Int,
        prefix: String,
        headPrefix: String
    ) {
        let h = hiddenSize
        let ff = intermediateSize

        // Builds one ModelLayer per transformer layer: "<prefix>.encoder.layer.<N>.<suffix>"
        func perLayer(_ suffix: String, _ shape: [Int]) -> [ModelLayer] {
            (0..<layerCount).map { n in
                ModelLayer(name: "\(prefix).encoder.layer.\(n).\(suffix)", shape: shape)
            }
        }

        // Embeddings
        word_table = ModelLayer(name: "\(prefix).embeddings.word_embeddings.weight", shape: [vocabSize, h])
        position_table = ModelLayer(name: "\(prefix).embeddings.position_embeddings.weight", shape: [maxPositions, h])
        type_table = ModelLayer(name: "\(prefix).embeddings.token_type_embeddings.weight", shape: [typeVocabSize, h])
        embedding_layernorm = ModelLayer(name: "\(prefix).embeddings.LayerNorm.weight", shape: [h])
        embedding_layernorm_bias = ModelLayer(name: "\(prefix).embeddings.LayerNorm.bias", shape: [h])

        // Attention
        wq = perLayer("attention.self.query.weight", [h, h])
        wq_bias = perLayer("attention.self.query.bias", [h])
        wk = perLayer("attention.self.key.weight", [h, h])
        wk_bias = perLayer("attention.self.key.bias", [h])
        wv = perLayer("attention.self.value.weight", [h, h])
        wv_bias = perLayer("attention.self.value.bias", [h])
        wo = perLayer("attention.output.dense.weight", [h, h])
        wo_bias = perLayer("attention.output.dense.bias", [h])
        attention_layernorm = perLayer("attention.output.LayerNorm.weight", [h])
        attention_layernorm_bias = perLayer("attention.output.LayerNorm.bias", [h])

        // Feed-forward
        w1_expand = perLayer("intermediate.dense.weight", [ff, h])
        w1_expand_bias = perLayer("intermediate.dense.bias", [ff])
        w2_shrink = perLayer("output.dense.weight", [h, ff])
        w2_shrink_bias = perLayer("output.dense.bias", [h])
        feed_forward_layernorm = perLayer("output.LayerNorm.weight", [h])
        feed_forward_layernorm_bias = perLayer("output.LayerNorm.bias", [h])

        // MLM head
        mlm_dense = ModelLayer(name: "\(headPrefix).dense.weight", shape: [h, h])
        mlm_dense_bias = ModelLayer(name: "\(headPrefix).dense.bias", shape: [h])
        mlm_layernorm = ModelLayer(name: "\(headPrefix).layer_norm.weight", shape: [h])
        mlm_layernorm_bias = ModelLayer(name: "\(headPrefix).layer_norm.bias", shape: [h])
        mlm_output_bias = ModelLayer(name: "\(headPrefix).bias", shape: [vocabSize])

        self.layer_count = layerCount
        self.hidden_size = hiddenSize
        self.intermediate_size = intermediateSize
        self.vocab_size = vocabSize
    }
}

public struct SPLADEModelConfig: Sendable {
    var sepId: Int
    var clsId: Int
    var layerMapping: SPLADEModelLayerMapping? = nil
    var details: SPLADEModelDetails? = nil

    public init(sepId: Int, clsId: Int, layerMapping: SPLADEModelLayerMapping? = nil) {
        self.sepId = sepId
        self.clsId = clsId
        self.layerMapping = layerMapping
    }

    public mutating func loadDetails(path: String) throws {
        self.details = try loadModelDetails(path: path)
    }
}

public let ModelConfig = [
    SPLADEModelName.ibmGranite30mSparse: SPLADEModelConfig(sepId: 2, clsId: 0, layerMapping: SPLADEModelLayerMapping(
        layerCount: 6,
        hiddenSize: 384,
        intermediateSize: 1536,
        vocabSize: 50265,
        maxPositions: 514,
        typeVocabSize: 2,
        prefix: "roberta",
        headPrefix: "lm_head"
    )),
    SPLADEModelName.spladev3: SPLADEModelConfig(sepId: 102, clsId: 101)
]

public struct SPLADEModel {
    public var tokenizer: Tokenizer? = nil
    public var model: [String: MLXArray]? = nil
    public var maxLength: Int = 512
    public let modelPath: String
    public var modelConfig: SPLADEModelConfig

    public init(modelPath: String, modelName: SPLADEModelName, maxLength: Int? = nil) throws {
        self.modelPath = modelPath
        if maxLength != nil {
            self.maxLength = maxLength!
        }
        self.modelConfig = ModelConfig[modelName]!
        try self.modelConfig.loadDetails(path: modelPath)
        if self.modelConfig.layerMapping == nil {
            throw SPLADEInferenceError.layerMappingNotFound
        }
    }

    mutating func _ensureTokenizer() async throws {
        if tokenizer == nil {
            tokenizer = try await loadTokenizer(path: modelPath)
        }
    }

    mutating func _ensureModel() throws {
        if model == nil {
            model = try loadModel(path: modelPath)
        }
    }

    public mutating func load() async throws {
        try await _ensureTokenizer()
        try _ensureModel()
    }

    public mutating func batchEncode(texts: [String]) async throws -> (input_ids: MLXArray, mask: MLXArray) {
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
                row_ids.append(contentsOf: [Int](repeating: modelConfig.details!.pad_token_id, count: padding))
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

    public mutating func embedTokensBatch(input_ids: MLXArray, attention_mask: MLXArray) throws {
        try _ensureModel()
        let layerMapping = modelConfig.layerMapping!
        let word_table = model![layerMapping.word_table.name]!
        let position_table = model![layerMapping.position_table.name]!
        let type_table = model![layerMapping.type_table.name]!
        let word_vecs = word_table[input_ids]
        let pos_vecs = position_table[0...input_ids.shape[1] - 1]
        let type_vecs = type_table[0]
        var x = word_vecs + pos_vecs + type_vecs
        x = layerNorm(x: x, weight: model![layerMapping.embedding_layernorm.name]!, bias: model![layerMapping.embedding_layernorm_bias.name]!, eps: modelConfig.details!.layer_norm_eps)
        // apply attention
        for layer in 0..<layerMapping.layer_count {
            let Wq = model![layerMapping.wq[layer].name]!
            let bq = model![layerMapping.wq_bias[layer].name]!
            let Wv = model![layerMapping.wv[layer].name]!
            let bv = model![layerMapping.wv_bias[layer].name]!
            let Wk = model![layerMapping.wk[layer].name]!
            let bk = model![layerMapping.wk_bias[layer].name]!
            let Wo = model![layerMapping.wo[layer].name]!
            let bo = model![layerMapping.wo_bias[layer].name]!
            var q = x.matmul(Wq.T) + bq
            var k = x.matmul(Wk.T) + bk
            var v = x.matmul(Wv.T) + bv
            let B = q.shape[0]
            let T = q.shape[1]
            let H = q.shape[2]
            let heads = modelConfig.details!.num_attention_heads
            let headDim = modelConfig.layerMapping!.hidden_size / modelConfig.details!.num_attention_heads
            q = q.reshaped([B, heads, T, headDim])
            k = k.reshaped([B, heads, T, headDim])
            v = v.reshaped([B, heads, T, headDim])
            var scores = q.matmul(k.transposed())
            scores = scores / sqrt(Float(headDim))
            scores = scores + attention_mask
            let weights = softmax(scores, axis: -1)
            var out = weights.matmul(v.T)
            out = out.reshaped([B, T, H])
            out = out.matmul(Wo.T) + bo
            x = layerNorm(x: x + out, weight: model![layerMapping.attention_layernorm[layer].name]!, bias: model![layerMapping.attention_layernorm_bias[layer].name]!, eps: modelConfig.details!.layer_norm_eps)
        }
    }
}

func layerNorm(x: MLXArray, weight: MLXArray, bias: MLXArray, eps: Float) -> MLXArray {
    let m = x.mean(axis: -1)
    let v = x.variance(axis: -1)
    let x_hat = (x - m) / sqrt(v + eps)
    return x_hat * weight + bias
}
