import Foundation
import Tokenizers
import MLX
import MLXNN

public protocol SparseModelDetails {
    var pad_token_id: Int { get }
}

public protocol SparseModelConfig {
    associatedtype Details: SparseModelDetails
    var details: Details? { get set }
}

public protocol SparseModel {
    associatedtype Config: SparseModelConfig
    var tokenizer: Tokenizer? { get set }
    var model: [String: MLXArray]? { get set }
    var maxLength: Int { get set }
    // The most padded tokens (texts in the batch x longest text) that embed() puts in one batch
    var maxBatchTokens: Int { get set }
    var maxBatchTexts: Int { get set }
    var modelPath: String { get }
    var workingPrecision: WorkingPrecision { get set }
    var modelConfig: Config { get set }

    mutating func _ensureTokenizer() async throws
    mutating func _ensureModel() throws
    mutating func load() async throws
    mutating func tokenize(texts: [String]) async throws -> [[Int]]
    func pad(_ all_ids: [[Int]]) -> (input_ids: MLXArray, mask: MLXArray)
    mutating func batchEncode(texts: [String]) async throws -> (input_ids: MLXArray, mask: MLXArray)
    func makeBatches(lengths: [Int]) -> [[Int]]
    mutating func hiddenStates(input_ids: MLXArray, attention_mask: MLXArray) throws -> MLXArray
    mutating func sparseVectors(hidden x: MLXArray, attention_mask: MLXArray) throws -> [SparseVector]
    mutating func embedTokensBatch(input_ids: MLXArray, attention_mask: MLXArray) throws -> [SparseVector]
    mutating func embed(texts: [String]) async throws -> [SparseVector]
}

extension SparseModel {
    public mutating func _ensureTokenizer() async throws {
        if tokenizer == nil {
            tokenizer = try await loadTokenizer(path: modelPath)
        }
    }

    public mutating func _ensureModel() throws {
        if model == nil {
            model = try loadModel(path: modelPath, workingPrecision: workingPrecision.toMlxDtype())
        }
    }

    public mutating func load() async throws {
        try await _ensureTokenizer()
        try _ensureModel()
    }

    // Turns texts into token ids, cut to maxLength
    public mutating func tokenize(texts: [String]) async throws -> [[Int]] {
        if texts.count == 0 {
            throw SparseInferenceError.noTextsToEncode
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
        return all_ids
    }

    // Pads token ids to the longest text: returns [B, T] ids and a [B, T] mask (1 = real token, 0 = padding)
    public func pad(_ all_ids: [[Int]]) -> (input_ids: MLXArray, mask: MLXArray) {
        let longest = all_ids.map({ $0.count }).max()!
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
        let mlx_ids = MLXArray(flat_ids, [all_ids.count, longest])
        let mlx_mask = MLXArray(flat_mask, [all_ids.count, longest])
        return (mlx_ids, mlx_mask)
    }

    public mutating func batchEncode(texts: [String]) async throws -> (input_ids: MLXArray, mask: MLXArray) {
        let all_ids = try await tokenize(texts: texts)
        return pad(all_ids)
    }

    // Groups text positions into batches of similar length, so little padding is needed.
    // A batch holds at most maxBatchTexts texts and maxBatchTokens padded tokens (a single long text always gets its own batch).
    public func makeBatches(lengths: [Int]) -> [[Int]] {
        let shortestFirst = lengths.indices.sorted { lengths[$0] < lengths[$1] }
        var batches: [[Int]] = []
        var current: [Int] = []
        for i in shortestFirst {
            // texts come shortest first, so text i is the longest of the batch it would join
            if !current.isEmpty && (current.count >= maxBatchTexts || (current.count + 1) * lengths[i] > maxBatchTokens) {
                batches.append(current)
                current = []
            }
            current.append(i)
        }
        if !current.isEmpty {
            batches.append(current)
        }
        return batches
    }

    public mutating func embedTokensBatch(input_ids: MLXArray, attention_mask: MLXArray) throws -> [SparseVector] {
        let hidden = try hiddenStates(input_ids: input_ids, attention_mask: attention_mask)
        return try sparseVectors(hidden: hidden, attention_mask: attention_mask)
    }

    public mutating func embed(texts: [String]) async throws -> [SparseVector] {
        try await load()
        let all_ids = try await tokenize(texts: texts)
        var vectors = [SparseVector](repeating: SparseVector(indices: [], values: []), count: texts.count)
        for batch in makeBatches(lengths: all_ids.map({ $0.count })) {
            let encoded = pad(batch.map({ all_ids[$0] }))
            let batchVectors = try embedTokensBatch(input_ids: encoded.input_ids, attention_mask: encoded.mask)
            // put each vector back at the position of its text, so the output order matches the input order
            for (position, textIndex) in batch.enumerated() {
                vectors[textIndex] = batchVectors[position]
            }
        }
        return vectors
    }
}

public func loadTokenizer(path: String) async throws -> Tokenizer {
    let modelFolder = URL(fileURLWithPath: path)
    let tokenizer = try await AutoTokenizer.from(modelFolder: modelFolder)
    return tokenizer
}

public func loadModel(path: String, workingPrecision: DType) throws -> [String: MLXArray] {
    let modelFile = if path.hasSuffix("/") {
        "\(path)model.safetensors"
    } else {
        "\(path)/model.safetensors"
    }
    let modelPath = URL(fileURLWithPath: modelFile)
    let arrays = try MLX.loadArrays(url: modelPath)
    // Half precision is about twice as fast on the GPU and uses half the memory.
    let converted = arrays.mapValues { (arr) -> MLXArray in
        if arr.dtype.isFloatingPoint && arr.dtype != workingPrecision {
            return arr.asType(workingPrecision)
        } else {
            return arr
        }
    }
    // MLX is lazy: force the work now, so the load time is the real load time.
    eval(converted.values)
    return converted
}

public struct SparseVector {
    public let indices: [Int32]
    public let values: [Float32]

    public init(indices: [Int32], values: [Float32]) {
        self.indices = indices
        self.values = values
    }
}

public enum SparseInferenceError: Error {
    case noTextsToEncode
    case layerMappingNotFound
}

public enum SPLADEModelName: Sendable {
    case ibmGranite30mSparse
    case spladev3
}

public struct SPLADEModelDetails: Decodable, Sendable, SparseModelDetails {
    public enum HiddenAct: String, Decodable, Sendable {
        case gelu, relu
    }

    public let hidden_act: HiddenAct
    public let pad_token_id: Int
    public let layer_norm_eps: Float
    public let num_attention_heads: Int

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
    let modelDetails: SPLADEModelDetails = try JSONDecoder().decode(SPLADEModelDetails.self, from: data)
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
    let vocab_size: Int
    let max_positions: Int
    // first row of the position table to use: 0 for BERT, 2 for RoBERTa (rows 0-1 are reserved)
    let position_offset: Int

    public init(
        layerCount: Int,
        hiddenSize: Int,
        intermediateSize: Int,
        vocabSize: Int,
        maxPositions: Int,
        typeVocabSize: Int,
        positionOffset: Int = 0,
        prefix: String,
        mlmDenseName: String,
        mlmLayerNormName: String,
        mlmBiasName: String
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
        mlm_dense = ModelLayer(name: "\(mlmDenseName).weight", shape: [h, h])
        mlm_dense_bias = ModelLayer(name: "\(mlmDenseName).bias", shape: [h])
        mlm_layernorm = ModelLayer(name: "\(mlmLayerNormName).weight", shape: [h])
        mlm_layernorm_bias = ModelLayer(name: "\(mlmLayerNormName).bias", shape: [h])
        mlm_output_bias = ModelLayer(name: mlmBiasName, shape: [vocabSize])

        self.layer_count = layerCount
        self.hidden_size = hiddenSize
        self.vocab_size = vocabSize
        self.max_positions = maxPositions
        self.position_offset = positionOffset
    }
}

public struct SPLADEModelConfig: Sendable, SparseModelConfig {
    public var sepId: Int
    public var clsId: Int
    public var layerMapping: SPLADEModelLayerMapping? = nil
    public var details: SPLADEModelDetails? = nil

    public init(sepId: Int, clsId: Int, layerMapping: SPLADEModelLayerMapping? = nil) {
        self.sepId = sepId
        self.clsId = clsId
        self.layerMapping = layerMapping
    }

    public mutating func loadDetails(path: String) throws {
        self.details = try loadModelDetails(path: path)
    }
}

public let SPLADEModelConfigMap = [
    SPLADEModelName.ibmGranite30mSparse: SPLADEModelConfig(sepId: 2, clsId: 0, layerMapping: SPLADEModelLayerMapping(
        layerCount: 6,
        hiddenSize: 384,
        intermediateSize: 1536,
        vocabSize: 50265,
        maxPositions: 514,
        typeVocabSize: 2,
        positionOffset: 2,
        prefix: "roberta",
        mlmDenseName: "lm_head.dense",
        mlmLayerNormName: "lm_head.layer_norm",
        mlmBiasName: "lm_head.bias"
    )),
    SPLADEModelName.spladev3: SPLADEModelConfig(sepId: 102, clsId: 101, layerMapping: SPLADEModelLayerMapping(
        layerCount: 12,
        hiddenSize: 768,
        intermediateSize: 3072,
        vocabSize: 30522,
        maxPositions: 512,
        typeVocabSize: 2,
        prefix: "bert",
        mlmDenseName: "cls.predictions.transform.dense",
        mlmLayerNormName: "cls.predictions.transform.LayerNorm",
        mlmBiasName: "cls.predictions.bias"
    ))
]

public enum WorkingPrecision {
    case float32, float16, bfloat16

    func toMlxDtype() -> DType {
        switch self {
            case .float32:
                return DType.float32
            case .float16:
                return DType.float16
            case .bfloat16:
                return DType.bfloat16
        }
    }
}

public struct SPLADEModel: SparseModel {
    public var tokenizer: Tokenizer? = nil
    public var model: [String: MLXArray]? = nil
    public var maxLength: Int = 512
    // The most padded tokens (texts in the batch x longest text) that embed() puts in one batch
    public var maxBatchTokens: Int = 4096
    // The most texts embed() puts in one batch: small batches keep the texts in a batch close in length
    public var maxBatchTexts: Int = 16
    public let modelPath: String
    public var modelConfig: SPLADEModelConfig
    public var workingPrecision: WorkingPrecision = .float16

    public init(modelPath: String, modelName: SPLADEModelName, maxLength: Int? = nil, workingPrecision: WorkingPrecision? = nil) throws {
        self.modelPath = modelPath
        self.modelConfig = SPLADEModelConfigMap[modelName]!
        let mapping = self.modelConfig.layerMapping!
        // never ask for more positions than the table holds
        let limit = mapping.max_positions - mapping.position_offset
        self.maxLength = min(maxLength ?? limit, limit)
        try self.modelConfig.loadDetails(path: modelPath)
        if self.modelConfig.layerMapping == nil {
            throw SparseInferenceError.layerMappingNotFound
        }
        if workingPrecision != nil {
            self.workingPrecision = workingPrecision!
        }
    }

    // Runs the transformer layers: [B, T] token ids -> [B, T, H] hidden states
    public mutating func hiddenStates(input_ids: MLXArray, attention_mask: MLXArray) throws -> MLXArray {
        try _ensureModel()
        let layerMapping = modelConfig.layerMapping!
        let word_table = model![layerMapping.word_table.name]!
        let position_table = model![layerMapping.position_table.name]!
        let type_table = model![layerMapping.type_table.name]!
        let word_vecs = word_table[input_ids]
        let offset = layerMapping.position_offset
        let pos_vecs = position_table[offset..<(offset + input_ids.shape[1])]
        let type_vecs = type_table[0]
        var x = word_vecs + pos_vecs + type_vecs
        x = layerNorm(x: x, weight: model![layerMapping.embedding_layernorm.name]!, bias: model![layerMapping.embedding_layernorm_bias.name]!, eps: modelConfig.details!.layer_norm_eps)
        // padding positions get a large negative score so softmax ignores them
        // (-1e4 instead of -1e9: float16 cannot hold very large numbers)
        let additiveMask = ((1 - attention_mask) * Float(-1e4))
            .reshaped([attention_mask.shape[0], 1, 1, attention_mask.shape[1]])
            .asType(workingPrecision.toMlxDtype())
        // apply attention + feed-forward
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
            // [B, T, H] -> [B, T, heads, headDim] -> [B, heads, T, headDim]
            q = q.reshaped([B, T, heads, headDim]).transposed(0, 2, 1, 3)
            k = k.reshaped([B, T, heads, headDim]).transposed(0, 2, 1, 3)
            v = v.reshaped([B, T, heads, headDim]).transposed(0, 2, 1, 3)
            // one fused GPU kernel: softmax(q k^T / sqrt(headDim) + mask) v
            // the mask is [B, 1, 1, T]: it broadcasts over heads and queries
            var out = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v,
                scale: 1 / sqrt(Float(headDim)),
                mask: .array(additiveMask)
            )  // [B, heads, T, headDim]
            out = out.transposed(0, 2, 1, 3).reshaped([B, T, H])
            out = out.matmul(Wo.T) + bo
            x = layerNorm(x: x + out, weight: model![layerMapping.attention_layernorm[layer].name]!, bias: model![layerMapping.attention_layernorm_bias[layer].name]!, eps: modelConfig.details!.layer_norm_eps)
            let W1 = model![layerMapping.w1_expand[layer].name]!
            let b1 = model![layerMapping.w1_expand_bias[layer].name]!
            let W2 = model![layerMapping.w2_shrink[layer].name]!
            let b2 = model![layerMapping.w2_shrink_bias[layer].name]!
            var h = if modelConfig.details!.hidden_act == .gelu {
                gelu(x.matmul(W1.T) + b1)
            } else {
                relu(x.matmul(W1.T) + b1)
            }
            h = h.matmul(W2.T) + b2
            x = layerNorm(x: x + h, weight: model![layerMapping.feed_forward_layernorm[layer].name]!, bias: model![layerMapping.feed_forward_layernorm_bias[layer].name]!, eps: modelConfig.details!.layer_norm_eps)
        }

        return x
    }

    // Final step: scores every token against the whole vocabulary, then keeps the strongest score per word
    public mutating func sparseVectors(hidden x: MLXArray, attention_mask: MLXArray) throws -> [SparseVector] {
        try _ensureModel()
        let layerMapping = modelConfig.layerMapping!
        let word_table = model![layerMapping.word_table.name]!
        // addMM(bias, a, b) is a @ b + bias in one GPU kernel
        var h = gelu(addMM(model![layerMapping.mlm_dense_bias.name]!, x, model![layerMapping.mlm_dense.name]!.T))
        h = layerNorm(x: h, weight: model![layerMapping.mlm_layernorm.name]!, bias: model![layerMapping.mlm_layernorm_bias.name]!, eps: modelConfig.details!.layer_norm_eps)
        var logits = addMM(model![layerMapping.mlm_output_bias.name]!, h, word_table.T) // [B, T, H] @ [H, V] -> [B, T, V]
        // padding tokens get a very negative score, so they never win the max below
        let paddingPenalty = ((1 - attention_mask) * Float(-1e4)).asType(workingPrecision.toMlxDtype())[0..., 0..., .newAxis] // [B, T, 1]
        logits = logits + paddingPenalty
        // relu and max give the same result in either order. Max first: relu then runs on [B, V] instead of [B, T, V]
        let strongest = relu(logits.max(axis: 1))  // [B, V]: per vocab word, its strongest score across tokens
        let vec = log(1 + strongest.asType(.float32)) // squash big values
        var all_vectors: [SparseVector] = []
        let flat = vec.asArray(Float32.self)
        let vocab = modelConfig.layerMapping!.vocab_size
        for b in 0..<vec.shape[0] {
            var indices: [Int32] = []
            var values: [Float32] = []
            for v in 0..<vocab {
                let val = flat[b * vocab + v]
                if val > 0.0 {
                    indices.append(Int32(v))
                    values.append(val)
                }
            }
            all_vectors.append(SparseVector(indices: indices, values: values))
        }

        return all_vectors
    }
}

func layerNorm(x: MLXArray, weight: MLXArray, bias: MLXArray, eps: Float) -> MLXArray {
    // fused GPU kernel: (x - mean) / sqrt(variance + eps) * weight + bias
    MLXFast.layerNorm(x, weight: weight, bias: bias, eps: eps)
}
