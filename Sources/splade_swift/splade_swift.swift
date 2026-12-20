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

    mutating func loadDetails(path: String) throws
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
    mutating func sparseVectors(hidden x: MLXArray, attention_mask: MLXArray, strategy: EmbeddingStrategy) throws -> [SparseVector]
    mutating func embedTokensBatch(input_ids: MLXArray, attention_mask: MLXArray, strategy: EmbeddingStrategy) throws -> [SparseVector]
    mutating func embed(texts: [String], strategy: EmbeddingStrategy) async throws -> [SparseVector]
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

    public mutating func embedTokensBatch(input_ids: MLXArray, attention_mask: MLXArray, strategy: EmbeddingStrategy) throws -> [SparseVector] {
        let hidden = try hiddenStates(input_ids: input_ids, attention_mask: attention_mask)
        return try sparseVectors(hidden: hidden, attention_mask: attention_mask, strategy: strategy)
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

public enum EmbeddingStrategy {
    case query, document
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
    case modelDetailsNotFound
}

public enum SPLADEModelName: Sendable {
    case ibmGranite30mSparse
    case spladev3
}

public enum HiddenAct: String, Decodable, Sendable {
    case gelu, relu
}

public struct SPLADEModelDetails: Decodable, Sendable, SparseModelDetails {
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

public func loadModelDetails<T: SparseModelDetails & Decodable & Sendable>(path: String) throws -> T {
    let configFile = if path.hasSuffix("/") {
        "\(path)config.json"
    } else {
        "\(path)/config.json"
    }
    let text = try String(contentsOfFile: configFile, encoding: .utf8)
    let data = text.data(using: .utf8)!
    let modelDetails: T = try JSONDecoder().decode(T.self, from: data)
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
    // strategy is ignored because SPLADE models don't have query/doc prefixes
    public mutating func sparseVectors(hidden x: MLXArray, attention_mask: MLXArray, strategy: EmbeddingStrategy) throws -> [SparseVector] {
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

    // here strategy is ignored, the models don't have prefixes
    public mutating func embed(texts: [String], strategy: EmbeddingStrategy) async throws -> [SparseVector] {
        try await load()
        let all_ids = try await tokenize(texts: texts)
        var vectors = [SparseVector](repeating: SparseVector(indices: [], values: []), count: texts.count)
        for batch in makeBatches(lengths: all_ids.map({ $0.count })) {
            let encoded = pad(batch.map({ all_ids[$0] }))
            let batchVectors = try embedTokensBatch(input_ids: encoded.input_ids, attention_mask: encoded.mask, strategy: strategy)
            // put each vector back at the position of its text, so the output order matches the input order
            for (position, textIndex) in batch.enumerated() {
                vectors[textIndex] = batchVectors[position]
            }
        }
        return vectors
    }
}

func layerNorm(x: MLXArray, weight: MLXArray, bias: MLXArray, eps: Float) -> MLXArray {
    // fused GPU kernel: (x - mean) / sqrt(variance + eps) * weight + bias
    MLXFast.layerNorm(x, weight: weight, bias: bias, eps: eps)
}


public struct RopeParametersInner: Decodable, Sendable {
    public let rope_theta: Float
    public let rope_type: String
}

public struct RopeParameters: Decodable, Sendable {
    public let full_attention: RopeParametersInner
    public let sliding_attention: RopeParametersInner
}

public enum LayerType: String, Decodable, Sendable {
    case full_attention, sliding_attention
}

public struct SparseUpModelDetails: SparseModelDetails, Decodable, Sendable {
    public let hidden_activation: HiddenAct
    public let pad_token_id: Int
    public let layer_norm_eps: Float
    public let num_attention_heads: Int
    public let num_hidden_layers: Int
    public let hidden_size: Int
    public let intermediate_size: Int
    public let local_attention: Int
    public let rope_parameters: RopeParameters
    public let norm_eps: Float
    public let logit_shift: Int
    public let position_top_k: Int
    public let query_prefix: String
    public let document_prefix: String
    public let vocab_size: Int
    public let global_attn_every_n_layers: Int
    public let layer_types: [LayerType]
    public let doc_max_length: Int
    public let query_max_length: Int
}

public struct SparseUpLayerMapping: Sendable {
    let tok_embeddings_weight: ModelLayer
    let norm_weight: ModelLayer
    let attn_norm_weight: [ModelLayer]
    let attn_wqkv_weight: [ModelLayer]
    let attn_wo_weight: [ModelLayer]
    let mlp_norm_weight: [ModelLayer]
    let mlp_wi_weight: [ModelLayer]
    let mlp_wo_weight: [ModelLayer]
    let final_norm_weight: ModelLayer
    let head_dense_weight: ModelLayer
    let head_norm_weight: ModelLayer
    let decoder_bias: ModelLayer
    let vocab_fold_index: ModelLayer

    init(details: SparseUpModelDetails, modelPrefix: String = "model") {
        self.tok_embeddings_weight = ModelLayer(name: "\(modelPrefix).embeddings.tok_embeddings.weight", shape: [details.vocab_size, details.hidden_size])
        self.norm_weight = ModelLayer(name: "\(modelPrefix).embeddings.norm.weight", shape: [details.hidden_size])
        var attn_norm_weight: [ModelLayer] = []
        var attn_wqkv_weight: [ModelLayer] = []
        var attn_wo_weight: [ModelLayer] = []
        var mlp_norm_weight: [ModelLayer] = []
        var mlp_wi_weight: [ModelLayer] = []
        var mlp_wo_weight: [ModelLayer] = []
        for i in 0..<details.num_hidden_layers {
            attn_norm_weight.append(ModelLayer(name:"\(modelPrefix).layers.\(i).attn_norm.weight", shape: [details.hidden_size]))
            attn_wqkv_weight.append(ModelLayer(name:"\(modelPrefix).layers.\(i).attn.Wqkv.weight", shape: [details.hidden_size * 3, details.hidden_size]))
            attn_wo_weight.append(ModelLayer(name:"\(modelPrefix).layers.\(i).attn.Wo.weight", shape: [details.hidden_size, details.hidden_size]))
            mlp_norm_weight.append(ModelLayer(name:"\(modelPrefix).layers.\(i).mlp_norm.weight", shape: [details.hidden_size]))
            mlp_wi_weight.append(ModelLayer(name:"\(modelPrefix).layers.\(i).mlp.Wi.weight", shape: [details.intermediate_size * 2, details.hidden_size]))
            mlp_wo_weight.append(ModelLayer(name:"\(modelPrefix).layers.\(i).mlp.Wo.weight", shape: [details.hidden_size, details.intermediate_size]))
        }
        self.attn_norm_weight = attn_norm_weight
        self.attn_wo_weight = attn_wo_weight
        self.attn_wqkv_weight = attn_wqkv_weight
        self.mlp_norm_weight = mlp_norm_weight
        self.mlp_wi_weight = mlp_wi_weight
        self.mlp_wo_weight = mlp_wo_weight
        self.head_dense_weight = ModelLayer(name: "head.dense.weight", shape: [details.hidden_size, details.hidden_size])
        self.head_norm_weight = ModelLayer(name: "head.norm.weight", shape: [details.hidden_size])
        self.decoder_bias = ModelLayer(name: "decoder.bias", shape: [details.vocab_size])
        self.vocab_fold_index = ModelLayer(name: "vocab_fold_index", shape: [details.vocab_size])
        self.final_norm_weight = ModelLayer(name: "\(modelPrefix).final_norm.weight", shape: [details.hidden_size])
    }
}

public struct SparseUpModelConfig: SparseModelConfig, Sendable {
    public var details: SparseUpModelDetails? = nil
    public var layerMapping: SparseUpLayerMapping? = nil
    public var modelPrefix: String = "model"

    public mutating func loadDetails(path: String) throws {
        self.details = try loadModelDetails(path: path)
        self.layerMapping = SparseUpLayerMapping(details: self.details!, modelPrefix: self.modelPrefix)
    }

    public init() {}
}

public enum SparseUpModelName: Sendable {
    case sparseupv2
}

public let SparseUpModelConfigMap: [SparseUpModelName: SparseUpModelConfig] = [
    SparseUpModelName.sparseupv2: SparseUpModelConfig()
]

public struct SparseUpModel: SparseModel {
    public var tokenizer: Tokenizer? = nil
    public var model: [String: MLXArray]? = nil
    public var maxLength: Int = 8192
    // The most padded tokens (texts in the batch x longest text) that embed() puts in one batch
    public var maxBatchTokens: Int = 4096
    // The most texts embed() puts in one batch: small batches keep the texts in a batch close in length
    public var maxBatchTexts: Int = 16
    public let modelPath: String
    public var modelConfig: SparseUpModelConfig
    public var workingPrecision: WorkingPrecision = .bfloat16
    public var queryPrefixTokens: Int? = nil
    public var docPrefixTokens: Int? = nil
    public let nBlocks: Int
    public let blockDim: Int
    let keepBestCompiled: (MLXArray, MLXArray, MLXArray) -> MLXArray

    public init(modelPath: String, modelName: SparseUpModelName, workingPrecision: WorkingPrecision? = nil) throws {
        self.modelPath = modelPath
        self.modelConfig = SparseUpModelConfigMap[modelName]!
        try self.modelConfig.loadDetails(path: modelPath)
        if self.modelConfig.layerMapping == nil {
            throw SparseInferenceError.layerMappingNotFound
        }
        if workingPrecision != nil {
            self.workingPrecision = workingPrecision!
        }
        let shift = Float(self.modelConfig.details!.logit_shift)
        self.keepBestCompiled = compile(shapeless: true) { keepBest(scores: $0,
        cutRaw: $1, counted: $2, shift: shift) }
        let cut = cutToNBlocks(vocabSize: self.modelConfig.details!.vocab_size)
        self.nBlocks = cut.n
        self.blockDim = cut.count
    }

    public mutating func _ensureTokenizer() async throws {
        if tokenizer == nil {
            tokenizer = try await loadTokenizer(path: modelPath)
        }
        if queryPrefixTokens == nil {
            let tokens = tokenizer!.encode(text: modelConfig.details!.query_prefix, addSpecialTokens: false)
            queryPrefixTokens = tokens.count
        }
        if docPrefixTokens == nil {
            let tokens = tokenizer!.encode(text: modelConfig.details!.document_prefix, addSpecialTokens: false)
            docPrefixTokens = tokens.count
        }
    }

    public mutating func hiddenStates(input_ids: MLXArray, attention_mask: MLXArray) throws -> MLXArray {
        try _ensureModel()
        let layerMapping = modelConfig.layerMapping!
        let wordTable = model![layerMapping.tok_embeddings_weight.name]!
        let windowSize = modelConfig.details!.local_attention / 2
        let penalties = computePenaltyArrays(T: input_ids.shape[1], window: windowSize, attentionMask: attention_mask, workingPrecision: workingPrecision)
        var x = wordTable[input_ids] // [vocab_size, hidden_size][n_batches, padded_length] -> [n_batches, padded_length, hidden_size]
        x = MLXFast.layerNorm(x, weight: model![layerMapping.norm_weight.name]!, bias: nil, eps: modelConfig.details!.layer_norm_eps)
        for layer in 0..<modelConfig.details!.num_hidden_layers {
            let h = if layer == 0 {
                // 0 has no normalization for attention
                x
            } else {
                MLXFast.layerNorm(x, weight: model![layerMapping.attn_norm_weight[layer].name]!, eps: modelConfig.details!.layer_norm_eps)
            }
            let layerType = modelConfig.details!.layer_types[layer]
            let (penalty, ropeBase) = if layerType == .full_attention {
                (penalties.penaltyFull, modelConfig.details!.rope_parameters.full_attention.rope_theta)
            } else {
                (penalties.penaltyNear, modelConfig.details!.rope_parameters.sliding_attention.rope_theta)
            }
            let qkv = h.matmul(model![layerMapping.attn_wqkv_weight[layer].name]!.T)
            let a = qkv.split(parts: 3, axis: -1)
            var (q, k, v) = (a[0], a[1], a[2])
            // reshape each matrix from [B, T, hidden_dim] -> [B, T, num_attention_heads, local_attention / 2] -> transpose [0, 2, 1, 3]
            q = q.reshaped(q.shape[0], q.shape[1], modelConfig.details!.num_attention_heads, windowSize)
            q = q.transposed(0, 2, 1, 3)
            k = k.reshaped(k.shape[0], k.shape[1], modelConfig.details!.num_attention_heads, windowSize)
            k = k.transposed(0, 2, 1, 3)
            v = v.reshaped(v.shape[0], v.shape[1], modelConfig.details!.num_attention_heads, windowSize)
            v = v.transposed(0, 2, 1, 3)
            // positional rotation of queries and keys
            q = MLXFast.RoPE(q, dimensions: q.shape[3], traditional: false, base: ropeBase, scale: 1.0, offset: 0)
            k = MLXFast.RoPE(k, dimensions: q.shape[3], traditional: false, base: ropeBase, scale: 1.0, offset: 0)
            // apply attention
            var out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1/8, mask: .array(penalty))
            // undo heads
            out = out.transposed(0, 2, 1, 3).reshaped(input_ids.shape[0], input_ids.shape[1], modelConfig.details!.hidden_size)
            out = out.matmul(model![layerMapping.attn_wo_weight[layer].name]!.T)
            x = x + out
            let h2 = MLXFast.layerNorm(x, weight: model![layerMapping.mlp_norm_weight[layer].name], bias: nil, eps: modelConfig.details!.layer_norm_eps)
            let both = h2.matmul(model![layerMapping.mlp_wi_weight[layer].name]!.T)
            let bothSplit = both.split(parts: 2, axis: -1)
            let (signal, gate) = (bothSplit[0], bothSplit[1])
            let feedOut = (gelu(signal) * gate).matmul(model![layerMapping.mlp_wo_weight[layer].name]!.T)
            x = x + feedOut
        }
        return x
    }

    public mutating func sparseVectors(hidden x: MLXArray, attention_mask: MLXArray, strategy: EmbeddingStrategy) throws -> [SparseVector] {
        let layerMapping = modelConfig.layerMapping!
        let wordTable = model![layerMapping.tok_embeddings_weight.name]!
        let n = switch strategy {
            case .query:
                queryPrefixTokens!
            case .document:
                docPrefixTokens!
        }
        // exclude the prefix tokens (set them to 0)
        let counted = concatenated([
              attention_mask[0..., ..<1],
              MLXArray.zeros(like: attention_mask[0..., 1..<(1 + n)]),
              attention_mask[0..., (1 + n)...],
          ], axis: 1).asType(workingPrecision.toMlxDtype())
        var best = MLX.zeros([x.shape[0], modelConfig.details!.vocab_size])
        for start in stride(from: 0, to: x.shape[1], by: 512) {
            let end = min(start + 512, x.shape[1])
            let piece = x[0..., start..<end]
            var h = MLXFast.layerNorm(piece, weight: model![layerMapping.final_norm_weight.name]!, bias: nil, eps: modelConfig.details!.layer_norm_eps)
            h = gelu(h.matmul(model![layerMapping.head_dense_weight.name]!.T))
            h = MLXFast.layerNorm(h, weight: model![layerMapping.head_norm_weight.name]!, bias: nil, eps: modelConfig.details!.layer_norm_eps)
            let scores = addMM(model![layerMapping.decoder_bias.name]!, h, wordTable.T)
            let blocks = scores.reshaped(scores.shape[0], scores.shape[1], nBlocks, blockDim)
            let bestInBlock = top(blocks, k: modelConfig.details!.position_top_k, axis: -1)
            let candidates = bestInBlock.reshaped(scores.shape[0], scores.shape[1], nBlocks * modelConfig.details!.position_top_k)
            let cutRaw = top(candidates, k: modelConfig.details!.position_top_k, axis: -1).min(axis: -1, keepDims: true)
            let s = keepBestCompiled(scores, cutRaw, counted[0..., start..<end, .newAxis])
            best = maximum(best, s.max(axis: 1).asType(.float32))
        }
        let result = log(1 + best) // best score per word over all tokens -> apply log -> [B, vocab_size]
        var folded = MLXArray.zeros(result.shape)
        folded = folded.at[0..., model![layerMapping.vocab_fold_index.name]!].maximum(result)

        var all_vectors: [SparseVector] = []
        let flat = folded.asArray(Float32.self)
        let vocab = modelConfig.details!.vocab_size
        for b in 0..<folded.shape[0] {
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

    public mutating func embed(texts: [String], strategy: EmbeddingStrategy) async throws -> [SparseVector] {
        try await load()
        let prefix = switch strategy {
            case .query:
                modelConfig.details!.query_prefix
            case .document:
                modelConfig.details!.document_prefix
        }
        maxLength = switch strategy {
            case .query:
                modelConfig.details!.query_max_length
            case .document:
                modelConfig.details!.doc_max_length
        }
        let prefixed = texts.map { (t) -> String in
            if t.starts(with: prefix) {
                return t
            } else {
                return prefix + " " + t
            }
        }
        let all_ids = try await tokenize(texts: prefixed)
        var vectors = [SparseVector](repeating: SparseVector(indices: [], values: []), count: texts.count)
        for batch in makeBatches(lengths: all_ids.map({ $0.count })) {
            let encoded = pad(batch.map({ all_ids[$0] }))
            let batchVectors = try embedTokensBatch(input_ids: encoded.input_ids, attention_mask: encoded.mask, strategy: strategy)
            // put each vector back at the position of its text, so the output order matches the input order
            for (position, textIndex) in batch.enumerated() {
                vectors[textIndex] = batchVectors[position]
            }
        }
        return vectors
    }
}

func computePenaltyArrays(T: Int, window: Int, attentionMask: MLXArray, workingPrecision: WorkingPrecision) -> (penaltyFull: MLXArray, penaltyNear: MLXArray) {
    // position of the token that looks around to find other tokens in its window
    let i = MLXArray.arange(T)[0..., .newAxis] // [T, 1]
    // position of the tokens that might fall within the window
    let j = MLXArray.arange(T)[.newAxis, 0...] // [1, T]
    // True if tokens fall within the window
    let near = (i - j).abs() .<= window // broadcasts to [T, T]
    // False at padding tokens
    let real = attentionMask[0..., .newAxis, .newAxis, 0...] .== 1 // [B, 1, 1, T]
    // padding only
    let allowedFull = real
    // padding + distances
    let allowedNear = real & near[.newAxis, .newAxis, 0..., 0...]

    // 0 where allowed, very negative where not -> feeds into softmax, that trasnforms
    // into 0 whatever is very negative
    let penaltyFull = which(allowedFull, 0, Float(-1e4)).asType(workingPrecision.toMlxDtype())
    let penaltyNear = which(allowedNear, 0, Float(-1e4)).asType(workingPrecision.toMlxDtype())

    return (penaltyFull, penaltyNear)
}

// scores and cutRaw must be sent already shifted,
// and counted must be sent as already shrank
func keepBest(scores: MLXArray, cutRaw: MLXArray, counted: MLXArray, shift: Float) -> MLXArray {
    var s = maximum(scores - shift, 0)
    var cut = maximum(cutRaw - shift, 0)
    cut = which(counted .> 0, cut, Float.infinity)
    s = which(s .>= cut, s, 0)
    return s
}

func cutToNBlocks(vocabSize: Int) -> (n: Int, count: Int) {
    if vocabSize < 2048 {
        return (1, vocabSize)
    }
    var i = 2;
    while true {
        if vocabSize % i == 0 && vocabSize / i < 2048 {
            return (i, vocabSize / i)
        }
        i += 1
    }
}
