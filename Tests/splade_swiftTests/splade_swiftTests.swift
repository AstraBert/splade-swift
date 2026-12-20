import Foundation
import Testing
import MLX
@testable import splade_swift

// MARK: - Helpers

// Makes a folder with only a config.json: enough to create a SPLADEModel, without any weights
func makeModelFolder(hiddenAct: String = "gelu", padTokenId: Int = 0) throws -> String {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let config = """
    {"hidden_act": "\(hiddenAct)", "pad_token_id": \(padTokenId), "layer_norm_eps": 1e-12, "num_attention_heads": 12}
    """
    try config.write(to: folder.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
    return folder.path
}

func makeModel(
    name: SPLADEModelName = .spladev3,
    padTokenId: Int = 0,
    maxLength: Int? = nil
) throws -> SPLADEModel {
    let folder = try makeModelFolder(padTokenId: padTokenId)
    return try SPLADEModel(modelPath: folder, modelName: name, maxLength: maxLength)
}

func isClose(_ a: [Float], _ b: [Float], tolerance: Float = 1e-4) -> Bool {
    a.count == b.count && zip(a, b).allSatisfy { abs($0 - $1) <= tolerance }
}

// MARK: - Model details (config.json)

@Test func modelDetailsAreReadFromConfig() throws {
    let folder = try makeModelFolder(hiddenAct: "relu", padTokenId: 7)
    let details: SPLADEModelDetails = try loadModelDetails(path: folder)
    #expect(details.hidden_act == .relu)
    #expect(details.pad_token_id == 7)
    #expect(details.layer_norm_eps == 1e-12)
    #expect(details.num_attention_heads == 12)
}

@Test func unsupportedActivationThrowsInsteadOfCrashing() throws {
    let folder = try makeModelFolder(hiddenAct: "silu")
    #expect(throws: (any Error).self) {
        let _: SPLADEModelDetails = try loadModelDetails(path: folder)
    }
}

// MARK: - Layer names

@Test func graniteLayerNamesFollowRobertaNaming() throws {
    let mapping = try #require(SPLADEModelConfigMap[.ibmGranite30mSparse]?.layerMapping)
    #expect(mapping.layer_count == 6)
    #expect(mapping.wq.count == 6)
    #expect(mapping.word_table.name == "roberta.embeddings.word_embeddings.weight")
    #expect(mapping.wq[5].name == "roberta.encoder.layer.5.attention.self.query.weight")
    #expect(mapping.mlm_output_bias.name == "lm_head.bias")
}

@Test func spladeV3LayerNamesFollowBertNaming() throws {
    let mapping = try #require(SPLADEModelConfigMap[.spladev3]?.layerMapping)
    #expect(mapping.layer_count == 12)
    #expect(mapping.wq.count == 12)
    #expect(mapping.word_table.name == "bert.embeddings.word_embeddings.weight")
    #expect(mapping.mlm_dense.name == "cls.predictions.transform.dense.weight")
}

@Test func robertaPositionsStartAtTwoAndBertAtZero() throws {
    #expect(SPLADEModelConfigMap[.ibmGranite30mSparse]?.layerMapping?.position_offset == 2)
    #expect(SPLADEModelConfigMap[.spladev3]?.layerMapping?.position_offset == 0)
}

// MARK: - maxLength

@Test func maxLengthDefaultsToWhatThePositionTableHolds() throws {
    // granite: 514 rows, the first 2 are reserved. splade-v3: 512 rows.
    #expect(try makeModel(name: .ibmGranite30mSparse).maxLength == 512)
    #expect(try makeModel(name: .spladev3).maxLength == 512)
}

@Test func maxLengthCanBeLowered() throws {
    #expect(try makeModel(maxLength: 128).maxLength == 128)
}

@Test func maxLengthIsCappedToThePositionTable() throws {
    #expect(try makeModel(maxLength: 1000).maxLength == 512)
}

// MARK: - Batching

@Test func everyTextLandsInExactlyOneBatch() throws {
    let model = try makeModel()
    let lengths = [5, 300, 12, 7, 300, 40, 9]
    let batches = model.makeBatches(lengths: lengths)
    #expect(batches.flatMap({ $0 }).sorted() == Array(lengths.indices))
}

@Test func batchesGoFromShortestToLongest() throws {
    let model = try makeModel()
    let lengths = [50, 10, 400, 30, 20]
    let ordered = model.makeBatches(lengths: lengths).flatMap({ $0 }).map({ lengths[$0] })
    #expect(ordered == ordered.sorted())
}

@Test func batchesHoldNoMoreThanMaxBatchTexts() throws {
    var model = try makeModel()
    model.maxBatchTexts = 3
    let batches = model.makeBatches(lengths: Array(1...10))
    #expect(batches.allSatisfy({ $0.count <= 3 }))
    #expect(batches.count == 4)
}

@Test func batchesStayUnderMaxBatchTokens() throws {
    var model = try makeModel()
    model.maxBatchTokens = 100
    // 10, 20 and 30 fit (3 texts x 30 = 90 tokens), adding 40 would make 4 x 40 = 160
    let batches = model.makeBatches(lengths: [10, 20, 30, 40])
    #expect(batches == [[0, 1, 2], [3]])
}

@Test func aTextLongerThanTheBudgetGetsItsOwnBatch() throws {
    var model = try makeModel()
    model.maxBatchTokens = 100
    #expect(model.makeBatches(lengths: [5, 512]) == [[0], [1]])
}

@Test func noTextsMeansNoBatches() throws {
    let model = try makeModel()
    #expect(model.makeBatches(lengths: []).isEmpty)
}

// MARK: - Padding

@Test func padFillsShortTextsWithThePadTokenAndMasksThem() throws {
    let model = try makeModel(padTokenId: 5)
    let padded = model.pad([[101, 7, 102], [101, 102]])
    #expect(padded.input_ids.shape == [2, 3])
    #expect(padded.input_ids.asArray(Int32.self) == [101, 7, 102, 101, 102, 5])
    #expect(padded.mask.asArray(Float.self) == [1, 1, 1, 1, 1, 0])
}

@Test func encodingNoTextsThrows() async throws {
    var model = try makeModel()
    do {
        _ = try await model.batchEncode(texts: [])
        Issue.record("batchEncode should throw when there are no texts")
    } catch SparseInferenceError.noTextsToEncode {
        // expected
    } catch {
        Issue.record("wrong error: \(error)")
    }
}

// MARK: - Math

@Test func layerNormMatchesTheFormula() throws {
    let x = MLXArray([1, 2, 3, 4] as [Float], [1, 1, 4])
    let weight = MLXArray([2, 2, 2, 2] as [Float])
    let bias = MLXArray([1, 1, 1, 1] as [Float])
    let eps: Float = 1e-5

    // mean is 2.5 and variance is 1.25
    let scale = 1 / (1.25 + eps).squareRoot()
    let expected = [1, 2, 3, 4].map { ($0 - 2.5) * scale * 2 + 1 }

    let result = layerNorm(x: x, weight: weight, bias: bias, eps: eps)
    #expect(result.shape == [1, 1, 4])
    #expect(isClose(result.asArray(Float.self), expected))
}

// MARK: - SPARSEUP: config, layer names, attention window (no weights needed)

func makeSparseUpFolder() throws -> String {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    // Same keys as the real config.json, with 6 layers instead of 22
    let config = """
    {
      "hidden_activation": "gelu", "pad_token_id": 50283, "layer_norm_eps": 1e-05, "norm_eps": 1e-05,
      "num_attention_heads": 12, "num_hidden_layers": 6, "hidden_size": 768, "intermediate_size": 1152,
      "local_attention": 128, "global_attn_every_n_layers": 3,
      "layer_types": ["full_attention", "sliding_attention", "sliding_attention",
                      "full_attention", "sliding_attention", "sliding_attention"],
      "rope_parameters": {
        "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
      },
      "logit_shift": 18, "position_top_k": 12, "query_prefix": "[Q]", "document_prefix": "[D]",
      "vocab_size": 50370, "doc_max_length": 8192, "query_max_length": 8192
    }
    """
    try config.write(to: folder.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
    return folder.path
}

@Test func sparseUpDetailsAreReadFromConfig() throws {
    let details: SparseUpModelDetails = try loadModelDetails(path: try makeSparseUpFolder())
    #expect(details.layer_types[0] == .full_attention)
    #expect(details.layer_types[1] == .sliding_attention)
    #expect(details.local_attention == 128)
    #expect(details.logit_shift == 18)
    #expect(details.position_top_k == 12)
    #expect(details.doc_max_length == 8192)
    #expect(details.document_prefix == "[D]")
    #expect(details.rope_parameters.full_attention.rope_theta == 160000)
    #expect(details.rope_parameters.sliding_attention.rope_theta == 10000)
}

@Test func sparseUpLayerNamesFollowModernBertNaming() throws {
    let model = try SparseUpModel(modelPath: try makeSparseUpFolder(), modelName: .sparseupv2)
    let mapping = try #require(model.modelConfig.layerMapping)
    #expect(mapping.attn_wqkv_weight.count == 6)
    #expect(mapping.tok_embeddings_weight.name == "model.embeddings.tok_embeddings.weight")
    #expect(mapping.attn_wqkv_weight[3].name == "model.layers.3.attn.Wqkv.weight")
    #expect(mapping.mlp_wi_weight[3].name == "model.layers.3.mlp.Wi.weight")
    // Wi holds both halves of the gated feed-forward: 2 x 1152 rows
    #expect(mapping.mlp_wi_weight[0].shape == [2304, 768])
    #expect(mapping.decoder_bias.name == "decoder.bias")
    #expect(mapping.vocab_fold_index.name == "vocab_fold_index")
}

@Test func sparseUpRunsInBfloat16UnlessToldOtherwise() throws {
    let folder = try makeSparseUpFolder()
    #expect(try SparseUpModel(modelPath: folder, modelName: .sparseupv2).workingPrecision == .bfloat16)
    #expect(try SparseUpModel(modelPath: folder, modelName: .sparseupv2, workingPrecision: .float32).workingPrecision == .float32)
}

// Window of 1 on 5 tokens, the last one is padding. 0 = may look at it, -10000 = may not.
@Test func attentionWindowAndPaddingPenalties() throws {
    let mask = MLXArray([1, 1, 1, 1, 0] as [Float], [1, 5])
    let penalties = computePenaltyArrays(T: 5, window: 1, attentionMask: mask, workingPrecision: .float32)
    let no: Float = -10000

    // full attention: only padding is hidden
    #expect(penalties.penaltyFull.shape == [1, 1, 1, 5])
    #expect(isClose(penalties.penaltyFull.asArray(Float.self), [0, 0, 0, 0, no]))

    // sliding attention: only neighbours (distance <= 1) that are not padding
    #expect(penalties.penaltyNear.shape == [1, 1, 5, 5])
    let expected: [Float] = [
        0,  0,  no, no, no,
        0,  0,  0,  no, no,
        no, 0,  0,  0,  no,
        no, no, 0,  0,  no,
        no, no, no, 0,  no,
    ]
    #expect(isClose(penalties.penaltyNear.asArray(Float.self), expected))
}

// MARK: - Real models (skipped unless you point them to a folder)
//
// Run with the path of a model folder, for example:
//   TEST_RUNNER_SPLADE_SPLADEV3_PATH=./splade-v3-safetensors xcodebuild test -scheme splade-swift ...
//   TEST_RUNNER_SPLADE_SPARSEUP_PATH=./linkup-sparseup-embed-v2 xcodebuild test -scheme splade-swift ...
// (xcodebuild hands variables that start with TEST_RUNNER_ to the tests, without that prefix)

let spladeV3Path = ProcessInfo.processInfo.environment["SPLADE_SPLADEV3_PATH"]

func cosineSimilarity(_ a: SparseVector, _ b: SparseVector) -> Float {
    let weightsOfB = Dictionary(uniqueKeysWithValues: zip(b.indices, b.values))
    let dot = zip(a.indices, a.values).reduce(Float(0)) { $0 + $1.1 * (weightsOfB[$1.0] ?? 0) }
    let normA = a.values.reduce(0) { $0 + $1 * $1 }.squareRoot()
    let normB = b.values.reduce(0) { $0 + $1 * $1 }.squareRoot()
    return dot / (normA * normB)
}

let sampleTexts = [
    "The mitochondria is the organelle that produces most of the chemical energy a cell needs, and it has its own small genome.",
    "hello world",
    "What is the capital of France?",
]

@Test(.enabled(if: spladeV3Path != nil, "set SPLADE_SPLADEV3_PATH to a splade-v3 folder"))
func vectorsComeBackInTheOrderOfTheTexts() async throws {
    var model = try SPLADEModel(modelPath: spladeV3Path!, modelName: .spladev3)
    let together = try await model.embed(texts: sampleTexts, strategy: .document)
    #expect(together.count == sampleTexts.count)
    for (i, text) in sampleTexts.enumerated() {
        let alone = try await model.embed(texts: [text], strategy: .document)
        #expect(cosineSimilarity(together[i], alone[0]) > 0.999)
    }
}

@Test(.enabled(if: spladeV3Path != nil, "set SPLADE_SPLADEV3_PATH to a splade-v3 folder"))
func batchSizeDoesNotChangeTheVectors() async throws {
    var model = try SPLADEModel(modelPath: spladeV3Path!, modelName: .spladev3)
    let batched = try await model.embed(texts: sampleTexts, strategy: .document)
    model.maxBatchTexts = 1
    let oneByOne = try await model.embed(texts: sampleTexts, strategy: .document)
    for i in sampleTexts.indices {
        #expect(cosineSimilarity(batched[i], oneByOne[i]) > 0.999)
    }
}

@Test(.enabled(if: spladeV3Path != nil, "set SPLADE_SPLADEV3_PATH to a splade-v3 folder"))
func vectorsAreSparseAndPositive() async throws {
    var model = try SPLADEModel(modelPath: spladeV3Path!, modelName: .spladev3)
    for vector in try await model.embed(texts: sampleTexts, strategy: .document) {
        #expect(!vector.indices.isEmpty)
        #expect(vector.indices.count == vector.values.count)
        #expect(vector.values.allSatisfy({ $0 > 0 }))
        #expect(vector.indices.allSatisfy({ $0 >= 0 && $0 < 30522 }))
    }
}

// MARK: - Real SPARSEUP model

let sparseUpPath = ProcessInfo.processInfo.environment["SPLADE_SPARSEUP_PATH"]

// "word word word ...": about one token per word
func repeatedWords(_ count: Int) -> String {
    Array(repeating: "word", count: count).joined(separator: " ")
}

// float32 keeps half-precision noise out of these tests: they check the batching, not the precision
func makeSparseUp() throws -> SparseUpModel {
    try SparseUpModel(modelPath: sparseUpPath!, modelName: .sparseupv2, workingPrecision: .float32)
}

// Short texts plus one that needs two 512-token chunks in the head
let sparseUpTexts = sampleTexts + [repeatedWords(700)]

@Test(.enabled(if: sparseUpPath != nil, "set SPLADE_SPARSEUP_PATH to a sparseup folder"))
func sparseUpVectorsComeBackInTheOrderOfTheTexts() async throws {
    var model = try makeSparseUp()
    let together = try await model.embed(texts: sparseUpTexts, strategy: .document)
    #expect(together.count == sparseUpTexts.count)
    for (i, text) in sparseUpTexts.enumerated() {
        let alone = try await model.embed(texts: [text], strategy: .document)
        #expect(cosineSimilarity(together[i], alone[0]) > 0.999)
    }
}

@Test(.enabled(if: sparseUpPath != nil, "set SPLADE_SPARSEUP_PATH to a sparseup folder"))
func sparseUpBatchSizeDoesNotChangeTheVectors() async throws {
    var model = try makeSparseUp()
    let batched = try await model.embed(texts: sparseUpTexts, strategy: .document)
    model.maxBatchTexts = 1
    let oneByOne = try await model.embed(texts: sparseUpTexts, strategy: .document)
    for i in sparseUpTexts.indices {
        #expect(cosineSimilarity(batched[i], oneByOne[i]) > 0.999)
    }
}

@Test(.enabled(if: sparseUpPath != nil, "set SPLADE_SPARSEUP_PATH to a sparseup folder"))
func sparseUpVectorsAreSparseAndPositive() async throws {
    var model = try makeSparseUp()
    for strategy in [EmbeddingStrategy.query, .document] {
        for vector in try await model.embed(texts: sparseUpTexts, strategy: strategy) {
            #expect(!vector.indices.isEmpty)
            #expect(vector.indices.count == vector.values.count)
            #expect(vector.values.allSatisfy({ $0 > 0 }))
            #expect(vector.indices.allSatisfy({ $0 >= 0 && $0 < 50370 }))
        }
    }
}

@Test(.enabled(if: sparseUpPath != nil, "set SPLADE_SPARSEUP_PATH to a sparseup folder"))
func sparseUpQueriesAndDocumentsUseDifferentPrefixes() async throws {
    var model = try makeSparseUp()
    let asQuery = try await model.embed(texts: [sampleTexts[0]], strategy: .query)
    let asDocument = try await model.embed(texts: [sampleTexts[0]], strategy: .document)
    #expect(asQuery[0].values != asDocument[0].values)
}

// The head scores tokens 512 at a time: lengths around the chunk size are where it can break.
@Test(.enabled(if: sparseUpPath != nil, "set SPLADE_SPARSEUP_PATH to a sparseup folder"))
func sparseUpHandlesLengthsAroundTheChunkSize() async throws {
    var model = try makeSparseUp()
    // tokens of "[D] word word ..." that are not "word": start, end and prefix tokens
    let extra = try await model.tokenize(texts: ["[D] " + repeatedWords(10)])[0].count - 10
    for tokens in [511, 512, 513, 1024] {
        let vectors = try await model.embed(texts: [repeatedWords(tokens - extra)], strategy: .document)
        #expect(!vectors[0].indices.isEmpty, "\(tokens) tokens")
    }
}
