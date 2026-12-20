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
    let details = try loadModelDetails(path: folder)
    #expect(details.hidden_act == .relu)
    #expect(details.pad_token_id == 7)
    #expect(details.layer_norm_eps == 1e-12)
    #expect(details.num_attention_heads == 12)
}

@Test func unsupportedActivationThrowsInsteadOfCrashing() throws {
    let folder = try makeModelFolder(hiddenAct: "silu")
    #expect(throws: (any Error).self) {
        try loadModelDetails(path: folder)
    }
}

// MARK: - Layer names

@Test func graniteLayerNamesFollowRobertaNaming() throws {
    let mapping = try #require(ModelConfig[.ibmGranite30mSparse]?.layerMapping)
    #expect(mapping.layer_count == 6)
    #expect(mapping.wq.count == 6)
    #expect(mapping.word_table.name == "roberta.embeddings.word_embeddings.weight")
    #expect(mapping.wq[5].name == "roberta.encoder.layer.5.attention.self.query.weight")
    #expect(mapping.mlm_output_bias.name == "lm_head.bias")
}

@Test func spladeV3LayerNamesFollowBertNaming() throws {
    let mapping = try #require(ModelConfig[.spladev3]?.layerMapping)
    #expect(mapping.layer_count == 12)
    #expect(mapping.wq.count == 12)
    #expect(mapping.word_table.name == "bert.embeddings.word_embeddings.weight")
    #expect(mapping.mlm_dense.name == "cls.predictions.transform.dense.weight")
}

@Test func robertaPositionsStartAtTwoAndBertAtZero() throws {
    #expect(ModelConfig[.ibmGranite30mSparse]?.layerMapping?.position_offset == 2)
    #expect(ModelConfig[.spladev3]?.layerMapping?.position_offset == 0)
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

// MARK: - Real model (skipped unless you point it to one)
//
// Run with the path of a splade-v3 folder, for example:
//   TEST_RUNNER_SPLADE_SPLADEV3_PATH=./splade-v3-safetensors xcodebuild test -scheme splade-swift ...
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
    let together = try await model.embed(texts: sampleTexts)
    #expect(together.count == sampleTexts.count)
    for (i, text) in sampleTexts.enumerated() {
        let alone = try await model.embed(texts: [text])
        #expect(cosineSimilarity(together[i], alone[0]) > 0.999)
    }
}

@Test(.enabled(if: spladeV3Path != nil, "set SPLADE_SPLADEV3_PATH to a splade-v3 folder"))
func batchSizeDoesNotChangeTheVectors() async throws {
    var model = try SPLADEModel(modelPath: spladeV3Path!, modelName: .spladev3)
    let batched = try await model.embed(texts: sampleTexts)
    model.maxBatchTexts = 1
    let oneByOne = try await model.embed(texts: sampleTexts)
    for i in sampleTexts.indices {
        #expect(cosineSimilarity(batched[i], oneByOne[i]) > 0.999)
    }
}

@Test(.enabled(if: spladeV3Path != nil, "set SPLADE_SPLADEV3_PATH to a splade-v3 folder"))
func vectorsAreSparseAndPositive() async throws {
    var model = try SPLADEModel(modelPath: spladeV3Path!, modelName: .spladev3)
    for vector in try await model.embed(texts: sampleTexts) {
        #expect(!vector.indices.isEmpty)
        #expect(vector.indices.count == vector.values.count)
        #expect(vector.values.allSatisfy({ $0 > 0 }))
        #expect(vector.indices.allSatisfy({ $0 >= 0 && $0 < 30522 }))
    }
}
