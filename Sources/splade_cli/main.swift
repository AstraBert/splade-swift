import splade_swift

func main() async throws {
    var model = SPLADEModel(modelPath: "granite-30m", modelName: SPLADEModelName.ibmGranite30mSparse)
    try await model.load()
    for (arrayName, array) in model.model! {
        print(arrayName, array.shape)
    }
}

try await main()
