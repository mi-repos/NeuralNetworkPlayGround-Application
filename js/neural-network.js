class NeuralNetwork {
    constructor(inputNodes, hiddenNodes, outputNodes) {
        this.inputNodes = inputNodes;
        this.hiddenNodes = hiddenNodes;
        this.outputNodes = outputNodes;
        
        // Initialize weights with random values
        this.weightsInputHidden = this.randomMatrix(hiddenNodes, inputNodes);
        this.weightsHiddenOutput = this.randomMatrix(outputNodes, hiddenNodes);
        
        // Initialize biases with random values
        this.biasHidden = this.randomMatrix(hiddenNodes, 1);
        this.biasOutput = this.randomMatrix(outputNodes, 1);
        
        this.learningRate = 0.1;
    }
    
    randomMatrix(rows, cols) {
        return Array.from({ length: rows }, () => 
            Array.from({ length: cols }, () => Math.random() * 2 - 1)
        );
    }
    
    sigmoid(x) {
        return 1 / (1 + Math.exp(-x));
    }
    
    sigmoidDerivative(x) {
        return x * (1 - x);
    }
    
    forwardPass(inputArray) {
        // Convert input array to matrix
        let inputs = inputArray.map(val => [val]);
        
        // Calculate hidden layer outputs
        let hiddenInputs = this.multiplyMatrices(this.weightsInputHidden, inputs);
        hiddenInputs = this.addMatrices(hiddenInputs, this.biasHidden);
        let hiddenOutputs = this.applyActivation(hiddenInputs, this.sigmoid);
        
        // Calculate output layer outputs
        let finalInputs = this.multiplyMatrices(this.weightsHiddenOutput, hiddenOutputs);
        finalInputs = this.addMatrices(finalInputs, this.biasOutput);
        let finalOutputs = this.applyActivation(finalInputs, this.sigmoid);
        
        return {
            inputs: inputs,
            hiddenOutputs: hiddenOutputs,
            finalOutputs: finalOutputs
        };
    }
    
    train(inputArray, targetArray) {
        // Forward pass
        let { inputs, hiddenOutputs, finalOutputs } = this.forwardPass(inputArray);
        let targets = targetArray.map(val => [val]);
        
        // Calculate output layer errors
        let outputErrors = this.subtractMatrices(targets, finalOutputs);
        
        // Calculate output layer gradients
        let outputGradients = this.applyActivation(finalOutputs, this.sigmoidDerivative);
        outputGradients = this.multiplyElements(outputGradients, outputErrors);
        outputGradients = this.scalarMultiply(outputGradients, this.learningRate);
        
        // Calculate hidden layer errors
        let weightsHiddenOutputT = this.transpose(this.weightsHiddenOutput);
        let hiddenErrors = this.multiplyMatrices(weightsHiddenOutputT, outputErrors);
        
        // Calculate hidden layer gradients
        let hiddenGradients = this.applyActivation(hiddenOutputs, this.sigmoidDerivative);
        hiddenGradients = this.multiplyElements(hiddenGradients, hiddenErrors);
        hiddenGradients = this.scalarMultiply(hiddenGradients, this.learningRate);
        
        // Update weights and biases
        let hiddenOutputsT = this.transpose(hiddenOutputs);
        let weightsHiddenOutputDeltas = this.multiplyMatrices(outputGradients, hiddenOutputsT);
        this.weightsHiddenOutput = this.addMatrices(this.weightsHiddenOutput, weightsHiddenOutputDeltas);
        this.biasOutput = this.addMatrices(this.biasOutput, outputGradients);
        
        let inputsT = this.transpose(inputs);
        let weightsInputHiddenDeltas = this.multiplyMatrices(hiddenGradients, inputsT);
        this.weightsInputHidden = this.addMatrices(this.weightsInputHidden, weightsInputHiddenDeltas);
        this.biasHidden = this.addMatrices(this.biasHidden, hiddenGradients);
        
        // Calculate mean squared error
        let error = outputErrors.flat().reduce((sum, err) => sum + Math.abs(err), 0) / outputErrors.length;
        
        return error;
    }
    
    predict(inputArray) {
        let result = this.forwardPass(inputArray);
        return result.finalOutputs.flat();
    }
    
    // Matrix operations
    multiplyMatrices(a, b) {
        let result = [];
        for (let i = 0; i < a.length; i++) {
            result[i] = [];
            for (let j = 0; j < b[0].length; j++) {
                let sum = 0;
                for (let k = 0; k < a[0].length; k++) {
                    sum += a[i][k] * b[k][j];
                }
                result[i][j] = sum;
            }
        }
        return result;
    }
    
    addMatrices(a, b) {
        return a.map((row, i) => row.map((val, j) => val + b[i][j]));
    }
    
    subtractMatrices(a, b) {
        return a.map((row, i) => row.map((val, j) => val - b[i][j]));
    }
    
    multiplyElements(a, b) {
        return a.map((row, i) => row.map((val, j) => val * b[i][j]));
    }
    
    scalarMultiply(matrix, scalar) {
        return matrix.map(row => row.map(val => val * scalar));
    }
    
    transpose(matrix) {
        return matrix[0].map((_, colIndex) => matrix.map(row => row[colIndex]));
    }
    
    applyActivation(matrix, func) {
        return matrix.map(row => row.map(val => func(val)));
    }
}