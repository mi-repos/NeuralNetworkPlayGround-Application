// Main application code
document.addEventListener('DOMContentLoaded', () => {
    // Initialize UI handler
    const uiHandler = new UIHandler();
    
    // Initialize neural network
    const nn = new NeuralNetwork(2, 4, 1);
    window.nn = nn; // Make available globally for debugging
    
    // Draw initial network
    uiHandler.drawNetwork(nn);
    
    // Training data (XOR problem)
    const trainingData = [
        { inputs: [0, 0], targets: [0] },
        { inputs: [0, 1], targets: [1] },
        { inputs: [1, 0], targets: [1] },
        { inputs: [1, 1], targets: [0] }
    ];
    
    // Event listeners
    document.getElementById('trainBtn').addEventListener('click', () => {
        const learningRate = parseFloat(document.getElementById('learningRate').value);
        const epochs = parseInt(document.getElementById('epochs').value);
        
        nn.learningRate = learningRate;
        
        // Disable buttons during training
        document.getElementById('trainBtn').disabled = true;
        document.getElementById('resetBtn').disabled = true;
        document.getElementById('testBtn').disabled = true;
        
        // Train the network
        trainNetwork(nn, trainingData, epochs, uiHandler);
    });
    
    document.getElementById('resetBtn').addEventListener('click', () => {
        // Reinitialize the network
        window.nn = new NeuralNetwork(2, 4, 1);
        
        // Reset UI
        uiHandler.resetUI();
    });
    
    document.getElementById('testBtn').addEventListener('click', () => {
        const testInput = document.getElementById('testInput').value;
        
        if (testInput) {
            const inputs = testInput.split(',').map(val => parseFloat(val.trim()));
            
            if (inputs.length === 2 && inputs.every(val => !isNaN(val))) {
                const outputs = nn.predict(inputs);
                uiHandler.showTestResult(inputs, outputs);
                
                // Visualize the data flow
                uiHandler.drawNetwork(nn, inputs, outputs);
            } else {
                alert('Please enter two valid numbers separated by a comma.');
            }
        } else {
            alert('Please enter input values to test.');
        }
    });
});

function trainNetwork(nn, trainingData, epochs, uiHandler) {
    let currentEpoch = 0;
    
    function trainEpoch() {
        if (currentEpoch >= epochs) {
            // Training completed
            document.getElementById('trainBtn').disabled = false;
            document.getElementById('resetBtn').disabled = false;
            document.getElementById('testBtn').disabled = false;
            return;
        }
        
        // Shuffle training data for better learning
        shuffleArray(trainingData);
        
        let totalError = 0;
        
        // Train on all examples
        for (const data of trainingData) {
            const error = nn.train(data.inputs, data.targets);
            totalError += error;
        }
        
        const avgError = totalError / trainingData.length;
        
        // Update UI
        uiHandler.updateProgress(currentEpoch + 1, epochs, avgError);
        
        currentEpoch++;
        
        // Continue training (using setTimeout to allow UI updates)
        setTimeout(trainEpoch, 0);
    }
    
    // Start training
    trainEpoch();
}

function shuffleArray(array) {
    for (let i = array.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [array[i], array[j]] = [array[j], array[i]];
    }
    return array;
}