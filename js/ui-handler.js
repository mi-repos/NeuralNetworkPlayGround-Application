class UIHandler {
    constructor() {
        this.canvas = document.getElementById('networkCanvas');
        this.ctx = this.canvas.getContext('2d');
        this.progressBar = document.querySelector('.progress');
        this.errorValue = document.getElementById('errorValue');
        this.testResult = document.getElementById('testResult');
        this.learningRateSlider = document.getElementById('learningRate');
        this.learningRateValue = document.getElementById('learningRateValue');
        
        this.setupEventListeners();
    }
    
    setupEventListeners() {
        // Learning rate slider
        this.learningRateSlider.addEventListener('input', () => {
            this.learningRateValue.textContent = this.learningRateSlider.value;
        });
        
        // Test input validation
        document.getElementById('testInput').addEventListener('input', (e) => {
            e.target.value = e.target.value.replace(/[^0-9.,]/g, '');
        });
    }
    
    drawNetwork(nn, inputs, outputs) {
        const ctx = this.ctx;
        const width = this.canvas.width;
        const height = this.canvas.height;
        
        // Clear canvas
        ctx.clearRect(0, 0, width, height);
        
        // Draw network structure
        this.drawLayers(nn, width, height);
        
        // Draw data flow if inputs are provided
        if (inputs && outputs) {
            this.drawDataFlow(nn, inputs, outputs, width, height);
        }
    }
    
    drawLayers(nn, width, height) {
        const ctx = this.ctx;
        const layerSpacing = width / 4;
        const nodeRadius = 20;
        
        // Draw input layer
        this.drawLayer(50, height, nn.inputNodes, 'Input Layer', 0, layerSpacing, nodeRadius);
        
        // Draw hidden layer
        this.drawLayer(50, height, nn.hiddenNodes, 'Hidden Layer', layerSpacing, layerSpacing, nodeRadius);
        
        // Draw output layer
        this.drawLayer(50, height, nn.outputNodes, 'Output Layer', 2 * layerSpacing, layerSpacing, nodeRadius);
        
        // Draw connections
        this.drawConnections(nn, layerSpacing, height, nodeRadius);
    }
    
    drawLayer(y, height, nodeCount, label, x, layerSpacing, nodeRadius) {
        const ctx = this.ctx;
        const nodeSpacing = height / (nodeCount + 1);
        
        // Draw layer label
        ctx.fillStyle = '#333';
        ctx.font = '14px Arial';
        ctx.textAlign = 'center';
        ctx.fillText(label, x + layerSpacing / 2, y - 20);
        
        // Draw nodes
        for (let i = 0; i < nodeCount; i++) {
            const nodeY = y + (i + 1) * nodeSpacing;
            
            ctx.beginPath();
            ctx.arc(x + layerSpacing / 2, nodeY, nodeRadius, 0, Math.PI * 2);
            ctx.fillStyle = '#6e8efb';
            ctx.fill();
            ctx.strokeStyle = '#5a7de4';
            ctx.stroke();
        }
    }
    
    drawConnections(nn, layerSpacing, height, nodeRadius) {
        const ctx = this.ctx;
        
        // Input to hidden connections
        const inputSpacing = height / (nn.inputNodes + 1);
        const hiddenSpacing = height / (nn.hiddenNodes + 1);
        
        for (let i = 0; i < nn.inputNodes; i++) {
            for (let j = 0; j < nn.hiddenNodes; j++) {
                const startX = layerSpacing / 2;
                const startY = 50 + (i + 1) * inputSpacing;
                const endX = layerSpacing + layerSpacing / 2;
                const endY = 50 + (j + 1) * hiddenSpacing;
                
                this.drawConnection(startX, startY, endX, endY, nn.weightsInputHidden[j][i], nodeRadius);
            }
        }
        
        // Hidden to output connections
        const outputSpacing = height / (nn.outputNodes + 1);
        
        for (let i = 0; i < nn.hiddenNodes; i++) {
            for (let j = 0; j < nn.outputNodes; j++) {
                const startX = layerSpacing + layerSpacing / 2;
                const startY = 50 + (i + 1) * hiddenSpacing;
                const endX = 2 * layerSpacing + layerSpacing / 2;
                const endY = 50 + (j + 1) * outputSpacing;
                
                this.drawConnection(startX, startY, endX, endY, nn.weightsHiddenOutput[j][i], nodeRadius);
            }
        }
    }
    
    drawConnection(startX, startY, endX, endY, weight, nodeRadius) {
        const ctx = this.ctx;
        
        // Adjust coordinates to start and end at node edges
        const angle = Math.atan2(endY - startY, endX - startX);
        const adjustedStartX = startX + nodeRadius * Math.cos(angle);
        const adjustedStartY = startY + nodeRadius * Math.sin(angle);
        const adjustedEndX = endX - nodeRadius * Math.cos(angle);
        const adjustedEndY = endY - nodeRadius * Math.sin(angle);
        
        // Set line style based on weight
        ctx.strokeStyle = weight > 0 ? 'rgba(0, 200, 0, 0.7)' : 'rgba(200, 0, 0, 0.7)';
        ctx.lineWidth = Math.min(5, Math.abs(weight) * 2 + 1);
        
        // Draw line
        ctx.beginPath();
        ctx.moveTo(adjustedStartX, adjustedStartY);
        ctx.lineTo(adjustedEndX, adjustedEndY);
        ctx.stroke();
    }
    
    drawDataFlow(nn, inputs, outputs, width, height) {
        // This would visualize the data flowing through the network
        // Implementation would depend on specific visualization requirements
    }
    
    updateProgress(epoch, totalEpochs, error) {
        const progress = (epoch / totalEpochs) * 100;
        this.progressBar.style.width = `${progress}%`;
        this.errorValue.textContent = `Error: ${error.toFixed(6)}`;
    }
    
    showTestResult(inputs, outputs) {
        this.testResult.innerHTML = `
            <p><strong>Input:</strong> [${inputs.join(', ')}]</p>
            <p><strong>Output:</strong> [${outputs.map(o => o.toFixed(4)).join(', ')}]</p>
        `;
    }
    
    resetUI() {
        this.progressBar.style.width = '0%';
        this.errorValue.textContent = 'Error: -';
        this.testResult.innerHTML = '';
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        this.drawNetwork(window.nn); // Redraw empty network
    }
}