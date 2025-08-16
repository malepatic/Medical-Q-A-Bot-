# Medical Q&A Bot 🏥

An AI-powered medical question-answering chatbot built with GPT-2, fine-tuned on the MedQuad medical Q&A dataset. Features a modern web interface for easy interaction.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)
![Flask](https://img.shields.io/badge/flask-%23000.svg?style=flat&logo=flask&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## ⚠️ Important Disclaimer

**This is an AI assistant for informational purposes only. It is NOT a substitute for professional medical advice, diagnosis, or treatment. Always consult qualified healthcare professionals for medical concerns.**

## 🌟 Features

- **Fine-tuned GPT-2 Model**: Trained on medical Q&A data for healthcare-specific responses
- **Data Cleaning Pipeline**: Advanced text preprocessing for improved model quality
- **Modern Web Interface**: User-friendly chat interface with responsive design
- **Quick Topic Buttons**: Common health topics for easy access
- **Real-time Chat**: Instant responses with typing indicators
- **Mobile Responsive**: Works seamlessly on all devices
- **Safety Warnings**: Clear disclaimers about AI-generated content

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, for faster training)
- 4GB+ RAM minimum (8GB+ recommended)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/malepatic/Medical-Q-A-Bot-.git
cd Medical-Q-A-Bot-
```

2. Install required packages:
```bash
pip install torch transformers datasets numpy rouge-score nltk scikit-learn flask flask-cors
```

3. Run the application:
```bash
python app.py
```

4. Open your browser and navigate to:
```
http://localhost:5000
```

## 💻 Usage

### Web Interface

1. **Start a conversation**: Type your medical question in the input field
2. **Quick topics**: Click on predefined topic buttons for common queries
3. **Get responses**: Receive AI-generated medical information instantly

### Example Questions

- "What are the symptoms of diabetes?"
- "How can I improve my sleep quality?"
- "What foods help boost immunity?"
- "How to manage stress and anxiety?"

### Python API

```python
from app import MedicalQAChatbot

# Initialize chatbot
chatbot = MedicalQAChatbot(train_new_model=False)

# Generate answer
question = "What are the symptoms of flu?"
answer = chatbot.generate_answer(question)
print(answer)
```

## 🛠️ Technical Details

### Model Architecture

- **Base Model**: GPT-2 (124M parameters)
- **Fine-tuning Dataset**: MedQuad Medical Q&A Dataset
- **Training**: 5 epochs with learning rate 5e-5
- **Tokenizer**: GPT2TokenizerFast with custom medical term handling

### Data Cleaning Features

- HTML tag removal
- URL and email filtering
- Medical abbreviation standardization
- Encoding issue fixes
- Duplicate removal
- Q&A pair validation

### Project Structure

```
Medical-Q-A-Bot-/
├── app.py                 # Main application file
├── templates/
│   └── index.html        # Web interface template    
├── gpt2-medquad-finetuned/  # Trained model (generated)
│   ├── config.json
│   ├── pytorch_model.bin
│   └── tokenizer files
└── README.md
```

## 🎯 Training Your Own Model

To train a new model with your own data:

```python
chatbot = MedicalQAChatbot(train_new_model=True)
```

Training metrics will be saved in `gpt2-medquad-finetuned/metrics.json`

### Training Configuration

- **Batch Size**: 4 (with gradient accumulation)
- **Epochs**: 5
- **Max Length**: 512 tokens
- **Warmup Steps**: 500
- **Weight Decay**: 0.01
- **FP16**: Enabled on CUDA

## 📊 Performance Metrics

The model evaluation includes:
- **Perplexity**: Measure of prediction quality
- **Loss**: Training and validation loss tracking
- **Generation Quality**: ROUGE and BLEU scores
- **Response Time**: ~1-2 seconds per query

## 🔧 Configuration

### Environment Variables

```bash
# Disable transformer warnings
export TRANSFORMERS_VERBOSITY=error

# Set device (cuda/cpu)
export TORCH_DEVICE=cuda
```

### Server Configuration

```python
# In app.py, modify server settings:
app.run(
    host='0.0.0.0',  # Change to '127.0.0.1' for local only
    port=5000,        # Change port if needed
    debug=False,      # Set True for development
    threaded=True     # Enable threading
)
```

## 🐛 Troubleshooting

### Common Issues

1. **CUDA out of memory**:
   - Reduce batch size in training arguments
   - Use gradient checkpointing
   - Switch to CPU if necessary

2. **Model not loading**:
   - Ensure model files are in correct directory
   - Check file permissions
   - Verify PyTorch version compatibility

3. **Slow responses**:
   - Use GPU acceleration if available
   - Reduce max_length parameter
   - Enable model caching

## 📈 Future Improvements

- [ ] Support for multiple medical specialties
- [ ] Integration with medical databases
- [ ] Multi-language support
- [ ] Voice input/output capabilities
- [ ] Symptom checker feature
- [ ] Drug interaction warnings
- [ ] Appointment scheduling integration
- [ ] Medical image analysis

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- MedQuad Dataset by keivalya
- Hugging Face Transformers library
- OpenAI for GPT-2 model
- Flask framework contributors

## 📞 Contact

Project Link: [https://github.com/malepatic/Medical-Q-A-Bot-](https://github.com/malepatic/Medical-Q-A-Bot-)

## ⚖️ Legal Notice

This software is provided "as is" without warranty of any kind. The developers are not liable for any damages or medical consequences arising from the use of this chatbot. This tool is for educational and informational purposes only and should never replace professional medical consultation.
