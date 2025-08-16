"""
GPT-2 Medical Q&A Chatbot with Custom Web Interface
Fine-tuned on MedQuad Medical Q&A Dataset with Data Cleaning

Required packages:
pip install torch transformers datasets numpy rouge-score nltk scikit-learn flask flask-cors
"""

import warnings
warnings.filterwarnings('ignore')

import os
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast, Trainer, TrainingArguments
from datasets import load_dataset, DatasetDict
import numpy as np
import json
from pathlib import Path
import time
from datetime import datetime
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import nltk
import re
import string
from flask import Flask, render_template, request, jsonify, url_for
from flask_cors import CORS

try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

class DataCleaner:
    """Class to handle all data cleaning operations"""
    
    @staticmethod
    def clean_text(text):
        """
        Clean and normalize text data
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Convert to string if not already
        text = str(text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Fix common encoding issues
        text = text.replace('â€™', "'").replace('â€œ', '"').replace('â€', '"')
        text = text.replace('â€"', '-').replace('â€"', '-').replace('â€¦', '...')
        text = text.replace('\u2019', "'").replace('\u2018', "'")
        text = text.replace('\u201c', '"').replace('\u201d', '"')
        
        # Remove special characters but keep medical-relevant punctuation
        text = re.sub(r'[^\w\s\-.,;:!?\'\"()/]', ' ', text)
        
        # Fix multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Fix multiple punctuation
        text = re.sub(r'([.!?])\1+', r'\1', text)
        
        # Ensure proper sentence ending
        if text and text[-1] not in '.!?':
            text += '.'
        
        return text
    
    @staticmethod
    def clean_medical_terms(text):
        """
        Standardize common medical terms and abbreviations
        """
        if not text:
            return ""
        
        # Common medical abbreviation corrections
        replacements = {
            r'\bbp\b': 'blood pressure',
            r'\bhr\b': 'heart rate',
            r'\btemp\b': 'temperature',
            r'\bmeds\b': 'medications',
            r'\bdx\b': 'diagnosis',
            r'\btx\b': 'treatment',
            r'\bhx\b': 'history',
            r'\bpt\b': 'patient',
            r'\bw/\b': 'with',
            r'\bw/o\b': 'without',
            r'\b&\b': 'and',
        }
        
        for pattern, replacement in replacements.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    @staticmethod
    def validate_qa_pair(question, answer):
        """
        Validate that Q&A pair meets quality standards
        
        Returns:
            Boolean indicating if pair is valid
        """
        # Check if both exist
        if not question or not answer:
            return False
        
        # Check minimum length
        if len(question) < 10 or len(answer) < 20:
            return False
        
        # Check if question is actually a question (contains question words or ends with ?)
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'which', 'can', 'is', 'are', 'do', 'does']
        has_question_word = any(word in question.lower() for word in question_words)
        has_question_mark = '?' in question
        
        if not (has_question_word or has_question_mark):
            return False
        
        # Check for garbage text patterns
        garbage_patterns = [
            r'^test\s*$',
            r'^asdf',
            r'^lorem ipsum',
            r'^\d+$',
            r'^[^a-zA-Z]+$'
        ]
        
        for pattern in garbage_patterns:
            if re.match(pattern, question.lower()) or re.match(pattern, answer.lower()):
                return False
        
        return True
    
    @staticmethod
    def remove_duplicates(dataset):
        """
        Remove duplicate Q&A pairs from dataset
        """
        seen = set()
        unique_data = []
        
        for item in dataset:
            # Create a unique key from question and answer
            key = (item['Question'].lower().strip(), item['Answer'][:100].lower().strip())
            
            if key not in seen:
                seen.add(key)
                unique_data.append(item)
        
        return unique_data

class MedicalQAChatbot:
    def __init__(self, model_path="./gpt2-medquad-finetuned", train_new_model=False):
        """
        Initialize the Medical Q&A Chatbot with data cleaning
        
        Args:
            model_path: Path to save/load the fine-tuned model
            train_new_model: If True, train a new model. If False, load existing model
        """
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.data_cleaner = DataCleaner()
        print(f"Using device: {self.device}")

        # Initialize tokenizer
        self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Store metrics
        self.training_metrics = {}
        self.evaluation_metrics = {}

        if train_new_model:
            print("Training new model with cleaned data...")
            self.train_model()
        else:
            print("Loading existing model...")
            self.load_model()
            self.load_metrics()

    def load_model(self):
        """Load the fine-tuned model"""
        try:
            if os.path.exists(self.model_path) and os.path.exists(os.path.join(self.model_path, "config.json")):
                self.model = GPT2LMHeadModel.from_pretrained(self.model_path).to(self.device)
                self.tokenizer = GPT2TokenizerFast.from_pretrained(self.model_path)
                print(f"Model loaded successfully from {self.model_path}")
            else:
                print("No existing model found. Using base GPT-2...")
                self.model = GPT2LMHeadModel.from_pretrained('gpt2').to(self.device)
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Using base GPT-2...")
            self.model = GPT2LMHeadModel.from_pretrained('gpt2').to(self.device)
    
    def load_metrics(self):
        """Load saved metrics if they exist"""
        metrics_path = os.path.join(self.model_path, "metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
                self.training_metrics = metrics.get('training', {})
                self.evaluation_metrics = metrics.get('evaluation', {})
                print("Metrics loaded successfully")
    
    def save_metrics(self):
        """Save metrics to file"""
        metrics_path = os.path.join(self.model_path, "metrics.json")
        metrics = {
            'training': self.training_metrics,
            'evaluation': self.evaluation_metrics,
            'timestamp': datetime.now().isoformat()
        }
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print("Metrics saved successfully")

    def prepare_dataset(self):
        """Load and prepare the MedQuad dataset with cleaning"""
        print("Loading and cleaning dataset...")

        # Try to load dataset
        max_retries = 3
        for attempt in range(max_retries):
            try:
                dataset = load_dataset(
                    "keivalya/MedQuad-MedicalQnADataset",
                    download_mode="force_redownload" if attempt > 0 else None,
                    verification_mode="no_checks"
                )
                break
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    print("Using fallback dataset creation...")
                    dataset = self.create_sample_dataset()

        # Clean and validate dataset
        def clean_and_format_example(example):
            # Clean question and answer
            question = self.data_cleaner.clean_text(example['Question'])
            question = self.data_cleaner.clean_medical_terms(question)
            
            answer = self.data_cleaner.clean_text(example['Answer'])
            answer = self.data_cleaner.clean_medical_terms(answer)
            
            # Validate the pair
            if not self.data_cleaner.validate_qa_pair(question, answer):
                # Return None for invalid pairs (will be filtered out)
                return None
            
            # Format for training
            formatted_text = f"Question: {question}\nAnswer: {answer} <|endoftext|>"
            
            return {
                'text': formatted_text,
                'Question': question,
                'Answer': answer
            }

        # Apply cleaning and filter out None values
        cleaned_data = []
        for example in dataset["train"]:
            cleaned_example = clean_and_format_example(example)
            if cleaned_example:
                cleaned_data.append(cleaned_example)
        
        # Remove duplicates
        cleaned_data = self.data_cleaner.remove_duplicates(cleaned_data)
        
        print(f"Dataset cleaned: {len(dataset['train'])} -> {len(cleaned_data)} examples")
        
        # Convert back to dataset format
        from datasets import Dataset
        cleaned_dataset = Dataset.from_list(cleaned_data)
        
        # Split dataset
        train_testvalid = cleaned_dataset.train_test_split(test_size=0.1, seed=42)
        test_valid = train_testvalid['test'].train_test_split(test_size=0.5, seed=42)

        split_datasets = DatasetDict({
            'train': train_testvalid['train'],
            'test': test_valid['test'],
            'validation': test_valid['train']
        })

        return split_datasets

    def create_sample_dataset(self):
        """Create a sample medical Q&A dataset for demonstration"""
        from datasets import Dataset

        sample_data = {
            'qtype': ['symptoms', 'treatment', 'prevention', 'causes', 'diagnosis'] * 20,
            'Question': [
                "What are the symptoms of diabetes?",
                "How is high blood pressure treated?",
                "How can I prevent heart disease?",
                "What causes migraines?",
                "How is pneumonia diagnosed?",
                "What are the symptoms of COVID-19?",
                "What is the treatment for anxiety?",
                "How to prevent common cold?",
                "What causes insomnia?",
                "How is depression diagnosed?",
                "What are the symptoms of flu?",
                "How is arthritis treated?",
                "How can I prevent diabetes?",
                "What causes allergies?",
                "How is asthma diagnosed?",
                "What are the symptoms of anemia?",
                "What is the treatment for bronchitis?",
                "How to prevent UTI?",
                "What causes hypertension?",
                "How is COPD diagnosed?",
            ] * 5,
            'Answer': [
                "Common symptoms of diabetes include increased thirst, frequent urination, extreme hunger, unexplained weight loss, fatigue, blurred vision, slow-healing sores, and frequent infections.",
                "High blood pressure is typically treated with lifestyle changes (diet, exercise, weight loss) and medications such as ACE inhibitors, beta-blockers, diuretics, or calcium channel blockers.",
                "Heart disease can be prevented by maintaining a healthy diet, regular exercise, not smoking, limiting alcohol, managing stress, maintaining healthy weight, and controlling blood pressure and cholesterol.",
                "Migraines can be caused by hormonal changes, certain foods and drinks, stress, sensory stimuli, changes in sleep patterns, physical factors, weather changes, medications, and genetic factors.",
                "Pneumonia is diagnosed through physical examination, chest X-ray, blood tests, sputum test, pulse oximetry, and sometimes CT scan or pleural fluid culture.",
                "COVID-19 symptoms include fever, cough, shortness of breath, fatigue, body aches, loss of taste or smell, sore throat, congestion, nausea, and diarrhea.",
                "Anxiety treatment includes psychotherapy (especially CBT), medications (SSRIs, SNRIs, benzodiazepines), lifestyle changes, relaxation techniques, and stress management.",
                "Common cold prevention includes frequent handwashing, avoiding touching face, avoiding close contact with sick people, disinfecting surfaces, and maintaining good overall health.",
                "Insomnia can be caused by stress, anxiety, depression, medical conditions, medications, caffeine, irregular sleep schedule, poor sleep habits, and eating too much late in the evening.",
                "Depression is diagnosed through psychological evaluation, physical exam, lab tests to rule out other conditions, and using DSM-5 criteria including persistent sad mood and loss of interest.",
                "Flu symptoms include fever, chills, cough, sore throat, runny or stuffy nose, muscle aches, headaches, fatigue, and sometimes vomiting and diarrhea.",
                "Arthritis treatment includes medications (NSAIDs, corticosteroids), physical therapy, occupational therapy, weight loss, exercise, hot/cold therapy, and sometimes surgery.",
                "Diabetes prevention includes maintaining healthy weight, regular physical activity, healthy diet with whole grains and limited sugar, avoiding tobacco, and regular health screenings.",
                "Allergies are caused by immune system overreaction to substances like pollen, dust mites, pet dander, mold, foods, insect stings, medications, and latex.",
                "Asthma is diagnosed through medical history, physical exam, lung function tests (spirometry), peak flow measurement, methacholine challenge, imaging tests, and allergy testing.",
                "Anemia symptoms include fatigue, weakness, pale skin, irregular heartbeat, shortness of breath, dizziness, chest pain, cold hands and feet, and headaches.",
                "Bronchitis treatment includes rest, fluids, humidifier use, cough suppressants, pain relievers, bronchodilators for wheezing, and antibiotics if bacterial infection.",
                "UTI prevention includes drinking plenty of water, urinating frequently, wiping front to back, emptying bladder after intercourse, avoiding irritating feminine products, and considering cranberry products.",
                "Hypertension is caused by factors including genetics, age, obesity, high salt intake, lack of physical activity, tobacco use, stress, chronic conditions, and certain medications.",
                "COPD is diagnosed through medical history, physical exam, spirometry test, chest X-ray, CT scan, arterial blood gas analysis, and laboratory tests.",
            ] * 5
        }

        dataset = DatasetDict({
            'train': Dataset.from_dict(sample_data)
        })

        return dataset

    def tokenize_dataset(self, datasets):
        """Tokenize the dataset"""
        def tokenize_function(examples):
            inputs = self.tokenizer(examples['text'], max_length=512, truncation=True, padding="max_length")
            labels = np.array(inputs['input_ids'], dtype=np.int64)
            labels[labels == self.tokenizer.pad_token_id] = -100
            inputs['labels'] = labels.tolist()
            return inputs

        tokenized_datasets = {}
        for split in ['train', 'validation', 'test']:
            columns_to_remove = [col for col in datasets[split].column_names 
                               if col not in ['input_ids', 'attention_mask', 'labels']]

            tokenized_datasets[split] = datasets[split].map(
                tokenize_function,
                batched=True,
                remove_columns=columns_to_remove
            )

        return tokenized_datasets

    def train_model(self):
        """Train the GPT-2 model on medical Q&A data"""
        # Prepare dataset with cleaning
        datasets = self.prepare_dataset()
        tokenized_datasets = self.tokenize_dataset(datasets)

        # Initialize model
        self.model = GPT2LMHeadModel.from_pretrained('gpt2').to(self.device)
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

        # Training arguments (compatible with different transformers versions)
        try:
            # Try newer version format with improved settings
            training_args = TrainingArguments(
                output_dir=self.model_path,
                eval_strategy="epoch",  # Updated parameter name
                learning_rate=5e-5,  # Increased from 2e-5
                weight_decay=0.01,
                num_train_epochs=5,  # Increased from 3
                per_device_train_batch_size=4,  # Increased if GPU memory allows
                gradient_accumulation_steps=2,  # Reduced since batch size increased
                fp16=torch.cuda.is_available(),
                save_strategy="epoch",
                logging_dir='./logs',
                logging_steps=10,
                load_best_model_at_end=True,
                report_to="none",
                push_to_hub=False,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                warmup_steps=500,  # Added warmup
                gradient_checkpointing=True,  # Memory optimization
            )
        except TypeError:
            # Fallback to older version format
            training_args = TrainingArguments(
                output_dir=self.model_path,
                evaluation_strategy="epoch",  # Older parameter name
                learning_rate=2e-5,
                weight_decay=0.01,
                num_train_epochs=5,  # Changed to 5 epochs
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                fp16=torch.cuda.is_available(),
                save_strategy="epoch",
                logging_dir='./logs',
                logging_steps=10,
                load_best_model_at_end=True,
                report_to="none",
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )

        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_datasets['train'],
            eval_dataset=tokenized_datasets['validation'],
        )

        # Train
        print("\n" + "="*50)
        print("Starting Model Training")
        print("="*50)
        start_time = time.time()
        
        train_result = trainer.train()
        
        training_time = time.time() - start_time
        
        # Store training metrics
        self.training_metrics = {
            'training_loss': train_result.training_loss,
            'training_time_seconds': training_time,
            'training_samples_per_second': train_result.metrics['train_samples_per_second'],
            'total_training_steps': train_result.metrics['train_steps_per_second'] * training_time,
            'epochs_completed': training_args.num_train_epochs,
        }
        
        # Evaluate on all sets
        print("\n" + "="*50)
        print("Evaluating Model Performance")
        print("="*50)
        
        eval_results = {}
        for dataset_name, dataset in [('train', tokenized_datasets['train']), 
                                      ('validation', tokenized_datasets['validation']), 
                                      ('test', tokenized_datasets['test'])]:
            print(f"\nEvaluating on {dataset_name} set...")
            metrics = trainer.evaluate(eval_dataset=dataset)
            eval_results[dataset_name] = {
                'loss': metrics['eval_loss'],
                'perplexity': np.exp(metrics['eval_loss']),
                'runtime': metrics['eval_runtime'],
                'samples_per_second': metrics['eval_samples_per_second'],
            }
        
        self.evaluation_metrics = eval_results
        
        # Calculate generation metrics on test set
        print("\nCalculating generation metrics on test set...")
        test_dataset = datasets['test']
        generation_metrics = self.evaluate_generation_metrics(test_dataset, num_samples=50)
        self.evaluation_metrics['generation'] = generation_metrics
        
        # Print detailed metrics
        self.print_metrics()
        
        # Save model and metrics
        self.model.save_pretrained(self.model_path)
        self.tokenizer.save_pretrained(self.model_path)
        self.save_metrics()
        
        print(f"\nModel and metrics saved to {self.model_path}")

    def generate_answer(self, question, max_length=300, temperature=0.3, top_p=0.95):
        """Generate an answer for a medical question"""
        
        # Clean the input question
        question = self.data_cleaner.clean_text(question)
        question = self.data_cleaner.clean_medical_terms(question)
        
        # Prepare input
        prompt = f"Question: {question}\nAnswer:"
        
        encoded_input = self.tokenizer(
            prompt, 
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512,
            return_attention_mask=True
        ).to(self.device)

        # Generate
        self.model.eval()
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=encoded_input['input_ids'],
                attention_mask=encoded_input['attention_mask'],
                max_new_tokens=max_length,
                min_length=30,
                pad_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1,
                temperature=temperature,
                top_p=top_p,
                top_k=50,
                repetition_penalty=1.1,
                do_sample=True,
                eos_token_id=self.tokenizer.eos_token_id,
                no_repeat_ngram_size=3,
            )

        # Decode output
        generated_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Extract answer
        if 'Answer:' in generated_text:
            answer = generated_text.split("Answer:")[1].strip()
        else:
            answer = generated_text.replace(question, "").strip()
        
        # Clean the output
        answer = self.data_cleaner.clean_text(answer)
        
        # Remove incomplete sentences
        sentences = answer.split('.')
        if sentences and len(sentences[-1].strip()) < 20:
            answer = '.'.join(sentences[:-1]) + '.'

        return answer

# Flask Web Application
app = Flask(__name__, static_folder='static', static_url_path='/static')
CORS(app)

# Global chatbot instance
chatbot = None

@app.route('/')
def index():
    """Serve the main chat interface"""
    return render_template('index.html')

@app.route('/favicon.ico')
def favicon():
    """Handle favicon requests to avoid 404 errors"""
    return '', 204

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat requests"""
    global chatbot
    
    try:
        data = request.json
        message = data.get('message', '')
        
        if not message:
            return jsonify({'error': 'No message provided'}), 400
        
        # Generate response
        response = chatbot.generate_answer(message)
        return jsonify({'response': response})
    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        return jsonify({'error': 'Sorry, I encountered an error. Please try again.'}), 500

@app.errorhandler(400)
def bad_request(e):
    """Handle bad requests including SSL handshake attempts"""
    return jsonify({'error': 'Bad request'}), 400

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({'error': 'Not found'}), 404

def create_templates():
    """Create HTML templates for the web interface"""
    
    # Create directories
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    
    # Create CSS file
    css_content = '''* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    min-height: 100vh;
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 20px;
}

.chat-container {
    background: white;
    border-radius: 24px;
    width: 100%;
    max-width: 900px;
    height: 80vh;
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
    display: flex;
    flex-direction: column;
    overflow: hidden;
}

.chat-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 24px;
    display: flex;
    align-items: center;
    gap: 16px;
}

.header-icon {
    width: 56px;
    height: 56px;
    background: white;
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 28px;
}

.header-text {
    color: white;
}

.header-text h1 {
    font-size: 24px;
    font-weight: 600;
    margin-bottom: 4px;
}

.header-text p {
    font-size: 14px;
    opacity: 0.9;
}

.status-indicator {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
}

.status-dot {
    width: 8px;
    height: 8px;
    background: #10b981;
    border-radius: 50%;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

.warning-banner {
    background: #fef3c7;
    border-left: 4px solid #f59e0b;
    padding: 12px 20px;
    display: flex;
    align-items: start;
    gap: 12px;
}

.warning-icon {
    color: #f59e0b;
    font-size: 20px;
    margin-top: 2px;
}

.warning-text {
    flex: 1;
    color: #92400e;
    font-size: 14px;
    line-height: 1.5;
}

.chat-messages {
    flex: 1;
    overflow-y: auto;
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 16px;
}

.welcome-message {
    text-align: center;
    padding: 40px 20px;
}

.welcome-icon {
    width: 80px;
    height: 80px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 24px;
    font-size: 40px;
}

.welcome-title {
    font-size: 28px;
    font-weight: 600;
    color: #1f2937;
    margin-bottom: 12px;
}

.welcome-subtitle {
    font-size: 16px;
    color: #6b7280;
    line-height: 1.5;
    max-width: 500px;
    margin: 0 auto 32px;
}

.quick-topics {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    justify-content: center;
}

.topic-button {
    padding: 10px 20px;
    background: #f3f4f6;
    border: 2px solid #e5e7eb;
    border-radius: 20px;
    font-size: 14px;
    color: #4b5563;
    cursor: pointer;
    transition: all 0.3s;
}

.topic-button:hover {
    background: #667eea;
    color: white;
    border-color: #667eea;
    transform: translateY(-2px);
}

.message {
    display: flex;
    gap: 12px;
    animation: fadeIn 0.3s;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.message-avatar {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    flex-shrink: 0;
}

.user-message .message-avatar {
    background: #f3f4f6;
}

.bot-message .message-avatar {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
}

.message-content {
    flex: 1;
    padding: 12px 16px;
    border-radius: 12px;
    font-size: 15px;
    line-height: 1.5;
}

.user-message .message-content {
    background: #f3f4f6;
    color: #1f2937;
    margin-left: auto;
    max-width: 70%;
}

.bot-message .message-content {
    background: #fff;
    border: 1px solid #e5e7eb;
    color: #1f2937;
    max-width: 80%;
}

.typing-indicator {
    display: flex;
    gap: 4px;
    padding: 16px;
}

.typing-dot {
    width: 8px;
    height: 8px;
    background: #9ca3af;
    border-radius: 50%;
    animation: typing 1.4s infinite;
}

.typing-dot:nth-child(2) { animation-delay: 0.2s; }
.typing-dot:nth-child(3) { animation-delay: 0.4s; }

@keyframes typing {
    0%, 60%, 100% { transform: translateY(0); }
    30% { transform: translateY(-10px); }
}

.chat-input-container {
    padding: 20px;
    border-top: 1px solid #e5e7eb;
    background: #fafafa;
}

.chat-input-wrapper {
    display: flex;
    gap: 12px;
    align-items: center;
}

.chat-input {
    flex: 1;
    padding: 14px 20px;
    border: 2px solid #e5e7eb;
    border-radius: 24px;
    font-size: 15px;
    outline: none;
    transition: border-color 0.3s;
    background: white;
}

.chat-input:focus {
    border-color: #667eea;
}

.chat-input::placeholder {
    color: #9ca3af;
}

.send-button {
    width: 48px;
    height: 48px;
    border-radius: 50%;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border: none;
    color: white;
    font-size: 20px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: transform 0.3s;
}

.send-button:hover {
    transform: scale(1.1);
}

.send-button:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}

.disclaimer {
    text-align: center;
    padding: 8px;
    font-size: 12px;
    color: #6b7280;
}

.user-message {
    flex-direction: row-reverse;
}

.user-message .message-content {
    margin-left: auto;
    margin-right: 0;
}'''
    
    # Save CSS file
    with open('static/css/style.css', 'w', encoding='utf-8') as f:
        f.write(css_content)
    
    # Create JavaScript file
    js_content = '''let isTyping = false;

function handleKeyPress(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
}

function sendQuickMessage(message) {
    document.getElementById('messageInput').value = message;
    sendMessage();
}

function sendMessage() {
    const input = document.getElementById('messageInput');
    const message = input.value.trim();
    
    if (!message || isTyping) return;
    
    // Hide welcome message
    const welcomeMessage = document.getElementById('welcomeMessage');
    if (welcomeMessage) {
        welcomeMessage.style.display = 'none';
    }
    
    // Add user message
    addMessage(message, 'user');
    
    // Clear input
    input.value = '';
    
    // Show typing indicator
    showTypingIndicator();
    
    // Send to backend
    fetch('/chat', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({ message: message }),
    })
    .then(response => response.json())
    .then(data => {
        hideTypingIndicator();
        if (data.response) {
            addMessage(data.response, 'bot');
        } else if (data.error) {
            addMessage('I apologize, but I encountered an error. Please try again.', 'bot');
        }
    })
    .catch(error => {
        hideTypingIndicator();
        addMessage('I apologize, but I\\'m having trouble connecting. Please try again.', 'bot');
    });
}

function addMessage(text, sender) {
    const messagesContainer = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${sender}-message`;
    
    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.textContent = sender === 'user' ? '👤' : '🤖';
    
    const content = document.createElement('div');
    content.className = 'message-content';
    content.textContent = text;
    
    if (sender === 'user') {
        messageDiv.appendChild(content);
        messageDiv.appendChild(avatar);
    } else {
        messageDiv.appendChild(avatar);
        messageDiv.appendChild(content);
    }
    
    messagesContainer.appendChild(messageDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function showTypingIndicator() {
    isTyping = true;
    const messagesContainer = document.getElementById('chatMessages');
    const typingDiv = document.createElement('div');
    typingDiv.className = 'typing-indicator';
    typingDiv.id = 'typingIndicator';
    
    for (let i = 0; i < 3; i++) {
        const dot = document.createElement('div');
        dot.className = 'typing-dot';
        typingDiv.appendChild(dot);
    }
    
    messagesContainer.appendChild(typingDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function hideTypingIndicator() {
    isTyping = false;
    const indicator = document.getElementById('typingIndicator');
    if (indicator) {
        indicator.remove();
    }
}'''
    
    # Save JavaScript file
    with open('static/js/script.js', 'w', encoding='utf-8') as f:
        f.write(js_content)
    
    # Create HTML template
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Medical AI Assistant</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
</head>
<body>
    <div class="chat-container">
        <div class="chat-header">
            <div class="header-icon">🏥</div>
            <div class="header-text">
                <h1>Medical AI Assistant</h1>
                <div class="status-indicator">
                    <span class="status-dot"></span>
                    <span>Powered by AI • Available 24/7</span>
                </div>
            </div>
        </div>
        
        <div class="warning-banner">
            <span class="warning-icon">⚠️</span>
            <div class="warning-text">
                <strong>AI-Generated Content:</strong> This assistant provides informational responses only. 
                Always consult qualified healthcare professionals for medical advice, diagnosis, or treatment.
            </div>
        </div>
        
        <div class="chat-messages" id="chatMessages">
            <div class="welcome-message" id="welcomeMessage">
                <div class="welcome-icon">🩺</div>
                <h2 class="welcome-title">Welcome to Your Health Assistant</h2>
                <p class="welcome-subtitle">
                    I'm here to help answer your health-related questions and provide general medical information.
                </p>
                <div class="quick-topics">
                    <button class="topic-button" onclick="sendQuickMessage('What are common cold symptoms?')">Common Cold</button>
                    <button class="topic-button" onclick="sendQuickMessage('How can I improve my sleep?')">Sleep Health</button>
                    <button class="topic-button" onclick="sendQuickMessage('What foods boost immunity?')">Nutrition</button>
                    <button class="topic-button" onclick="sendQuickMessage('How to manage stress?')">Mental Health</button>
                </div>
            </div>
        </div>
        
        <div class="chat-input-container">
            <div class="chat-input-wrapper">
                <input 
                    type="text" 
                    class="chat-input" 
                    id="messageInput" 
                    placeholder="Ask your health question..."
                    onkeypress="handleKeyPress(event)"
                >
                <button class="send-button" id="sendButton" onclick="sendMessage()">
                    ➤
                </button>
            </div>
            <div class="disclaimer">
                This is an AI assistant. Not a substitute for professional medical advice.
            </div>
        </div>
    </div>
    
    <script src="{{ url_for('static', filename='js/script.js') }}"></script>
</body>
</html>'''
    
    # Save HTML template
    with open('templates/index.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print("Templates and static files created successfully!")
    """Create HTML templates for the web interface"""
    
    # Create templates directory
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    # Create CSS file
    css_content = '''
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        
        .chat-container {
            background: white;
            border-radius: 24px;
            width: 100%;
            max-width: 900px;
            height: 80vh;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }
        
        .chat-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 24px;
            display: flex;
            align-items: center;
            gap: 16px;
        }
        
        .header-icon {
            width: 56px;
            height: 56px;
            background: white;
            border-radius: 16px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 28px;
        }
        
        .header-text {
            color: white;
        }
        
        .header-text h1 {
            font-size: 24px;
            font-weight: 600;
            margin-bottom: 4px;
        }
        
        .header-text p {
            font-size: 14px;
            opacity: 0.9;
        }
        
        .status-indicator {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 13px;
        }
        
        .status-dot {
            width: 8px;
            height: 8px;
            background: #10b981;
            border-radius: 50%;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        
        .warning-banner {
            background: #fef3c7;
            border-left: 4px solid #f59e0b;
            padding: 12px 20px;
            display: flex;
            align-items: start;
            gap: 12px;
        }
        
        .warning-icon {
            color: #f59e0b;
            font-size: 20px;
            margin-top: 2px;
        }
        
        .warning-text {
            flex: 1;
            color: #92400e;
            font-size: 14px;
            line-height: 1.5;
        }
        
        .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        
        .welcome-message {
            text-align: center;
            padding: 40px 20px;
        }
        
        .welcome-icon {
            width: 80px;
            height: 80px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 20px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto 24px;
            font-size: 40px;
        }
        
        .welcome-title {
            font-size: 28px;
            font-weight: 600;
            color: #1f2937;
            margin-bottom: 12px;
        }
        
        .welcome-subtitle {
            font-size: 16px;
            color: #6b7280;
            line-height: 1.5;
            max-width: 500px;
            margin: 0 auto 32px;
        }
        
        .quick-topics {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            justify-content: center;
        }
        
        .topic-button {
            padding: 10px 20px;
            background: #f3f4f6;
            border: 2px solid #e5e7eb;
            border-radius: 20px;
            font-size: 14px;
            color: #4b5563;
            cursor: pointer;
            transition: all 0.3s;
        }
        
        .topic-button:hover {
            background: #667eea;
            color: white;
            border-color: #667eea;
            transform: translateY(-2px);
        }
        
        .message {
            display: flex;
            gap: 12px;
            animation: fadeIn 0.3s;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .message-avatar {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
            flex-shrink: 0;
        }
        
        .user-message .message-avatar {
            background: #f3f4f6;
        }
        
        .bot-message .message-avatar {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        
        .message-content {
            flex: 1;
            padding: 12px 16px;
            border-radius: 12px;
            font-size: 15px;
            line-height: 1.5;
        }
        
        .user-message .message-content {
            background: #f3f4f6;
            color: #1f2937;
            margin-left: auto;
            max-width: 70%;
        }
        
        .bot-message .message-content {
            background: #fff;
            border: 1px solid #e5e7eb;
            color: #1f2937;
            max-width: 80%;
        }
        
        .typing-indicator {
            display: flex;
            gap: 4px;
            padding: 16px;
        }
        
        .typing-dot {
            width: 8px;
            height: 8px;
            background: #9ca3af;
            border-radius: 50%;
            animation: typing 1.4s infinite;
        }
        
        .typing-dot:nth-child(2) { animation-delay: 0.2s; }
        .typing-dot:nth-child(3) { animation-delay: 0.4s; }
        
        @keyframes typing {
            0%, 60%, 100% { transform: translateY(0); }
            30% { transform: translateY(-10px); }
        }
        
        .chat-input-container {
            padding: 20px;
            border-top: 1px solid #e5e7eb;
            background: #fafafa;
        }
        
        .chat-input-wrapper {
            display: flex;
            gap: 12px;
            align-items: center;
        }
        
        .chat-input {
            flex: 1;
            padding: 14px 20px;
            border: 2px solid #e5e7eb;
            border-radius: 24px;
            font-size: 15px;
            outline: none;
            transition: border-color 0.3s;
            background: white;
        }
        
        .chat-input:focus {
            border-color: #667eea;
        }
        
        .chat-input::placeholder {
            color: #9ca3af;
        }
        
        .send-button {
            width: 48px;
            height: 48px;
            border-radius: 50%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border: none;
            color: white;
            font-size: 20px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: transform 0.3s;
        }
        
        .send-button:hover {
            transform: scale(1.1);
        }
        
        .send-button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        .disclaimer {
            text-align: center;
            padding: 8px;
            font-size: 12px;
            color: #6b7280;
        }
    </style>
</head>
<body>
    <div class="chat-container">
        <div class="chat-header">
            <div class="header-icon">🏥</div>
            <div class="header-text">
                <h1>Medical AI Assistant</h1>
                <div class="status-indicator">
                    <span class="status-dot"></span>
                    <span>Powered by AI • Available 24/7</span>
                </div>
            </div>
        </div>
        
        <div class="warning-banner">
            <span class="warning-icon">⚠️</span>
            <div class="warning-text">
                <strong>AI-Generated Content:</strong> This assistant provides informational responses only. 
                Always consult qualified healthcare professionals for medical advice, diagnosis, or treatment.
            </div>
        </div>
        
        <div class="chat-messages" id="chatMessages">
            <div class="welcome-message" id="welcomeMessage">
                <div class="welcome-icon">🩺</div>
                <h2 class="welcome-title">Welcome to Your Health Assistant</h2>
                <p class="welcome-subtitle">
                    I'm here to help answer your health-related questions and provide general medical information.
                </p>
                <div class="quick-topics">
                    <button class="topic-button" onclick="sendQuickMessage('What are common cold symptoms?')">Common Cold</button>
                    <button class="topic-button" onclick="sendQuickMessage('How can I improve my sleep?')">Sleep Health</button>
                    <button class="topic-button" onclick="sendQuickMessage('What foods boost immunity?')">Nutrition</button>
                    <button class="topic-button" onclick="sendQuickMessage('How to manage stress?')">Mental Health</button>
                </div>
            </div>
        </div>
        
        <div class="chat-input-container">
            <div class="chat-input-wrapper">
                <input 
                    type="text" 
                    class="chat-input" 
                    id="messageInput" 
                    placeholder="Ask your health question..."
                    onkeypress="handleKeyPress(event)"
                >
                <button class="send-button" id="sendButton" onclick="sendMessage()">
                    ➤
                </button>
            </div>
            <div class="disclaimer">
                This is an AI assistant. Not a substitute for professional medical advice.
            </div>
        </div>
    </div>
    
    <script>
        let isTyping = false;
        
        function handleKeyPress(event) {
            if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                sendMessage();
            }
        }
        
        function sendQuickMessage(message) {
            document.getElementById('messageInput').value = message;
            sendMessage();
        }
        
        function sendMessage() {
            const input = document.getElementById('messageInput');
            const message = input.value.trim();
            
            if (!message || isTyping) return;
            
            // Hide welcome message
            const welcomeMessage = document.getElementById('welcomeMessage');
            if (welcomeMessage) {
                welcomeMessage.style.display = 'none';
            }
            
            // Add user message
            addMessage(message, 'user');
            
            // Clear input
            input.value = '';
            
            // Show typing indicator
            showTypingIndicator();
            
            // Send to backend
            fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ message: message }),
            })
            .then(response => response.json())
            .then(data => {
                hideTypingIndicator();
                if (data.response) {
                    addMessage(data.response, 'bot');
                } else if (data.error) {
                    addMessage('I apologize, but I encountered an error. Please try again.', 'bot');
                }
            })
            .catch(error => {
                hideTypingIndicator();
                addMessage('I apologize, but I\'m having trouble connecting. Please try again.', 'bot');
            });
        }
        
        function addMessage(text, sender) {
            const messagesContainer = document.getElementById('chatMessages');
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${sender}-message`;
            
            const avatar = document.createElement('div');
            avatar.className = 'message-avatar';
            avatar.textContent = sender === 'user' ? '👤' : '🤖';
            
            const content = document.createElement('div');
            content.className = 'message-content';
            content.textContent = text;
            
            if (sender === 'user') {
                messageDiv.appendChild(content);
                messageDiv.appendChild(avatar);
            } else {
                messageDiv.appendChild(avatar);
                messageDiv.appendChild(content);
            }
            
            messagesContainer.appendChild(messageDiv);
            messagesContainer.scrollTop = messagesContainer.scrollHeight;
        }
        
        function showTypingIndicator() {
            isTyping = true;
            const messagesContainer = document.getElementById('chatMessages');
            const typingDiv = document.createElement('div');
            typingDiv.className = 'typing-indicator';
            typingDiv.id = 'typingIndicator';
            
            for (let i = 0; i < 3; i++) {
                const dot = document.createElement('div');
                dot.className = 'typing-dot';
                typingDiv.appendChild(dot);
            }
            
            messagesContainer.appendChild(typingDiv);
            messagesContainer.scrollTop = messagesContainer.scrollHeight;
        }
        
        function hideTypingIndicator() {
            isTyping = false;
            const indicator = document.getElementById('typingIndicator');
            if (indicator) {
                indicator.remove();
            }
        }
    </script>
</body>
</html>'''
    
    # Save HTML template
    with open('templates/index.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print("Templates created successfully!")

def main():
    """Main function to run the chatbot with web interface"""
    global chatbot
    
    print("=" * 60)
    print("MEDICAL Q&A CHATBOT WITH CUSTOM UI")
    print("=" * 60)
    
    # Create templates
    create_templates()
    
    # Initialize chatbot
    model_path = "./gpt2-medquad-finetuned"
    model_exists = os.path.exists(model_path) and os.path.exists(os.path.join(model_path, "config.json"))
    
    print("\nInitializing Medical Q&A Chatbot...")
    print("Data cleaning enabled ✓")
    
    # Check if running in production (non-interactive environment)
    import sys
    is_production = not sys.stdin.isatty()
    
    if not model_exists and not is_production:
        print("\nNo existing model found.")
        print("Would you like to:")
        print("1. Train a new model with cleaned data (recommended)")
        print("2. Use base GPT-2 model (instant but not fine-tuned)")
        
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == "1":
            train_new = True
        else:
            train_new = False
    else:
        train_new = False
        if model_exists:
            print("Found existing fine-tuned model!")
        else:
            print("No model found, using base GPT-2...")
    
    try:
        chatbot = MedicalQAChatbot(train_new_model=train_new)
    except Exception as e:
        print(f"Error initializing chatbot: {e}")
        print("Using base GPT-2 model...")
        chatbot = MedicalQAChatbot(train_new_model=False)
    
    # Detect if running on server (has public IP)
    import socket
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    
    # Start Flask server
    print("\n" + "=" * 60)
    print("LAUNCHING MEDICAL Q&A WEB INTERFACE")
    print("=" * 60)
    print("\nServer starting...")
    print(f"Access the chatbot at:")
    print(f"  Local: http://localhost:5000")
    print(f"  Network: http://{local_ip}:5000")
    
    # Check if running on a server with public IP
    if '143.198' in str(local_ip) or is_production:
        print(f"  Public: http://143.198.32.27:5000")
        print("\n⚠️  Note: For HTTPS support, use a reverse proxy (nginx/apache)")
    
    print("\nPress Ctrl+C to stop the server\n")
    
    # Use threaded mode for better performance
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

if __name__ == "__main__":
    main()
