# 🫘 Dry Bean Classification - Machine Learning Project

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.8+-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-1.5+-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-success?style=for-the-badge)]()

**A comprehensive machine learning pipeline for multi-class classification of dry beans using advanced ML techniques**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Results](#-results) • [Contributing](#-contributing)

</div>

---

## 📋 Overview

This project implements a **production-ready machine learning pipeline** for automatic classification of **7 types of dry beans** using **16 morphological features**. The system leverages advanced preprocessing techniques, systematic hyperparameter optimization, and ensemble methods to achieve **>92% accuracy** across multiple classification algorithms.

### Dataset Information

- **Source**: [UCI Machine Learning Repository - Dry Bean Dataset](https://archive.ics.uci.edu/ml/datasets/Dry+Bean+Dataset)
- **Samples**: 13,611
- **Features**: 16 morphological characteristics (Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRation, Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, Roundness, Compactness, ShapeFactor1-4)
- **Classes**: 7 bean varieties (BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA, BARBUNYA)
- **Task**: Multi-class classification

---

## ✨ Features

### Core Capabilities

- **6 Classification Algorithms**: KNN, SVM, Logistic Regression, Perceptron, MLP, Random Forest
- **Automated Hyperparameter Optimization**: GridSearchCV with cross-validation
- **Ensemble Methods**: Voting and Stacking Classifiers for improved performance
- **Robust Validation**: 5-fold stratified cross-validation
- **Advanced Analysis**: Probability calibration, error analysis, SHAP interpretability
- **Comprehensive Visualizations**: t-SNE, PCA, confusion matrices, ROC curves
- **Modular Architecture**: Extensible base class pattern for easy customization
- **Production-Ready Code**: PEP 8 compliant, comprehensive docstrings, error handling

### Technical Highlights

- **Systematic Optimization**: GridSearchCV for all hyperparameters with cross-validation
- **Feature Engineering**: StandardScaler normalization, PCA dimensionality reduction
- **Model Interpretability**: SHAP values and feature importance analysis
- **Performance Tracking**: Detailed metrics (accuracy, precision, recall, F1-score)
- **Automated Pipeline**: Single command execution of entire workflow

---

## 🛠️ Technologies & Dependencies

### Core Stack

- **Python 3.8+** - Programming language
- **scikit-learn 1.2+** - Machine learning algorithms and utilities
- **pandas 1.5+** - Data manipulation and analysis
- **numpy 1.23+** - Numerical computations

### Visualization & Analysis

- **matplotlib 3.6+** - Plotting and visualization
- **seaborn 0.12+** - Statistical data visualization
- **SHAP** (optional) - Model interpretability
- **Jupyter** (optional) - Interactive notebooks

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (for cloning the repository)

### Quick Setup

```bash
# Clone the repository
git clone https://github.com/Mallek8/dry-bean-classification.git
cd dry-bean-classification

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import sklearn; import pandas; import numpy; print('✓ Installation successful!')"
```

---

## 💻 Usage

### Complete Pipeline Execution

Run the main script to execute the entire ML pipeline automatically:

```bash
python main.py
```

**Pipeline Steps:**
1. Data exploration and statistical analysis
2. Data preprocessing (normalization, imputation)
3. Initial classifier evaluation
4. Cross-validation assessment
5. Hyperparameter optimization
6. Post-processing (calibration, ensemble methods)
7. t-SNE visualizations

### Step-by-Step Execution

For granular control over each stage:

```bash
# Data exploration
python data_exploration.py

# Preprocessing
python preprocessing_v2.py

# Initial classifier testing
python test_classifiers.py

# Cross-validation
python cross_validation.py

# Hyperparameter optimization
python hyperparameter_optimization.py

# Post-processing and ensemble methods
python post_processing.py

# t-SNE visualizations
python tsne_visualization.py

# Advanced analysis (SHAP, feature importance)
python advanced_analysis.py

# Generate HTML report
python generate_report.py
```

### Interactive Jupyter Notebook

For exploratory data analysis and experimentation:

```bash
jupyter notebook Dry_Bean_Classification_Demo.ipynb
```

### Programmatic API Usage

```python
from classifiers.random_forest_classifier import RFClassifier
from preprocessing_v2 import DataPreprocessor
from sklearn.model_selection import train_test_split
import pandas as pd

# Load dataset
df = pd.read_csv('Dry_Bean_Dataset.csv')
X = df.drop('Class', axis=1)
y = df['Class']

# Preprocess data
preprocessor = DataPreprocessor(scaler_type='standard')
X_processed, y_processed = preprocessor.fit_transform(X, y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y_processed, 
    test_size=0.2, 
    random_state=42, 
    stratify=y_processed
)

# Train classifier
rf = RFClassifier()
rf.train(X_train, y_train)

# Evaluate performance
results = rf.evaluate(X_test, y_test)
print(f"Accuracy: {results['accuracy']:.4f}")
print(f"F1-Score: {results['f1']:.4f}")

# Optimize hyperparameters
best_params = rf.optimize_hyperparameters(X_train, y_train, cv=5)
print(f"Best parameters: {best_params}")
```

---

## 📊 Results

### Classifier Performance Metrics

| Classifier | Accuracy | Precision | Recall | F1-Score | Training Time (s) |
|------------|----------|-----------|--------|----------|-------------------|
| **MLP** | **92.80%** | 92.8% | 92.8% | 92.8% | 2.5 |
| **SVM** | **92.21%** | 92.2% | 92.2% | 92.2% | 1.8 |
| **Logistic Regression** | **92.10%** | 92.1% | 92.1% | 92.1% | 0.5 |
| **Random Forest** | **92.07%** | 92.1% | 92.1% | 92.1% | 1.2 |
| **KNN** | **91.66%** | 91.7% | 91.7% | 91.7% | 0.8 |
| **Perceptron** | **89.83%** | 89.8% | 89.8% | 89.8% | 0.4 |

### Ensemble Methods Performance

- **Voting Classifier**: **93.00%** accuracy
- **Stacking Classifier**: **92.00%** accuracy

### Hyperparameter Optimization Impact

| Classifier | Baseline Accuracy | Optimized Accuracy | Improvement |
|------------|-------------------|-------------------|-------------|
| SVM | 91.69% | 92.21% | **+0.52%** |
| Logistic Regression | 91.60% | 92.10% | **+0.50%** |
| KNN | 91.51% | 91.66% | **+0.15%** |

> **Note**: Results may vary slightly based on execution environment and random seed.

---

## 🔬 Methodology

### 1. Data Exploration
- Descriptive statistical analysis
- Distribution visualization
- Correlation matrix analysis
- Outlier detection and handling

### 2. Data Preprocessing
- **Missing Value Handling**: Mean imputation
- **Feature Scaling**: StandardScaler (optimal performance observed)
- **Dimensionality Reduction**: Optional PCA for visualization
- **Feature Selection**: F-statistic test for feature importance

### 3. Model Training & Optimization
- Implementation of 6 classification algorithms
- Systematic hyperparameter optimization via GridSearchCV
- 5-fold stratified cross-validation
- Performance metric tracking (accuracy, precision, recall, F1-score)

### 4. Post-Processing
- **Probability Calibration**: Sigmoid calibration for improved prediction reliability
- **Ensemble Methods**: Voting and Stacking to leverage multiple models
- **Error Analysis**: Pattern identification and difficult class analysis

### 5. Advanced Analysis
- **SHAP Values**: Model decision interpretability
- **Feature Importance**: Identification of most influential features
- **Visualizations**: t-SNE embeddings, 3D PCA, confusion matrices, ROC curves

---

## 📁 Project Structure

```
dry-bean-classification/
│
├── classifiers/                      # Classifier implementations
│   ├── __init__.py                  # Package initialization
│   ├── base_classifier.py           # Abstract base class
│   ├── knn_classifier.py            # K-Nearest Neighbors
│   ├── svm_classifier.py            # Support Vector Machine
│   ├── logistic_regression_classifier.py
│   ├── perceptron_classifier.py
│   ├── mlp_classifier.py            # Multi-Layer Perceptron
│   └── random_forest_classifier.py
│
├── results/                         # Generated results (git-ignored)
│   ├── plots/                       # Performance visualizations
│   ├── calibration/                 # Calibrated confusion matrices
│   ├── ensemble/                    # Ensemble method results
│   ├── error_analysis/             # Error distribution analysis
│   └── tsne/                        # t-SNE visualizations
│
├── data_exploration.py              # EDA and statistical analysis
├── preprocessing_v2.py               # Data preprocessing pipeline
├── test_classifiers.py               # Initial classifier evaluation
├── cross_validation.py               # Cross-validation analysis
├── hyperparameter_optimization.py    # GridSearchCV optimization
├── post_processing.py                # Calibration and ensemble methods
├── tsne_visualization.py            # t-SNE dimensionality reduction
├── advanced_analysis.py              # SHAP and feature importance
├── generate_report.py                # HTML report generation
├── main.py                           # Main pipeline script
│
├── Dry_Bean_Classification_Demo.ipynb  # Interactive Jupyter notebook
├── Dry_Bean_Dataset.csv              # Dataset file
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git ignore rules
├── CONTRIBUTING.md                   # Contribution guidelines
└── README.md                         # This file
```

---

## 🎯 Key Technical Features

### Architecture Design

- **Modular Base Class Pattern**: All classifiers inherit from `BaseClassifier` for consistency
- **Extensible Design**: Easy to add new classifiers following the base class interface
- **Separation of Concerns**: Clear separation between preprocessing, training, and evaluation

### Optimization Strategy

- **Systematic Grid Search**: Comprehensive hyperparameter space exploration
- **Cross-Validation**: Stratified 5-fold CV ensures robust performance estimates
- **Performance Tracking**: Detailed metrics logging for all experiments

### Code Quality

- **PEP 8 Compliance**: Consistent code style throughout
- **Comprehensive Docstrings**: All classes and methods fully documented
- **Error Handling**: Robust exception handling and validation
- **Type Hints**: Type annotations for better code clarity

---

## 📈 Generated Outputs

The pipeline automatically generates:

- **Confusion Matrices**: For each classifier (initial and optimized)
- **ROC Curves**: Multi-class ROC analysis
- **t-SNE Visualizations**: Multiple perplexity values (5, 30, 50, 100)
- **Performance Comparison Charts**: Bar plots and heatmaps
- **Feature Importance Plots**: Random Forest feature rankings
- **PCA Visualizations**: 3D principal component analysis
- **HTML Report**: Comprehensive results summary

All outputs are saved in the `results/` directory (git-ignored).

---

## 🤝 Contributing

Contributions are welcome and greatly appreciated! Please follow these steps:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/AmazingFeature`)
3. **Commit** your changes (`git commit -m 'Add some AmazingFeature'`)
4. **Push** to the branch (`git push origin feature/AmazingFeature`)
5. **Open** a Pull Request

### Contribution Guidelines

- Follow PEP 8 style guidelines
- Add docstrings for new functions/classes
- Include tests for new features
- Update documentation as needed
- Ensure all tests pass before submitting

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

---

## 👨‍💻 Author

**Mallek**

- 🐙 GitHub: [@Mallek8](https://github.com/Mallek8)
- 📧 For questions or collaborations, please open an issue

---

## 🙏 Acknowledgments

- **UCI Machine Learning Repository** for providing the Dry Bean Dataset
- **scikit-learn** team for excellent ML tools and documentation
- **Open-source community** for the amazing libraries that made this project possible

---

## 📄 License

This project is open source and available for educational and research purposes.

---

<div align="center">

### ⭐ If you find this project useful, please consider giving it a star!

**Built with ❤️ using Python and scikit-learn**

[⬆ Back to Top](#-dry-bean-classification---machine-learning-project)

</div>
