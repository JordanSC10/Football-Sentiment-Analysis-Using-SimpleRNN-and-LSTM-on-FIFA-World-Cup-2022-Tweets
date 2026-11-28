# Football Sentiment Analysis Using SimpleRNN and LSTM on FIFA World Cup 2022 Tweets

## 1. Introduction

Football is one of the most popular sports worldwide, attracting millions of fans who actively share their opinions and reactions on social media. Major tournaments such as the FIFA World Cup generate a large volume of discussions, particularly on platforms like Twitter.

These discussions contain valuable information about public sentiment toward the tournament, participating teams, and matches. However, manually analyzing thousands of tweets would be inefficient and time-consuming.

This project aims to develop a sentiment analysis model using Recurrent Neural Networks (RNN) to automatically classify FIFA World Cup 2022 tweets into three sentiment categories: **negative, neutral, and positive**.

Two architectures, SimpleRNN and Long Short-Term Memory (LSTM), are implemented and compared to evaluate their performance in text classification.

## 2. Case Description

The main problem addressed in this project is the difficulty of identifying public sentiment from a large collection of football-related tweets.

Each tweet may express different opinions, emotions, or reactions toward the FIFA World Cup 2022. Understanding these sentiments can help provide an overview of how people respond to the tournament.

To address this problem, this project uses deep learning-based sentiment analysis. SimpleRNN and LSTM are trained to recognize patterns and contextual information in text sequences and classify each tweet into one of three sentiment categories:

- **Negative:** Tweets expressing dissatisfaction, criticism, or negative opinions.
- **Neutral:** Tweets expressing factual information or opinions without a clearly positive or negative tone.
- **Positive:** Tweets expressing satisfaction, excitement, support, or positive opinions.

The performance of both models is compared to determine which architecture is more suitable for this classification task.

## 3. Data Description

The dataset used in this project is **FIFA World Cup 2022 Tweets**, obtained from Hugging Face.

**Dataset source:** [haoxianc/tirendazacademy_fifa-world-cup-2022-tweets](https://huggingface.co/datasets/haoxianc/tirendazacademy_fifa-world-cup-2022-tweets)

The dataset contains tweets related to the FIFA World Cup 2022, which are used as input data for sentiment classification.

| Attribute | Description |
|---|---|
| Dataset Name | FIFA World Cup 2022 Tweets |
| Source | Hugging Face |
| Input | Tweet text |
| Target | Sentiment label |
| Classification Type | Multiclass Classification |
| Number of Classes | 3 |
| Sentiment Classes | Negative, Neutral, Positive |

### Data Preprocessing

The following preprocessing steps are performed before training the models:

1. **Data Cleaning:** Convert text to lowercase and remove URLs, mentions, special characters, and unnecessary symbols.
2. **Missing Value Handling:** Remove records containing missing or empty tweet values.
3. **Duplicate Removal:** Remove duplicate tweets to avoid redundant data.
4. **Label Encoding:** Convert sentiment labels into numerical values.
5. **Tokenization:** Convert tweet text into sequences of numerical tokens.
6. **Padding:** Ensure that all input sequences have the same length.

The dataset is divided into training, validation, and testing sets with an 80:10:10 ratio.

## 4. Performance Analysis

Two RNN architectures, SimpleRNN and LSTM, are implemented using the same dataset and preprocessing pipeline. Both models are evaluated using four metrics: accuracy, precision, recall, and F1-score.

### 4.1 Validation Performance

The following table presents the performance of both models on the validation dataset.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| SimpleRNN | 57.88% | 57.52% | 57.88% | 56.91% |
| LSTM | **68.99%** | **69.35%** | **68.99%** | **68.97%** |

Based on the validation results, LSTM achieves better performance across all four evaluation metrics. Therefore, LSTM is selected as the best-performing model.

### 4.2 Test Performance

The selected LSTM model is further evaluated using the test dataset. The results are compared with SimpleRNN.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| SimpleRNN | 60.61% | 60.47% | 60.61% | 59.63% |
| LSTM | **69.13%** | **69.69%** | **69.13%** | **69.11%** |

LSTM also outperforms SimpleRNN on the test dataset, demonstrating better overall classification performance.

### 4.3 LSTM Classification Report

The following table shows the detailed classification performance of the selected LSTM model for each sentiment category.

| Sentiment | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Negative | 67.26% | 79.72% | 72.96% | 567 |
| Neutral | 63.50% | 64.16% | 63.82% | 770 |
| Positive | 77.48% | 66.37% | 71.50% | 788 |
| **Macro Average** | **69.41%** | **70.08%** | **69.43%** | **2,125** |
| **Weighted Average** | **69.69%** | **69.13%** | **69.11%** | **2,125** |

### 4.4 Performance Discussion

The results show that LSTM performs better than SimpleRNN in both validation and test evaluations. LSTM achieves a test accuracy of 69.13% and a weighted F1-score of 69.11%, indicating better overall classification performance.

For individual sentiment categories, the model achieves its highest precision on positive tweets (77.48%) and its highest recall on negative tweets (79.72%). Meanwhile, neutral sentiment has the lowest F1-score (63.82%), suggesting that distinguishing neutral tweets from other sentiment categories remains more challenging.

Overall, LSTM is selected as the final model because it consistently achieves higher accuracy, precision, recall, and F1-score than SimpleRNN.

## 5. Coding

The project is implemented using Python and TensorFlow/Keras in Google Colab.

### Tools and Libraries

- Python
- Google Colab
- TensorFlow / Keras
- Hugging Face Datasets
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

### Implementation Workflow

The notebook follows these main implementation stages:

1. **Dataset Loading:** Load the FIFA World Cup 2022 Tweets dataset from Hugging Face.
2. **Exploratory Data Analysis:** Inspect the dataset, its structure, and sentiment distribution.
3. **Data Preprocessing:** Clean tweet text, handle missing values, remove duplicates, and encode sentiment labels.
4. **Tokenization and Padding:** Convert text into numerical sequences and apply padding.
5. **Data Splitting:** Separate the dataset into training, validation, and testing sets.
6. **Model Development:** Build SimpleRNN and LSTM models using an embedding layer, recurrent layer, dropout layer, and output layer.
7. **Model Training:** Train both architectures and apply Early Stopping to help prevent overfitting.
8. **Model Evaluation:** Compare both models using accuracy, precision, recall, F1-score, and classification reports.
9. **Model Selection and Export:** Select LSTM based on validation performance and evaluate its final performance on the test dataset.

### Google Colab Notebook

The complete source code, model implementation, training process, and evaluation results are available in the following Google Colab notebook:

**[Open Football Sentiment Analysis Using SimpleRNN and LSTM](https://colab.research.google.com/drive/1xv1s7FPYm8Ncd4WeK1xEmb3HIsm2S9ZQ?usp=sharing)**

---

## Conclusion

This project demonstrates the application of Recurrent Neural Networks for sentiment analysis of FIFA World Cup 2022 tweets. Based on the experimental results, LSTM achieves better performance than SimpleRNN across all four evaluation metrics.

With a test accuracy of 69.13% and a weighted F1-score of 69.11%, LSTM is selected as the final model for classifying football-related tweets into negative, neutral, and positive sentiments.
