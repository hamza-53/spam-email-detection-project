# spam-email-detection-project

This project is a simple Streamlit web app that detects whether an email message is spam or not spam using a Naive Bayes classifier.

## Features
- Enter any email text in the app
- Get a prediction for spam or not spam
- View a sample of the training dataset

## Tech Stack
- Python
- Streamlit
- pandas
- scikit-learn

## Project Files
- `Spam_Emails_Detection.py` - Main Streamlit application
- `spam_or_not_spam.csv` - Dataset used for training and testing

## Setup Instructions
1. Install Python 3.9+.
2. Create and activate a virtual environment.
3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the app:
   ```bash
   streamlit run Spam_Emails_Detection.py
   ```

## How It Works
The app loads the dataset, cleans the text data, vectorizes the email content, trains a Multinomial Naive Bayes model, and then predicts the label for new input text.

## Example
Open the app in your browser, type an email message, and click the prediction button to see the result.
